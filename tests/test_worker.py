"""QThread worker-ийн mailbox, generation, reset, prompt/model, lifecycle тестүүд."""

import os
import queue
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.media.media_source import CameraIntrinsics, Frame
from src.ui.worker import (
    CaptureWorker,
    DepthWorker,
    DetectorWorker,
    FrameJob,
    Generation,
    Mailbox,
    PipelineWorkers,
    WriterWorker,
)


@pytest.fixture(scope="session", autouse=True)
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


INTRINSICS = CameraIntrinsics(50.0, 50.0, 16.0, 12.0, 32, 24)


def collect(signal):
    values = queue.Queue()
    signal.connect(values.put, Qt.ConnectionType.DirectConnection)
    return values


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def make_job(generation=0, index=0, discontinuity=True, track=True, kind="video"):
    frame = Frame(np.full((24, 32, 3), index, np.uint8), index, index / 30, discontinuity)
    return FrameJob(frame, generation, INTRINSICS, track, kind)


class FakeDetector:
    fallback_reason = ""

    def __init__(self):
        self.device_label = "CPU (Fake)"
        self.every = 1
        self.last_ran_detection = True
        self.reset_calls = 0
        self.prompts = ("cup",)
        self.calls = []
        self.thread_ids = []
        self.gate = None
        self.started = threading.Event()

    def detect(self, frame, track=True):
        self.thread_ids.append(threading.get_ident())
        self.calls.append((frame, track))
        if self.gate is not None:
            self.started.set()
            self.gate.wait(2)
        return [SimpleNamespace(track_id=1, label="cup", box=(0, 0, 8, 8), confidence=0.9)]

    def reset(self):
        self.reset_calls += 1

    def set_prompts(self, words):
        self.thread_ids.append(threading.get_ident())
        self.prompts = tuple(words)

    def set_downscale(self, value):
        self.downscale = float(value)

    def set_detector_interval(self, value):
        self.every = int(value)


class FakeDepth:
    fallback_reason = ""

    def __init__(self):
        self.device = "CPU (Fake)"
        self.every = 1
        self.reset_calls = 0
        self.calls = []
        self.thread_ids = []

    def estimate(self, frame, index, fx):
        self.thread_ids.append(threading.get_ident())
        self.calls.append((index, fx))
        return np.full(frame.shape[:2], 2.0, np.float32)

    def reset(self):
        self.reset_calls += 1

    def set_frame_interval(self, value):
        self.every = int(value)


class Factory:
    def __init__(self, *instances):
        self.instances = list(instances)
        self.calls = []
        self.thread_ids = []

    def __call__(self, config):
        self.calls.append(dict(config))
        self.thread_ids.append(threading.get_ident())
        if not self.instances:
            raise RuntimeError("Үйлдвэрт загвар дууссан.")
        return self.instances.pop(0)


class FakeSource:
    def __init__(self, kind="video", frames=100, fps=1000.0):
        self.kind = kind
        self.fps = fps
        self.frame_count = 1 if kind == "image" else frames
        self.intrinsics = INTRINSICS
        self.seeks = []
        self.undistort = []
        self.released = False
        self.opened = False
        self._index = 0
        self._frames = [
            Frame(np.full((24, 32, 3), i % 256, np.uint8), i, i / fps, i == 0)
            for i in range(1 if kind == "image" else frames)
        ]

    def open(self):
        self.opened = True
        self._index = 0

    def read(self):
        if self._index >= len(self._frames):
            return None
        frame = self._frames[self._index]
        self._index += 1
        return frame

    def seek(self, index):
        self.seeks.append(index)
        if index < 0 or index >= len(self._frames):
            return None
        frame = self._frames[index]
        self._index = index + 1
        return Frame(frame.bgr, index, frame.timestamp_s, True)

    def step(self, delta):
        current = max(0, self._index - 1)
        return self.seek(current + delta)

    def set_undistort(self, enabled):
        self.undistort.append(bool(enabled))

    def release(self):
        self.released = True


def test_mailbox_sticky_discontinuity():
    mailbox = Mailbox()
    assert mailbox.put("frame-1", True) is True
    assert mailbox.put("frame-2", False) is True
    assert mailbox.dropped == 1
    item, reset = mailbox.get(timeout=0)
    assert item == "frame-2"
    assert reset is True
    assert mailbox.get(timeout=0) is None
    mailbox.put("frame-3", False)
    assert mailbox.get(timeout=0) == ("frame-3", False)
    mailbox.close()
    assert mailbox.put("frame-4", True) is False


def test_mailbox_reset_request_survives_newest_frame_replacement():
    mailbox = Mailbox()
    mailbox.request_reset()
    assert mailbox.put("normal-frame") is True
    assert mailbox.get(timeout=0) == ("normal-frame", True)
    assert mailbox.get(timeout=0) is None


def test_generation_increments_safely():
    generation = Generation()
    values = []
    threads = [threading.Thread(target=lambda: values.append(generation.next()))
               for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(values) == list(range(1, 9))
    assert generation.current() == 8


def test_detector_worker_still_track_prompt_and_model():
    first = FakeDetector()
    second = FakeDetector()
    factory = Factory(first, second)
    generation = Generation()
    worker = DetectorWorker({"prompts": ["cup"]}, generation, factory)
    models = collect(worker.model_loaded)
    prompts = collect(worker.prompts_updated)
    results = collect(worker.result_ready)
    errors = collect(worker.worker_error)
    worker.start()
    try:
        loaded = models.get(timeout=2)
        assert loaded["kind"] == "detector" and loaded["initial"] is True
        assert factory.thread_ids[0] != threading.get_ident()

        job = make_job(generation.current(), track=False, kind="image")
        assert worker.submit(job) is True
        result = results.get(timeout=2)
        assert result.job is job
        assert result.detections[0].label == "cup"
        assert first.calls[0][1] is False
        assert first.reset_calls == 1

        assert worker.set_prompts(("phone",)) > job.generation
        assert prompts.get(timeout=2) == ("phone",)
        assert first.prompts == ("phone",)
        assert first.thread_ids[-1] != threading.get_ident()

        assert worker.set_model({"prompts": ["phone"]}) > job.generation
        swapped = models.get(timeout=2)
        assert swapped["initial"] is False
        assert factory.thread_ids[-1] != threading.get_ident()

        fresh = make_job(generation.current(), discontinuity=False)
        assert worker.submit(fresh) is True
        result = results.get(timeout=2)
        assert result.job is fresh
        assert second.calls and not first.calls[1:]
        assert errors.empty()
    finally:
        assert worker.stop() is True


def test_detector_worker_drops_stale_result():
    fake = FakeDetector()
    fake.gate = threading.Event()
    factory = Factory(fake)
    generation = Generation()
    worker = DetectorWorker({}, generation, factory)
    models = collect(worker.model_loaded)
    results = collect(worker.result_ready)
    worker.start()
    try:
        models.get(timeout=2)
        job = make_job(generation.current())
        assert worker.submit(job) is True
        assert fake.started.wait(2) is True
        generation.next()
        fake.gate.set()
        assert wait_until(lambda: worker.dropped >= 1)
        assert results.empty()

        fresh = make_job(generation.current(), discontinuity=False)
        assert worker.submit(fresh) is True
        result = results.get(timeout=2)
        assert result.job is fresh
    finally:
        fake.gate.set()
        assert worker.stop() is True


def test_detector_worker_model_error_keeps_old_model():
    first = FakeDetector()
    calls = [first]

    def factory(config):
        if calls:
            return calls.pop(0)
        raise RuntimeError("загвар ачаалагдсангүй")

    generation = Generation()
    worker = DetectorWorker({}, generation, factory)
    models = collect(worker.model_loaded)
    errors = collect(worker.worker_error)
    results = collect(worker.result_ready)
    worker.start()
    try:
        models.get(timeout=2)
        assert worker.set_model({"bad": True}) > 0
        assert "загвар ачаалагдсангүй" in errors.get(timeout=2)
        job = make_job(generation.current(), discontinuity=False)
        assert worker.submit(job) is True
        result = results.get(timeout=2)
        assert result.job is job
        assert first.calls
    finally:
        assert worker.stop() is True


def test_depth_worker_result_reset_and_model_swap():
    first = FakeDepth()
    second = FakeDepth()
    factory = Factory(first, second)
    generation = Generation()
    worker = DepthWorker({}, generation, factory)
    models = collect(worker.model_loaded)
    results = collect(worker.result_ready)
    worker.start()
    try:
        loaded = models.get(timeout=2)
        assert loaded["kind"] == "depth" and loaded["initial"] is True
        job = make_job(generation.current())
        assert worker.submit(job) is True
        result = results.get(timeout=2)
        assert result.job is job
        assert result.depth.shape == (24, 32)
        assert result.device == "CPU (Fake)"
        assert first.calls == [(0, 50.0)]
        assert first.reset_calls == 1

        assert worker.set_model({"backend": "fake"}) > job.generation
        assert models.get(timeout=2)["initial"] is False
        fresh = make_job(generation.current(), index=1, discontinuity=False)
        assert worker.submit(fresh) is True
        result = results.get(timeout=2)
        assert result.job is fresh
        assert second.calls == [(1, 50.0)]
    finally:
        assert worker.stop() is True


def test_capture_worker_fanout_image_and_undistort():
    source = FakeSource("image")
    worker = CaptureWorker(source, Generation(), apply_undistort=True)
    first, second = [], []
    worker.add_consumer(first.append)
    worker.add_consumer(second.append)
    worker.start()
    try:
        assert wait_until(lambda: len(first) == 1 and len(second) == 1)
        assert first[0] is second[0]
        assert first[0].track is False
        assert first[0].source_kind == "image"
        assert source.undistort == [True]
        time.sleep(0.05)
        assert len(first) == 1
    finally:
        started = time.monotonic()
        assert worker.stop() is True
        assert time.monotonic() - started < 1.0
    assert source.released is True


def test_capture_worker_pause_seek_step_and_play():
    source = FakeSource("video", frames=200, fps=1000)
    worker = CaptureWorker(source, Generation())
    frames = []
    worker.add_consumer(frames.append)
    worker.start()
    try:
        assert wait_until(lambda: len(frames) >= 3)
        worker.pause()
        time.sleep(0.03)
        paused_count = len(frames)
        time.sleep(0.05)
        assert len(frames) == paused_count

        gen = worker.request_seek(10)
        assert wait_until(lambda: len(frames) == paused_count + 1)
        assert frames[-1].frame.index == 10
        assert frames[-1].frame.discontinuity is True
        assert frames[-1].generation >= gen

        gen = worker.request_step(1)
        assert wait_until(lambda: len(frames) == paused_count + 2)
        assert frames[-1].frame.index == 11
        assert frames[-1].frame.discontinuity is True
        assert frames[-1].generation >= gen

        worker.play()
        assert wait_until(lambda: len(frames) > paused_count + 2)
    finally:
        assert worker.stop() is True
    assert source.seeks[:2] == [10, 11]


def test_capture_worker_video_pacing_is_not_a_busy_loop():
    source = FakeSource("video", frames=200, fps=40)
    worker = CaptureWorker(source, Generation())
    frames = []
    worker.add_consumer(frames.append)
    worker.start()
    try:
        time.sleep(0.16)
        assert 1 <= len(frames) <= 15
    finally:
        assert worker.stop() is True


def test_capture_worker_runtime_undistort_toggle():
    source = FakeSource("image")
    worker = CaptureWorker(source, Generation())
    frames = []
    worker.add_consumer(frames.append)
    worker.start()
    try:
        assert wait_until(lambda: len(frames) == 1)
        generation = worker.set_undistort(False)
        assert wait_until(lambda: len(frames) == 2)
        assert source.undistort[-1] is False
        assert frames[-1].generation >= generation
    finally:
        assert worker.stop() is True


def test_capture_worker_source_swap():
    video = FakeSource("video", frames=50, fps=1000)
    image = FakeSource("image")
    worker = CaptureWorker(video, Generation())
    frames = []
    worker.add_consumer(frames.append)
    worker.start()
    try:
        assert wait_until(lambda: len(frames) >= 1)
        gen = worker.request_source(image)
        assert wait_until(lambda: frames[-1].source_kind == "image")
        assert frames[-1].track is False
        assert frames[-1].generation >= gen
        assert image.opened is True
        assert video.released is True
    finally:
        assert worker.stop() is True


def test_pipeline_workers_share_same_job():
    source = FakeSource("image")
    detector = FakeDetector()
    depth = FakeDepth()
    pipeline = PipelineWorkers(
        source, {}, {}, detector_factory=Factory(detector),
        depth_factory=Factory(depth),
    )
    detector_jobs = []
    depth_jobs = []
    pipeline.detector.result_ready.connect(
        lambda result: detector_jobs.append(result), Qt.ConnectionType.DirectConnection)
    pipeline.depth.result_ready.connect(
        lambda result: depth_jobs.append(result), Qt.ConnectionType.DirectConnection)
    pipeline.start()
    try:
        assert wait_until(lambda: detector_jobs and depth_jobs)
        assert detector_jobs[0].job is depth_jobs[0].job
    finally:
        assert pipeline.stop() is True


class FakeWriter:
    def __init__(self):
        self.frames = []
        self.released = False
        self.started = threading.Event()
        self.gate = threading.Event()

    def write(self, frame):
        self.started.set()
        self.gate.wait(2)
        self.frames.append(frame)

    def release(self):
        self.released = True


def test_writer_worker_bounded_queue_and_stop():
    writer = FakeWriter()
    worker = WriterWorker(writer, max_queue=2)
    worker.start()
    try:
        assert worker.submit("one") is True
        assert writer.started.wait(2)
        for index in range(10):
            worker.submit(f"extra-{index}")
        assert wait_until(lambda: worker.dropped >= 1)
        writer.gate.set()
        assert wait_until(lambda: worker.written >= 3)
    finally:
        writer.gate.set()
        started = time.monotonic()
        assert worker.stop() is True
        assert time.monotonic() - started < 1.0
    assert writer.released is True


def test_all_idle_workers_stop_under_one_second():
    source = FakeSource("image")
    capture = CaptureWorker(source, Generation())
    frames = []
    capture.add_consumer(frames.append)
    capture.start()
    assert wait_until(lambda: len(frames) == 1)

    detector = DetectorWorker({}, detector_factory=Factory(FakeDetector()))
    depth = DepthWorker({}, depth_factory=Factory(FakeDepth()))
    writer = WriterWorker(FakeWriter())
    detector_models = collect(detector.model_loaded)
    depth_models = collect(depth.model_loaded)
    detector.start()
    depth.start()
    writer.start()
    try:
        detector_models.get(timeout=2)
        depth_models.get(timeout=2)
    finally:
        started = time.monotonic()
        assert capture.stop() is True
        assert detector.stop() is True
        assert depth.stop() is True
        assert writer.stop() is True
        assert time.monotonic() - started < 1.0


def test_gui_stream_delivery_coalesces_frames_and_preserves_discontinuity():
    class StreamSource(FakeSource):
        is_stream = True
        stream_state = "live"

        def read(self):
            frame = super().read()
            if frame is None:
                time.sleep(0.01)
            return frame

    source = StreamSource("camera", frames=10)
    capture = CaptureWorker(source, Generation())
    capture.coalesce_stream_frames = True
    pending = []
    eof = []
    capture.stream_frame_available.connect(lambda: pending.append(True),
                                           Qt.ConnectionType.DirectConnection)
    capture.source_eof.connect(lambda: eof.append(True), Qt.ConnectionType.DirectConnection)
    consumed = []
    capture.add_consumer(consumed.append)
    capture.start()
    try:
        assert wait_until(lambda: len(consumed) == 10)
        assert pending == [True]
        assert not eof
        job = capture.take_latest_stream_frame()
        assert job.frame.index == 9 and job.frame.discontinuity
        assert capture.take_latest_stream_frame() is None
    finally:
        assert capture.stop(None)


def test_detector_and_depth_report_fallback_reasons():
    class ReasonDetector(FakeDetector):
        fallback_reason = "GPU эрх хүрэхгүй"

    class ReasonDepth(FakeDepth):
        fallback_reason = "GPU салсан"

    generation = Generation()
    detector = DetectorWorker({}, generation, lambda _config: ReasonDetector())
    depth = DepthWorker({}, generation, lambda _config: ReasonDepth())
    detector_models = collect(detector.model_loaded)
    depth_models = collect(depth.model_loaded)
    detector.start()
    depth.start()
    try:
        assert detector_models.get(timeout=2)["reason"] == "GPU эрх хүрэхгүй"
        assert depth_models.get(timeout=2)["reason"] == "GPU салсан"
    finally:
        assert detector.stop() is True
        assert depth.stop() is True


def test_worker_downscale_and_depth_interval_updates():
    detector_instance = FakeDetector()
    depth_instance = FakeDepth()
    generation = Generation()
    detector = DetectorWorker({}, generation, lambda _config: detector_instance)
    depth = DepthWorker({}, generation, lambda _config: depth_instance)
    detector_models = collect(detector.model_loaded)
    depth_models = collect(depth.model_loaded)
    detector.start()
    depth.start()
    try:
        detector_models.get(timeout=2)
        depth_models.get(timeout=2)
        detector.set_downscale(0.5)
        depth.set_interval(6)
        assert wait_until(lambda: getattr(detector_instance, "downscale", None) == 0.5)
        assert wait_until(lambda: depth_instance.every == 6)
    finally:
        assert detector.stop() is True
        assert depth.stop() is True


def test_capture_worker_coalesces_live_camera_frames():
    source = FakeSource("camera", frames=12, fps=1000)
    capture = CaptureWorker(source, Generation())
    capture.coalesce_stream_frames = True
    available = []
    eof = []
    capture.stream_frame_available.connect(
        lambda: available.append(True), Qt.ConnectionType.DirectConnection)
    capture.source_eof.connect(lambda: eof.append(True), Qt.ConnectionType.DirectConnection)
    capture.start()
    try:
        assert wait_until(lambda: eof)
        assert len(available) == 1
        job = capture.take_latest_stream_frame()
        assert job is not None
        assert job.frame.index == 11
        assert job.frame.discontinuity
        assert capture.dropped_frames >= 10
        assert job.source_kind == "camera"
        assert job.capture_ms >= 0
        assert job.source_fps == pytest.approx(1000, rel=0.2)
    finally:
        assert capture.stop() is True


def test_detector_worker_reports_prediction_and_interval():
    fake = FakeDetector()
    generation = Generation()
    worker = DetectorWorker({}, generation, lambda _config: fake)
    models = collect(worker.model_loaded)
    results = collect(worker.result_ready)
    worker.start()
    try:
        models.get(timeout=2)
        worker.set_interval(3)
        assert wait_until(lambda: fake.every == 3)
        fake.last_ran_detection = False
        job = make_job(generation.current(), discontinuity=False)
        assert worker.submit(job) is True
        result = results.get(timeout=2)
        assert result.ran_detection is False
    finally:
        assert worker.stop() is True


def test_detector_worker_processes_only_newest_queued_frame():
    fake = FakeDetector()
    fake.started = threading.Event()
    fake.gate = threading.Event()
    original = fake.detect

    def gated_detect(frame, track=True):
        fake.started.set()
        fake.gate.wait(2)
        return original(frame, track=track)

    fake.detect = gated_detect
    generation = Generation()
    worker = DetectorWorker({}, generation, lambda _config: fake)
    models = collect(worker.model_loaded)
    results = collect(worker.result_ready)
    worker.start()
    try:
        models.get(timeout=2)
        first = make_job(generation.current(), index=1, discontinuity=False)
        newest = make_job(generation.current(), index=3, discontinuity=False)
        assert worker.submit(first) is True
        assert fake.started.wait(2) is True
        assert worker.submit(make_job(generation.current(), index=2, discontinuity=False)) is True
        assert worker.submit(newest) is True
        fake.gate.set()
        seen = [results.get(timeout=2).job.frame.index for _ in range(2)]
        assert seen == [1, 3]
        assert worker._mailbox.dropped == 1
    finally:
        fake.gate.set()
        assert worker.stop() is True


def test_detector_worker_request_reset_applies_to_next_normal_frame():
    fake = FakeDetector()
    generation = Generation()
    worker = DetectorWorker({}, generation, lambda _config: fake)
    models = collect(worker.model_loaded)
    results = collect(worker.result_ready)
    worker.start()
    try:
        models.get(timeout=2)
        worker.request_reset()
        job = make_job(generation.current(), discontinuity=False)
        assert worker.submit(job) is True
        result = results.get(timeout=2)
        assert result.job is job
        assert fake.reset_calls == 1
    finally:
        assert worker.stop() is True
