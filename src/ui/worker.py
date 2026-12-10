"""GUI-г блоклохгүй capture, detector, depth ба writer worker-ууд."""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from PySide6.QtCore import QThread, Signal

from src.media.media_source import CameraIntrinsics, Frame, MediaSource
from src.models.depth_estimator import DepthEstimator
from src.models.detector import Detector


class Generation:
    """Нэг pipeline-ийн одоогийн үеийн дугаар; хуучин үр дүнг хаяхаар."""

    def __init__(self):
        self._lock = threading.Lock()
        self._value = 0

    def next(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def current(self) -> int:
        with self._lock:
            return self._value


class Mailbox:
    """Capacity-1 слот; discontinuity-г хуримтлуулж (sticky) хадгална."""

    def __init__(self):
        self._condition = threading.Condition()
        self._item = None
        self._pending_reset = False
        self._closed = False
        self.dropped = 0

    @property
    def condition(self):
        return self._condition

    def put(self, item, discontinuity: bool = False) -> bool:
        with self._condition:
            if self._closed:
                return False
            if self._item is not None:
                self.dropped += 1
            self._pending_reset = self._pending_reset or bool(discontinuity)
            self._item = item
            self._condition.notify_all()
            return True

    def get(self, timeout: float | None = None):
        with self._condition:
            if self._item is None and not self._closed:
                self._condition.wait(timeout)
            if self._item is None:
                return None
            item = self._item
            self._item = None
            reset = self._pending_reset
            self._pending_reset = False
            return item, reset

    def request_reset(self):
        """Mark the next delivered frame as a discontinuity without queueing it."""
        with self._condition:
            self._pending_reset = True
            self._condition.notify_all()

    def wake(self):
        with self._condition:
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._item = None
            self._pending_reset = False
            self._condition.notify_all()

    def __len__(self):
        with self._condition:
            return 0 if self._item is None else 1


@dataclass(frozen=True)
class FrameJob:
    """Capture-аас detector/depth руу яг ижил кадр болж дамжина."""

    frame: Frame
    generation: int
    intrinsics: CameraIntrinsics
    track: bool = True
    source_kind: str = "video"
    is_stream: bool = False
    capture_ms: float = 0.0
    source_fps: float = 0.0
    captured_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class DetectorResult:
    job: FrameJob
    detections: tuple
    latency_ms: float
    generation: int
    ran_detection: bool = True


@dataclass(frozen=True)
class DepthResult:
    job: FrameJob
    depth: np.ndarray
    latency_ms: float
    generation: int
    device: str


class _WorkerBase(QThread):
    """Нийтлэг lifecycle: stop туг, Condition сэрээх, алдааны сигнал."""

    worker_error = Signal(str)

    def __init__(self, name: str):
        super().__init__()
        self.setObjectName(name)
        self._stop_event = threading.Event()
        self._stop_lock = threading.Lock()

    def request_stop(self):
        with self._stop_lock:
            self._stop_event.set()
        self.wake()

    def stop(self, timeout_ms: int | None = 1000) -> bool:
        self.request_stop()
        return self.wait() if timeout_ms is None else self.wait(timeout_ms)

    def _should_stop(self) -> bool:
        return self._stop_event.is_set()

    def wake(self):
        """Condition дээр хүлээж байгаа worker-ийг сэрээнэ."""

    def run(self):
        try:
            self._run()
        except Exception as exc:
            self.worker_error.emit(f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self._cleanup()
            except Exception as exc:
                self.worker_error.emit(f"Цэвэрлэх үед алдаа: {type(exc).__name__}: {exc}")

    def _run(self):
        raise NotImplementedError

    def _cleanup(self):
        pass


class DetectorWorker(_WorkerBase):
    """Detector-ийг зөвхөн өөрийн QThread дотор ачаалж, ажиллуулна."""

    result_ready = Signal(object)
    job_finished = Signal(object)
    prompts_updated = Signal(object)
    model_loaded = Signal(object)
    device_changed = Signal(object)

    def __init__(self, config: dict, generation: Generation | None = None,
                 detector_factory: Callable[[dict], object] = Detector):
        super().__init__("ov-m3d-detector")
        self._config = dict(config)
        self._generation = generation or Generation()
        self._factory = detector_factory
        self._detector = None
        self._device_label = "CPU"
        self._mailbox = Mailbox()
        self._settings_lock = threading.Lock()
        self._pending_prompts = None
        self._pending_model = None
        self._pending_downscale = None
        self._pending_interval = None
        self._drop_lock = threading.Lock()
        self.dropped = 0

    @property
    def generation(self) -> Generation:
        return self._generation

    @property
    def detector(self):
        return self._detector

    def wake(self):
        self._mailbox.wake()

    def request_reset(self):
        """Reset tracker/motion state before the next processed detector frame."""
        self._mailbox.request_reset()

    def _drop(self):
        with self._drop_lock:
            self.dropped += 1

    def submit(self, job: FrameJob) -> bool:
        if job.generation != self._generation.current():
            self._drop()
            return False
        return self._mailbox.put(job, job.frame.discontinuity)

    def set_prompts(self, words) -> int:
        """Prompt-ийг worker урсгалд солих хүсэлт; generation-ийг ахиулна."""
        names = tuple(words)
        generation = self._generation.next()
        with self._settings_lock:
            self._pending_prompts = names
        self._mailbox.wake()
        return generation

    def set_model(self, config: dict) -> int:
        """Detector загварыг worker дотор дахин ачаалах хүсэлт."""
        generation = self._generation.next()
        with self._settings_lock:
            self._pending_model = dict(config)
        self._mailbox.wake()
        return generation

    def set_downscale(self, value):
        """Дараагийн кадруудад detector-ийн оролтыг жижигрүүлэх."""
        with self._settings_lock:
            self._pending_downscale = float(value)
        self._mailbox.wake()

    def set_interval(self, value):
        with self._settings_lock:
            self._pending_interval = int(value)
        self._mailbox.wake()

    @staticmethod
    def _reason(model):
        return str(getattr(model, "fallback_reason", "") or "")

    def _apply_settings(self):
        while True:
            with self._settings_lock:
                model = self._pending_model
                prompts = self._pending_prompts
                downscale = self._pending_downscale
                interval = self._pending_interval
                self._pending_model = None
                self._pending_prompts = None
                self._pending_downscale = None
                self._pending_interval = None
            if model is None and prompts is None and downscale is None and interval is None:
                return
            if interval is not None and self._detector is not None:
                try:
                    self._detector.set_detector_interval(interval)
                except Exception as exc:
                    self.worker_error.emit(
                        f"Detector интервал алдаа: {type(exc).__name__}: {exc}")
                else:
                    self._config["detector_every_n_frames"] = interval
            if downscale is not None and self._detector is not None:
                try:
                    self._detector.set_downscale(downscale)
                except Exception as exc:
                    self.worker_error.emit(
                        f"Detector downscale алдаа: {type(exc).__name__}: {exc}")
                else:
                    self._config["downscale"] = downscale
            if model is not None:
                try:
                    detector = self._factory(dict(model))
                except Exception as exc:
                    self.worker_error.emit(f"Detector загвар ачаалсангүй: {type(exc).__name__}: {exc}")
                else:
                    self._detector = detector
                    self._config = dict(model)
                    self._device_label = getattr(detector, "device_label", "CPU")
                    self.model_loaded.emit({
                        "kind": "detector", "initial": False,
                        "device": self._device_label,
                        "input_size": getattr(self._detector, "size", None),
                        "reason": self._reason(self._detector),
                    })
            if prompts is not None and self._detector is not None:
                try:
                    self._detector.set_prompts(list(prompts))
                except Exception as exc:
                    self.worker_error.emit(f"Prompt солих үед алдаа: {type(exc).__name__}: {exc}")
                else:
                    self._config["prompts"] = list(prompts)
                    self.prompts_updated.emit(tuple(prompts))
            if self._should_stop():
                return

    def _load_initial(self) -> bool:
        try:
            self._detector = self._factory(dict(self._config))
        except Exception as exc:
            self.worker_error.emit(f"Detector загвар ачаалсангүй: {type(exc).__name__}: {exc}")
            return False
        self._device_label = getattr(self._detector, "device_label", "CPU")
        with self._settings_lock:
            interval = self._pending_interval
            self._pending_interval = None
        setter = getattr(self._detector, "set_detector_interval", None)
        if interval is not None and setter is not None:
            try:
                setter(int(interval))
            except Exception as exc:
                self.worker_error.emit(
                    f"Detector интервал алдаа: {type(exc).__name__}: {exc}")
        self.model_loaded.emit({
            "kind": "detector", "initial": True,
            "device": self._device_label,
            "input_size": getattr(self._detector, "size", None),
            "reason": self._reason(self._detector),
        })
        return True

    def _run(self):
        if not self._load_initial():
            return
        while not self._should_stop():
            self._apply_settings()
            if self._should_stop():
                break
            got = self._mailbox.get(timeout=0.05)
            if got is None:
                continue
            job, reset = got
            if job.generation != self._generation.current():
                self._drop()
                continue
            if reset:
                try:
                    self._detector.reset()
                except Exception as exc:
                    self.worker_error.emit(f"Detector reset алдаа: {type(exc).__name__}: {exc}")
            started = time.perf_counter()
            try:
                detections = self._detector.detect(job.frame.bgr, track=job.track)
            except Exception as exc:
                self.worker_error.emit(f"Detector infer алдаа: {type(exc).__name__}: {exc}")
                self.job_finished.emit(job)
                continue
            latency = (time.perf_counter() - started) * 1000
            if job.generation != self._generation.current():
                self._drop()
                continue
            device = getattr(self._detector, "device_label", "CPU")
            if device != self._device_label:
                self._device_label = device
                self.device_changed.emit({
                    "kind": "detector", "device": device,
                    "reason": self._reason(self._detector),
                    "generation": job.generation,
                })
            self.result_ready.emit(DetectorResult(
                job=job, detections=tuple(detections), latency_ms=latency,
                generation=job.generation,
                ran_detection=bool(getattr(self._detector, "last_ran_detection", True)),
            ))
            self.job_finished.emit(job)
        self._mailbox.close()

    def _cleanup(self):
        self._mailbox.close()


class DepthWorker(_WorkerBase):
    """OpenVINO depth загварыг зөвхөн өөрийн QThread дотор ажиллуулна."""

    result_ready = Signal(object)
    job_finished = Signal(object)
    model_loaded = Signal(object)
    device_changed = Signal(object)

    def __init__(self, config: dict, generation: Generation | None = None,
                 depth_factory: Callable[[dict], object] = DepthEstimator):
        super().__init__("ov-m3d-depth")
        self._config = dict(config)
        self._generation = generation or Generation()
        self._factory = depth_factory
        self._depth = None
        self._device_label = "CPU"
        self._mailbox = Mailbox()
        self._settings_lock = threading.Lock()
        self._pending_model = None
        self._pending_interval = None
        self._drop_lock = threading.Lock()
        self.dropped = 0

    @property
    def generation(self) -> Generation:
        return self._generation

    @property
    def depth(self):
        return self._depth

    def wake(self):
        self._mailbox.wake()

    def request_reset(self):
        """Reset cached depth before the next processed depth frame."""
        self._mailbox.request_reset()

    def _drop(self):
        with self._drop_lock:
            self.dropped += 1

    def submit(self, job: FrameJob) -> bool:
        if job.generation != self._generation.current():
            self._drop()
            return False
        return self._mailbox.put(job, job.frame.discontinuity)

    def set_model(self, config: dict) -> int:
        generation = self._generation.next()
        with self._settings_lock:
            self._pending_model = dict(config)
        self._mailbox.wake()
        return generation

    def set_interval(self, value):
        with self._settings_lock:
            self._pending_interval = int(value)
        self._mailbox.wake()

    @staticmethod
    def _reason(model):
        return str(getattr(model, "fallback_reason", "") or "")

    def _apply_interval(self, value):
        if value is None or self._depth is None:
            return
        setter = getattr(self._depth, "set_frame_interval", None)
        if setter is None:
            return
        try:
            setter(int(value))
        except Exception as exc:
            self.worker_error.emit(
                f"Гүний алхам солих алдаа: {type(exc).__name__}: {exc}")
        else:
            self._config["depth_every_n_frames"] = int(value)

    def _apply_settings(self):
        with self._settings_lock:
            model = self._pending_model
            interval = self._pending_interval
            self._pending_model = None
            self._pending_interval = None
        if model is None and interval is None:
            return
        if model is None:
            self._apply_interval(interval)
            return
        try:
            depth = self._factory(dict(model))
        except Exception as exc:
            self.worker_error.emit(f"Depth загвар ачаалсангүй: {type(exc).__name__}: {exc}")
            return
        self._depth = depth
        self._config = dict(model)
        self._apply_interval(interval)
        self._device_label = getattr(depth, "device", "CPU")
        self.model_loaded.emit({
            "kind": "depth", "initial": False,
            "device": self._device_label,
            "reason": self._reason(self._depth),
        })

    def _load_initial(self) -> bool:
        try:
            self._depth = self._factory(dict(self._config))
        except Exception as exc:
            self.worker_error.emit(f"Depth загвар ачаалсангүй: {type(exc).__name__}: {exc}")
            return False
        self._device_label = getattr(self._depth, "device", "CPU")
        setter = getattr(self._depth, "set_frame_interval", None)
        if setter is not None:
            with self._settings_lock:
                interval = self._pending_interval
                self._pending_interval = None
            if interval is not None:
                try:
                    setter(int(interval))
                except Exception as exc:
                    self.worker_error.emit(
                        f"Гүний алхам солих алдаа: {type(exc).__name__}: {exc}")
        self.model_loaded.emit({
            "kind": "depth", "initial": True,
            "device": self._device_label,
            "reason": self._reason(self._depth),
        })
        return True

    def _run(self):
        if not self._load_initial():
            return
        while not self._should_stop():
            self._apply_settings()
            if self._should_stop():
                break
            got = self._mailbox.get(timeout=0.05)
            if got is None:
                continue
            job, reset = got
            if job.generation != self._generation.current():
                self._drop()
                continue
            if reset:
                try:
                    self._depth.reset()
                except Exception as exc:
                    self.worker_error.emit(f"Depth reset алдаа: {type(exc).__name__}: {exc}")
            started = time.perf_counter()
            try:
                estimate_raw = getattr(self._depth, "estimate_raw", None)
                if estimate_raw is None:
                    depth = self._depth.estimate(job.frame.bgr, job.frame.index,
                                                 job.intrinsics.fx)
                else:
                    depth = estimate_raw(job.frame.bgr, job.frame.index)
                    if self._depth.last_frame_index != job.frame.index:
                        # Завсрын кадрт хуучин гүнийг шинэ дугаараар дамжуулахгүй.
                        self.job_finished.emit(job)
                        continue
            except Exception as exc:
                self.worker_error.emit(f"Depth infer алдаа: {type(exc).__name__}: {exc}")
                self.job_finished.emit(job)
                continue
            latency = (time.perf_counter() - started) * 1000
            if job.generation != self._generation.current():
                self._drop()
                continue
            device = getattr(self._depth, "device", "CPU")
            if device != self._device_label:
                self._device_label = device
                self.device_changed.emit({
                    "kind": "depth", "device": device,
                    "reason": self._reason(self._depth),
                    "generation": job.generation,
                })
            self.result_ready.emit(DepthResult(
                job=job, depth=depth, latency_ms=latency,
                generation=job.generation,
                device=device,
            ))
            self.job_finished.emit(job)
        self._mailbox.close()

    def _cleanup(self):
        self._mailbox.close()


class CaptureWorker(_WorkerBase):
    """MediaSource-ийг нэг удаа уншиж, detector/depth-д ижил FrameJob дамжуулна.

    ``apply_undistort`` өгөгдсөн бол зөвхөн source-ийн ``_prepare`` дотор нэг
    удаа remap хийгдэж, дараа нь ижил BGR кадр хоёр consumer руу явна.
    """

    frame_ready = Signal(object)
    stream_frame_available = Signal()
    source_changed = Signal(object)
    source_eof = Signal()
    stream_status_changed = Signal(str)

    def __init__(self, source: MediaSource, generation: Generation | None = None,
                 *, apply_undistort: bool | None = None,
                 paused: bool = False):
        super().__init__("ov-m3d-capture")
        self._source = source
        self._generation = generation or Generation()
        self._apply_undistort = apply_undistort
        self._paused = bool(paused)
        self._control = threading.Condition()
        self._commands = deque()
        self._consumers = []
        self._next_at = 0.0
        self._image_emitted = False
        self._eof = False
        self._stream_state = None
        self._source_announced = False
        self.coalesce_stream_frames = False
        self._latest_stream_job = None
        self.dropped_frames = 0
        self._source_fps = 0.0
        self._last_emit_at = None

    @property
    def generation(self) -> Generation:
        return self._generation

    @property
    def source(self) -> MediaSource:
        with self._control:
            return self._source

    @property
    def paused(self) -> bool:
        with self._control:
            return self._paused

    def wake(self):
        with self._control:
            self._control.notify_all()

    def take_latest_stream_frame(self) -> FrameJob | None:
        with self._control:
            job = self._latest_stream_job
            self._latest_stream_job = None
            return job

    def take_latest_live_frame(self) -> FrameJob | None:
        return self.take_latest_stream_frame()

    def add_consumer(self, callback: Callable[[FrameJob], None]):
        with self._control:
            self._consumers.append(callback)

    def remove_consumer(self, callback: Callable[[FrameJob], None]):
        with self._control:
            try:
                self._consumers.remove(callback)
            except ValueError:
                pass

    def play(self):
        with self._control:
            self._paused = False
            self._next_at = time.monotonic()
            self._control.notify_all()

    def pause(self):
        with self._control:
            self._paused = True
            self._control.notify_all()

    def toggle_pause(self):
        with self._control:
            self._paused = not self._paused
            if not self._paused:
                self._next_at = time.monotonic()
            self._control.notify_all()

    def request_seek(self, index: int) -> int:
        generation = self._generation.next()
        with self._control:
            self._commands.append(("seek", int(index)))
            self._control.notify_all()
        return generation

    def request_step(self, delta: int) -> int:
        generation = self._generation.next()
        with self._control:
            self._commands.append(("step", int(delta)))
            self._control.notify_all()
        return generation

    def request_source(self, source: MediaSource) -> int:
        generation = self._generation.next()
        with self._control:
            self._commands.append(("source", source))
            self._control.notify_all()
        return generation

    def set_undistort(self, enabled: bool) -> int:
        generation = self._generation.next()
        with self._control:
            self._commands.append(("undistort", bool(enabled)))
            self._control.notify_all()
        return generation

    def _wait_control(self, timeout: float | None):
        with self._control:
            if self._commands or self._should_stop():
                return
            self._control.wait(timeout)

    def _open(self, source: MediaSource):
        if self._apply_undistort is not None:
            source.set_undistort(self._apply_undistort)
        source.open()
        with self._control:
            self._source = source
            self._image_emitted = False
            self._eof = False
            self._next_at = time.monotonic()
        self._stream_state = None
        self._source_announced = False
        if self._publish_stream_state() is None:
            self._announce_source()

    def _publish_stream_state(self):
        state = getattr(self._source, "stream_state", None)
        if state is not None and state != self._stream_state:
            self._stream_state = state
            self.stream_status_changed.emit(state)
        return state

    def _announce_source(self):
        source = self._source
        self._source_announced = True
        self.source_changed.emit({
            "kind": source.kind, "fps": source.fps,
            "frame_count": source.frame_count,
            "is_stream": getattr(source, "is_stream", False),
            "stream_state": self._stream_state,
        })

    def _emit(self, frame: Frame, generation: int, capture_ms: float = 0.0):
        if self._should_stop() or frame is None or generation != self._generation.current():
            self.dropped_frames += 1
            return
        intrinsics = self._source.intrinsics
        if intrinsics is None:
            self.worker_error.emit("Кадрын дотоод үзүүлэлт тооцогдоогүй байна.")
            return
        now = time.monotonic()
        if self._last_emit_at is not None:
            interval = max(1e-6, now - self._last_emit_at)
            observed = 1.0 / interval
            self._source_fps = (
                observed if not self._source_fps
                else self._source_fps * 0.9 + observed * 0.1
            )
        self._last_emit_at = now
        source_fps = getattr(self._source, "fps", None)
        if not isinstance(source_fps, (int, float)) or not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = self._source_fps
        job = FrameJob(
            frame=frame,
            generation=generation,
            intrinsics=intrinsics,
            track=self._source.kind != "image",
            source_kind=self._source.kind,
            is_stream=getattr(self._source, "is_stream", False),
            capture_ms=float(frame.capture_ms or capture_ms),
            source_fps=float(source_fps or 0.0),
            captured_at=float(frame.captured_at),
        )
        with self._control:
            consumers = tuple(self._consumers)
            coalesce = self.coalesce_stream_frames and (
                job.is_stream or job.source_kind == "camera"
            )
            pending = self._latest_stream_job
            if coalesce:
                latest = job
                if (pending is not None and pending.generation == job.generation
                        and pending.frame.discontinuity and not job.frame.discontinuity):
                    latest = replace(job, frame=replace(frame, discontinuity=True))
                self._latest_stream_job = latest
        if coalesce:
            if pending is None:
                self.stream_frame_available.emit()
            else:
                self.dropped_frames += 1
        else:
            self.frame_ready.emit(job)
        for consumer in consumers:
            try:
                consumer(job)
            except Exception as exc:
                self.worker_error.emit(f"Consumer алдаа: {type(exc).__name__}: {exc}")

    def _process_commands(self):
        while True:
            with self._control:
                if not self._commands:
                    return
                kind, payload = self._commands.popleft()
            try:
                generation = self._generation.current()
                if kind == "seek":
                    frame = self._source.seek(payload)
                    self._image_emitted = True
                    self._eof = False
                    self._next_at = time.monotonic()
                    if frame is not None:
                        self._emit(frame, generation)
                elif kind == "step":
                    frame = self._source.step(payload)
                    self._image_emitted = True
                    self._eof = False
                    self._next_at = time.monotonic()
                    if frame is not None:
                        self._emit(frame, generation)
                elif kind == "source":
                    old = self._source
                    self._open(payload)
                    if payload is not old:
                        old.release()
                elif kind == "undistort":
                    self._apply_undistort = payload
                    self._source.set_undistort(payload)
                    if self._source.kind == "image":
                        frame = self._source.seek(0)
                        self._image_emitted = True
                        if frame is not None:
                            self._emit(frame, generation)
            except Exception as exc:
                self.worker_error.emit(f"Медиа командын алдаа: {type(exc).__name__}: {exc}")
            if self._should_stop():
                return

    def _run(self):
        try:
            self._open(self._source)
            while not self._should_stop():
                self._process_commands()
                if self._should_stop():
                    break
                source = self._source
                if source.kind == "image":
                    if not self._image_emitted:
                        generation = self._generation.current()
                        read_started = time.perf_counter()
                        frame = source.read()
                        read_ms = (time.perf_counter() - read_started) * 1000.0
                        self._image_emitted = frame is not None
                        if frame is not None:
                            self._emit(frame, generation, capture_ms=read_ms)
                    self._wait_control(None)
                    continue
                if self._paused:
                    stream = self._publish_stream_state()
                    self._wait_control(0.1 if stream is not None else None)
                    continue
                if source.kind == "video" and self._next_at:
                    delay = self._next_at - time.monotonic()
                    if delay > 0:
                        self._wait_control(delay)
                        continue
                generation = self._generation.current()
                read_started = time.perf_counter()
                frame = source.read()
                read_ms = (time.perf_counter() - read_started) * 1000.0
                stream = self._publish_stream_state()
                if frame is None:
                    if getattr(source, "is_stream", False):
                        if stream is None:
                            self._wait_control(0.1)
                        continue
                    self._eof = True
                    self._paused = True
                    self.source_eof.emit()
                    continue
                with self._control:
                    paused = self._paused
                if paused:
                    self._next_at = time.monotonic()
                    continue
                if generation == self._generation.current():
                    if not self._source_announced:
                        self._announce_source()
                    self._emit(frame, generation, capture_ms=read_ms)
                else:
                    self.dropped_frames += 1
                if source.kind == "video":
                    period = 1.0 / (source.fps or 30.0)
                    self._next_at = max(self._next_at + period, time.monotonic())
        except Exception as exc:
            self.worker_error.emit(f"Capture алдаа: {type(exc).__name__}: {exc}")
        finally:
            with self._control:
                self._commands.clear()
            try:
                self._source.release()
            except Exception as exc:
                self.worker_error.emit(f"Эх сурвалж хаах үед алдаа: {type(exc).__name__}: {exc}")

    def _cleanup(self):
        self.wake()


class WriterWorker(_WorkerBase):
    """Bounded queue бүхий видео бичигч; удаан дискэн дээр GUI блоклохгүй."""

    def __init__(self, writer, max_queue: int = 8):
        super().__init__("ov-m3d-writer")
        if max_queue < 1:
            raise ValueError("Writer queue хэмжээ эерэг байна.")
        self._writer = writer
        self._max_queue = int(max_queue)
        self._condition = threading.Condition()
        self._queue = deque()
        self.dropped = 0
        self.written = 0

    def request_reset(self):
        """Mark the next delivered frame as a discontinuity without queueing it."""
        with self._condition:
            self._pending_reset = True
            self._condition.notify_all()

    def wake(self):
        with self._condition:
            self._condition.notify_all()

    def submit(self, frame) -> bool:
        with self._condition:
            if self._should_stop():
                return False
            if len(self._queue) >= self._max_queue:
                self._queue.popleft()
                self.dropped += 1
            self._queue.append(frame)
            self._condition.notify_all()
            return True

    def _write(self, frame):
        write = getattr(self._writer, "write", None)
        if write is None:
            self._writer(frame)
        else:
            write(frame)

    def _close_writer(self):
        release = getattr(self._writer, "release", None)
        if callable(release):
            release()
            return
        close = getattr(self._writer, "close", None)
        if callable(close):
            close()

    def _run(self):
        try:
            while True:
                with self._condition:
                    while not self._queue and not self._should_stop():
                        self._condition.wait()
                    if not self._queue and self._should_stop():
                        break
                    frame = self._queue.popleft()
                self._write(frame)
                self.written += 1
        finally:
            self._close_writer()


class ExportWorker(_WorkerBase):
    """Нэг экспортын ажлыг GUI-ээс тусдаа QThread дээр гүйцэтгэнэ."""

    completed = Signal(object)

    def __init__(self, task, *args, **kwargs):
        super().__init__("ov-m3d-export")
        self._task = task
        self._args = args
        self._kwargs = kwargs

    def _run(self):
        self.completed.emit(self._task(*self._args, **self._kwargs))


class PipelineWorkers:
    """Capture гаралтыг detector ба depth руу яг нэг FrameJob болгон холбоно."""

    def __init__(self, source: MediaSource, detector_config: dict,
                 depth_config: dict, generation: Generation | None = None,
                 detector_factory=Detector, depth_factory=DepthEstimator):
        self.generation = generation or Generation()
        self.capture = CaptureWorker(source, self.generation)
        self.detector = DetectorWorker(detector_config, self.generation,
                                       detector_factory=detector_factory)
        self.depth = DepthWorker(depth_config, self.generation,
                                 depth_factory=depth_factory)
        self.capture.add_consumer(self.detector.submit)
        self.capture.add_consumer(self.depth.submit)

    def start(self):
        self.detector.start()
        self.depth.start()
        self.capture.start()

    def stop(self, timeout_ms: int | None = 1000) -> bool:
        workers = (self.capture, self.detector, self.depth)
        for worker in workers:
            worker.request_stop()
        return all(worker.stop(timeout_ms) for worker in workers)
