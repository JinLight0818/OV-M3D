"""Offscreen desktop smoke test: image, ruler, side-by-side, settings, close."""

import os
from threading import Event
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDoubleSpinBox
import pytest

from src.media.media_source import CameraIntrinsics, Frame
from src.ui import main_window as main_window_module
from src.ui.main_window import MainWindow
from src.ui.worker import (
    DepthResult,
    DepthWorker,
    DetectorResult,
    DetectorWorker,
    FrameJob,
    Generation,
)


class StubDetector:
    device_label = "CPU (Stub)"

    def __init__(self):
        self.prompts = ("cup",)
        self.calls = []
        self.reset_calls = 0

    def detect(self, frame, track=True):
        self.calls.append((frame.shape, track, tuple(self.prompts)))
        return [SimpleNamespace(track_id=1, label="cup",
                                box=(20.0, 20.0, 100.0, 100.0),
                                confidence=0.9)]

    def reset(self):
        self.reset_calls += 1

    def set_prompts(self, words):
        self.prompts = tuple(words)


class StubDepth:
    device = "CPU (Stub)"

    def __init__(self):
        self.calls = []
        self.reset_calls = 0

    def estimate(self, frame, index, fx):
        self.calls.append((frame.shape, index, fx))
        return np.full(frame.shape[:2], 1.5, np.float32)

    def reset(self):
        self.reset_calls += 1


@pytest.fixture(scope="session")
def app():
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def wait_until(app, predicate, timeout=4.0):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        QTest.qWait(10)
    return False


def test_main_window_smoke(tmp_path, app):
    image_path = tmp_path / "smoke.png"
    image = np.full((120, 160, 3), 90, np.uint8)
    cv2.rectangle(image, (20, 20), (100, 100), (180, 180, 180), -1)
    assert cv2.imwrite(str(image_path), image)

    generation = Generation()
    stub_detector = StubDetector()
    stub_depth = StubDepth()
    detector = DetectorWorker({}, generation,
                              detector_factory=lambda config: stub_detector)
    depth = DepthWorker({}, generation,
                        depth_factory=lambda config: stub_depth)
    config = {
        "detector": {"confidence": 0.1, "prompts": ["cup"],
                     "ir_path": "models/detector.xml"},
        "depth": {"device": "CPU", "depth_scale": 1.0,
                  "ir_path": "models/depth.xml"},
        "sampling": {"fraction": 0.38, "percentile": 30},
        "smoothing": {"method": "ema", "alpha": 0.35},
        "bev_range_m": 4.0,
        "proximity_warning_m": 0.30,
    }
    window = MainWindow(config=config, detector_worker=detector,
                        depth_worker=depth, generation=generation)
    window.resize(1100, 780)
    window.show()
    app.processEvents()
    try:
        window.open_image(str(image_path))
        assert wait_until(app, lambda: window.current_frame is not None)
        assert wait_until(app, lambda: window.raw_depth is not None)
        assert wait_until(app, lambda: bool(window.objects))
        assert window.intrinsics is not None
        assert window.intrinsics.width == 160
        assert window.intrinsics.height == 120

        # Ruler A → B on the still image.
        window.controls.measurement_mode_combo.setCurrentText("Ruler")
        app.processEvents()
        viewport = window.viewport
        assert viewport.transform is not None
        a = viewport.transform.image_to_widget(40, 60)
        b = viewport.transform.image_to_widget(120, 60)
        assert a is not None and b is not None
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(a[0]), round(a[1])))
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(b[0]), round(b[1])))
        app.processEvents()
        assert len(viewport.ruler_measurements) == 1

        # Side-by-side rendering and mapping.
        window.controls.visual_mode_combo.setCurrentText("Side-by-Side")
        app.processEvents()
        assert viewport.mode == "Side-by-Side"
        assert viewport.canvas is not None
        assert viewport.canvas.shape[1] == 2 * window.current_frame.shape[1]

        # Ruler also works on the depth half of the side-by-side canvas.
        width = window.current_frame.shape[1]
        c = viewport.transform.image_to_widget(width + 40, 60)
        d = viewport.transform.image_to_widget(width + 120, 60)
        assert c is not None and d is not None
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(c[0]), round(c[1])))
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(d[0]), round(d[1])))
        app.processEvents()
        assert len(viewport.ruler_measurements) == 2

        # Manual intrinsics refresh on the cached frame.
        window.controls.fx_spin.setValue(111.0)
        window.controls.intrinsics_apply_button.click()
        app.processEvents()
        assert window.intrinsics.fx == pytest.approx(111.0)
        assert window.intrinsics_locked is True

        # Prompt change must be applied inside the worker and re-run the still frame.
        before_calls = len(stub_detector.calls)
        window.controls.prompts_edit.setText("cup, phone")
        window.controls.prompt_apply_button.click()
        assert wait_until(app, lambda: stub_detector.prompts == ("cup", "phone"))
        assert wait_until(app, lambda: len(stub_detector.calls) > before_calls)
        assert window.generation.current() > 0

        # Background snapshot/CSV export; no GUI-thread file write.
        window.output_dir = tmp_path
        window.controls.set_output_dir(tmp_path)
        window.controls.snapshot_button.click()
        assert wait_until(app, lambda: any(tmp_path.glob("*.png")))
        assert wait_until(app, lambda: any(tmp_path.glob("*.json")))
        window.controls.csv_button.click()
        assert wait_until(app, lambda: any(tmp_path.glob("*.csv")))
        assert any(path.read_bytes().startswith(b"\xef\xbb\xbf")
                   for path in tmp_path.glob("*.csv"))

        # Record the current processed canvas through WriterWorker.
        window.controls.record_button.click()
        QTest.qWait(30)
        window.controls.record_button.click()
        assert wait_until(app, lambda: any(tmp_path.glob("*.mp4")))
    finally:
        window.shutdown()
        window.close()
        app.processEvents()

    assert detector.isRunning() is False
    assert depth.isRunning() is False


class FakeStreamSource:
    kind = "camera"
    is_live = True
    is_stream = True
    fps = 20.0
    frame_count = None
    apply_undistort = False
    apply_calibration = False

    def __init__(self, url):
        self.index = url
        self.intrinsics = CameraIntrinsics(50.0, 50.0, 32.0, 24.0, 64, 48)
        self._read = 0
        self.released = False
        self.undistort = []

    def set_undistort(self, enabled):
        self.undistort.append(bool(enabled))

    def open(self):
        self._read = 0

    def read(self):
        if self._read:
            return None
        self._read += 1
        return Frame(np.full((48, 64, 3), 70, np.uint8), 0, 0.0, True)

    def release(self):
        self.released = True


@pytest.mark.parametrize(("url", "endpoint"), [
    ("http://192.168.1.20:8080/video", "http://192.168.1.20:8080/video"),
    ("rtsp://user:password@host:8554/live?token=secret", "rtsp://host:8554/live"),
])
def test_stream_url_ui_and_qsettings(tmp_path, app, monkeypatch, url, endpoint):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("stream/last_url", "rtsp://legacy:secret@host/previous")
    generation = Generation()
    detector = DetectorWorker({}, generation,
                              detector_factory=lambda config: StubDetector())
    depth = DepthWorker({}, generation,
                        depth_factory=lambda config: StubDepth())
    config = {
        "detector": {"confidence": 0.1, "prompts": ["cup"],
                     "ir_path": "models/detector.xml"},
        "depth": {"device": "CPU", "depth_scale": 1.0,
                  "ir_path": "models/depth.xml"},
        "sampling": {"fraction": 0.38, "percentile": 30},
        "smoothing": {"method": "ema", "alpha": 0.35},
        "bev_range_m": 4.0,
        "proximity_warning_m": 0.30,
    }
    monkeypatch.setattr(main_window_module, "CameraSource",
                        lambda value, **kwargs: FakeStreamSource(value))
    window = MainWindow(config=config, detector_worker=detector,
                        depth_worker=depth, generation=generation,
                        settings=settings)
    window.resize(1000, 720)
    window.show()
    app.processEvents()
    try:
        assert window.controls.stream_url() == "rtsp://host/previous"
        assert "legacy" not in (tmp_path / "settings.ini").read_text(encoding="utf-8")
        window.controls.stream_url_edit.setText("ftp://bad-stream")
        window.controls.connect_stream_button.click()
        app.processEvents()
        assert "http" in window.controls.status_label.text()

        window.controls.stream_url_edit.setText(url)
        window.controls.connect_stream_button.click()
        assert wait_until(app, lambda: window.current_frame is not None)
        assert window.source_kind == "camera"
        assert window.is_stream is True
        assert window.intrinsics.origin == "fallback"
        assert wait_until(app, lambda: settings.value("stream/last_url") == endpoint)
        assert window.source_ref == endpoint
        assert "password" not in window.controls.status_label.text()
        persisted = (tmp_path / "settings.ini").read_text(encoding="utf-8")
        assert "password" not in persisted and "secret" not in persisted
        assert "IP camera" in window.controls.source_label.text()
    finally:
        window.shutdown()
        window.close()
        app.processEvents()

    # A fresh window loads the last successful URL from QSettings.
    generation2 = Generation()
    detector2 = DetectorWorker({}, generation2,
                               detector_factory=lambda config: StubDetector())
    depth2 = DepthWorker({}, generation2,
                         depth_factory=lambda config: StubDepth())
    window2 = MainWindow(config=config, detector_worker=detector2,
                         depth_worker=depth2, generation=generation2,
                         settings=settings)
    try:
        assert window2.controls.stream_url() == endpoint
    finally:
        window2.shutdown()
        window2.close()
        app.processEvents()


def test_source_switch_waits_for_capture_release_without_blocking_gui(tmp_path, app, monkeypatch):
    released = Event()
    begin_release = Event()
    first = FakeStreamSource("http://host/first")
    second = FakeStreamSource("http://host/second")

    def release_first():
        begin_release.set()
        released.wait(2)

    monkeypatch.setattr(first, "release", release_first)
    sources = {first.index: first, second.index: second}
    monkeypatch.setattr(main_window_module, "CameraSource", lambda url, **kwargs: sources[url])
    generation = Generation()
    window = MainWindow(
        config={}, calibration={},
        detector_worker=DetectorWorker({}, generation, lambda config: StubDetector()),
        depth_worker=DepthWorker({}, generation, lambda config: StubDepth()),
        generation=generation,
        settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
    )
    try:
        window.open_stream(first.index)
        assert wait_until(app, lambda: window.current_frame is not None)
        retiring = window.capture
        window.open_stream(second.index)
        assert wait_until(app, begin_release.is_set)
        assert retiring.isRunning()
        assert not window.capture.isRunning()
        assert window.current_frame is None
        released.set()
        assert wait_until(app, lambda: window.current_frame is not None)
        assert not window._retired_captures
        assert window.source_ref == second.index
    finally:
        released.set()
        window.shutdown()
        window.close()
        app.processEvents()


def _camera_job(index, generation, width=80, height=48):
    frame = Frame(np.full((height, width, 3), index, np.uint8), index, index / 30)
    k = CameraIntrinsics(40.0, 40.0, width / 2, height / 2, width, height)
    return FrameJob(frame, generation.current(), k, source_kind="camera")


def test_known_distance_profile_and_frame_pairing(tmp_path, app, monkeypatch):
    path = tmp_path / "calibration.ini"
    settings = QSettings(str(path), QSettings.Format.IniFormat)
    config = {"depth": {"train_focal_px": 40.0, "focal_reference_width": 80}}
    generation = Generation()
    window = MainWindow(config, calibration={}, generation=generation, settings=settings)
    first = _camera_job(0, generation)
    second = _camera_job(1, generation)
    third = _camera_job(2, generation)
    detection = SimpleNamespace(track_id=1, label="cup", box=(20, 10, 60, 38), confidence=0.9)
    raw = np.full(first.frame.bgr.shape[:2], 2.0, np.float32)
    try:
        window.source_ref = "0"
        window._on_frame(first)
        window._on_depth(DepthResult(first, raw, 1.0, generation.current(), "CPU"))
        window._on_frame(second)
        window._on_detections(DetectorResult(second, (detection,), 1.0, generation.current()))
        assert not window.objects
        window._on_depth(DepthResult(second, raw, 1.0, generation.current(), "CPU"))
        assert window.objects

        window._on_frame(third)
        window._on_detections(DetectorResult(third, (detection,), 1.0, generation.current()))
        assert "хэмжилт +1" in window.controls.metric_label.text()
        assert window._snapshot_record()["frame_index"] == 1

        window.controls.hfov_spin.setValue(90.0)
        window.controls.hfov_apply_button.click()
        assert window.intrinsics.fx == pytest.approx(40.0)
        assert window.objects[0]["xyz_m"][2] == pytest.approx(2.0)

        def enter_distance(dialog):
            dialog.findChild(QDoubleSpinBox).setValue(4.0)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(QDialog, "exec", enter_distance)
        window.controls.distance_calibration_button.click()
        assert window.depth_scale == pytest.approx(2.0)
        assert window.objects[0]["xyz_m"][2] == pytest.approx(4.0)
        np.testing.assert_array_equal(raw, 2.0)
    finally:
        window.close()

    reopened = MainWindow(config, calibration={}, generation=generation,
                          settings=QSettings(str(path), QSettings.Format.IniFormat))
    try:
        reopened.source_ref = "0"
        reopened._on_frame(first)
        assert reopened.depth_scale == pytest.approx(2.0)
        assert reopened.intrinsics.fx == pytest.approx(40.0)
        reopened._on_frame(_camera_job(3, generation, width=160, height=96))
        assert reopened.depth_scale == pytest.approx(1.0)
        reopened.source_ref = "1"
        reopened._on_frame(first)
        assert reopened.depth_scale == pytest.approx(1.0)
    finally:
        reopened.close()


def test_live_analysis_submits_the_same_latest_frame_to_both_workers(app):
    class IndexedDetector(StubDetector):
        def detect(self, frame, track=True):
            self.calls.append(int(frame[0, 0, 0]))
            return ()

    generation = Generation()
    stub_detector, stub_depth = IndexedDetector(), StubDepth()
    detector = DetectorWorker({}, generation, detector_factory=lambda config: stub_detector)
    depth = DepthWorker({}, generation, depth_factory=lambda config: stub_depth)
    window = MainWindow({}, calibration={}, detector_worker=detector, depth_worker=depth,
                        generation=generation)
    detector.start()
    depth.start()
    try:
        for index in range(8):
            window._on_frame(_camera_job(index, generation))
        assert wait_until(app, lambda: window.depth_frame_index == 7
                          and window.detection_frame_index == 7)
        assert stub_detector.calls == [0, 7]
        assert [index for _, index, _ in stub_depth.calls] == [0, 7]
    finally:
        window.close()
