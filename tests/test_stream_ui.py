"""Desktop source presets, camera picker, HUD timing and measurement-off mode."""

import os
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from src.media.devices import VideoDevice
from src.media.media_source import CameraIntrinsics, Frame
from src.ui import main_window as main_window_module
from src.ui.controls import STREAM_PRESETS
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
    fallback_reason = ""

    def detect(self, frame, track=True):
        return []

    def reset(self):
        pass

    def set_prompts(self, words):
        pass

    def set_downscale(self, value):
        self.downscale = value


class StubDepth:
    device = "CPU (Stub)"
    fallback_reason = ""

    def estimate(self, frame, index, fx):
        return np.full(frame.shape[:2], 1.5, np.float32)

    def estimate_raw(self, frame, index):
        self.last_frame_index = index
        return np.full(frame.shape[:2], 1.5, np.float32)

    def reset(self):
        pass

    def set_frame_interval(self, value):
        self.every = value


@pytest.fixture(scope="session")
def app():
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _window(tmp_path, *, settings=None):
    settings = settings or QSettings(
        str(tmp_path / "settings.ini"), QSettings.Format.IniFormat
    )
    generation = Generation()
    return MainWindow(
        config={},
        calibration={},
        detector_worker=DetectorWorker(
            {}, generation, detector_factory=lambda _config: StubDetector()
        ),
        depth_worker=DepthWorker(
            {}, generation, depth_factory=lambda _config: StubDepth()
        ),
        generation=generation,
        settings=settings,
    )


def _job(generation, *, age_s=0.05, capture_ms=7.0, source_fps=24.0):
    frame = Frame(
        np.full((48, 64, 3), 70, np.uint8),
        3,
        0.1,
        True,
        capture_ms,
        time.monotonic() - age_s,
    )
    intrinsics = CameraIntrinsics(50.0, 50.0, 32.0, 24.0, 64, 48)
    return FrameJob(
        frame,
        generation.current(),
        intrinsics,
        source_kind="camera",
        is_stream=False,
        capture_ms=capture_ms,
        source_fps=source_fps,
        captured_at=frame.captured_at,
    )


def test_stream_presets_fill_url_and_persist(tmp_path, app):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("stream/preset", "usb")
    window = _window(tmp_path, settings=settings)
    try:
        usb_url = next(url for key, _title, url in STREAM_PRESETS if key == "usb")
        wifi_url = next(url for key, _title, url in STREAM_PRESETS if key == "wifi")
        assert window.controls.stream_preset() == "usb"
        assert window.controls.stream_url() == usb_url
        index = window.controls.stream_preset_combo.findData("wifi")
        window.controls.stream_preset_combo.setCurrentIndex(index)
        app.processEvents()
        assert window.controls.stream_url() == wifi_url
        assert settings.value("stream/preset") == "wifi"

        window.controls.stream_url_edit.setText("http://custom.example/video")
        window.controls.stream_url_edit.textEdited.emit("http://custom.example/video")
        app.processEvents()
        assert window.controls.stream_preset() == "custom"
        assert settings.value("stream/preset") == "custom"
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_camera_picker_uses_sysfs_names_and_selected_index(tmp_path, app, monkeypatch):
    devices = (
        VideoDevice(2, "USB Camera", "/dev/video2", True),
        VideoDevice(5, "Integrated Camera", "/dev/video5", True),
    )
    monkeypatch.setattr(main_window_module, "list_video_devices", lambda: devices)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("camera/last_index", 5)
    window = _window(tmp_path, settings=settings)
    try:
        assert window.controls.camera_combo.count() == 2
        assert window.controls.camera_combo.currentData() == 5
        assert "Integrated Camera" in window.controls.camera_combo.currentText()
        opened = []
        window.open_camera = lambda index, width, height: opened.append(index)
        window.controls.camera_combo.setCurrentIndex(0)
        window.controls.open_camera_button.click()
        app.processEvents()
        assert opened == [2]
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_timing_hud_shows_source_age_and_stages(tmp_path, app):
    window = _window(tmp_path)
    try:
        generation = window.generation
        window._on_frame(_job(generation))
        app.processEvents()
        text = window.controls.timing_label.text()
        assert "Эх 24.0 fps" in text
        assert "capture 7.0" in text
        assert "frame age" in text
        assert window.viewport._timing_hud["source_fps"] == pytest.approx(24.0)
        assert window.viewport._timing_hud["capture_ms"] == pytest.approx(7.0)
        assert window.viewport._timing_hud["end_to_end_ms"] >= 0
        window.detector.dropped = 2
        window.depth.dropped = 1
        window._update_performance_hud()
        assert "drop 3" in window.controls.timing_label.text()
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_measurement_disabled_runs_detection_without_depth(tmp_path, app):
    window = _window(tmp_path)
    try:
        generation = window.generation
        job = _job(generation)
        window._on_frame(job)
        window.controls.measurement_disabled_checkbox.setChecked(True)
        app.processEvents()
        assert window.measurement_enabled is False
        detection = SimpleNamespace(
            track_id=1, label="cup", box=(12.0, 10.0, 50.0, 40.0), confidence=0.9
        )
        window._on_detections(
            DetectorResult(job, (detection,), 3.0, generation.current())
        )
        app.processEvents()
        assert window.objects
        assert window.objects[0]["distance_m"] is None
        assert window.objects[0]["xyz_m"] is None
        assert window.viewport.canvas is not None
        assert "Идэвхгүй" in window.controls.measurement_disabled_checkbox.text()
        window._on_depth(
            DepthResult(
                job,
                np.full((48, 64), 2.0, np.float32),
                2.0,
                generation.current(),
                "CPU",
            )
        )
        assert window.raw_depth is None
        window.controls.measurement_disabled_checkbox.setChecked(False)
        app.processEvents()
        assert window.measurement_enabled is True
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_model_device_and_fallback_reason_reach_status_bar(tmp_path, app):
    window = _window(tmp_path)
    try:
        window._on_model_loaded({
            "kind": "depth", "device": "CPU",
            "reason": "RuntimeError: GPU эрх хүрэхгүй",
        })
        app.processEvents()
        assert "GPU эрх хүрэхгүй" in window.controls.fallback_label.text()
        assert "GPU эрх хүрэхгүй" in window.statusBar().currentMessage()
        assert "Depth төхөөрөмж: CPU" in window.controls.device_label.text()
        window._on_model_loaded({
            "kind": "detector", "device": "CPU (OpenVINO)", "reason": "",
        })
        app.processEvents()
        assert "Detector: CPU (OpenVINO)" in window.controls.device_label.text()
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_detector_interval_and_device_controls(tmp_path, app):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = _window(tmp_path, settings=settings)
    try:
        window.controls.detector_interval_spin.setValue(3)
        app.processEvents()
        assert window.detector_interval == 3
        assert settings.value("performance/detector_interval") in (3, "3")
        assert window.detector._pending_interval == 3

        window.controls.detector_device_combo.setCurrentText("GPU")
        app.processEvents()
        assert window.detector_device == "GPU"
        assert window.detector_config["device"] == "GPU"
        assert window.detector._pending_model["device"] == "GPU"
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_active_detector_input_size_reaches_hud(tmp_path, app):
    window = _window(tmp_path)
    try:
        window._on_model_loaded({
            "kind": "detector", "device": "CPU (OpenVINO)",
            "input_size": 320, "reason": "",
        })
        window._update_performance_hud()
        app.processEvents()
        assert "320px" in window.controls.device_label.text()
        assert "Detector 0.0 fps · Display 0.0 fps" in window.controls.timing_label.text()
        assert window.viewport._timing_hud["detector_device"].endswith("320px")
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_predicted_detection_is_marked_in_detection_only_mode(tmp_path, app):
    window = _window(tmp_path)
    try:
        generation = window.generation
        job = _job(generation)
        window._on_frame(job)
        window.controls.measurement_disabled_checkbox.setChecked(True)
        app.processEvents()
        detection = SimpleNamespace(
            track_id=1, label="cup", box=(12.0, 10.0, 50.0, 40.0),
            confidence=0.9, predicted=True, age_frames=2,
        )
        window._on_detections(
            DetectorResult(job, (detection,), 0.1, generation.current(), ran_detection=False)
        )
        app.processEvents()
        assert window.objects[0]["predicted"] is True
        table_label = window.controls.objects_table.item(0, 1).text()
        assert "таамаглал" in table_label
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_predicted_detection_uses_latest_paired_depth(tmp_path, app):
    window = _window(tmp_path)
    try:
        generation = window.generation
        job = _job(generation)
        window._on_frame(job)
        window._on_depth(DepthResult(
            job, np.full((48, 64), 2.0, np.float32), 1.0,
            generation.current(), "CPU (Stub)",
        ))
        detection = SimpleNamespace(
            track_id=3, label="cup", box=(20.0, 16.0, 44.0, 40.0),
            confidence=0.8, predicted=True, age_frames=1,
        )
        window._on_detections(DetectorResult(
            job, (detection,), 0.2, generation.current(), ran_detection=False,
        ))
        app.processEvents()
        assert window.objects and window.objects[0]["predicted"] is True
        assert window.objects[0]["distance_m"] is not None
        assert window.viewport._timing_hud["detector_fps"] == 0.0
    finally:
        window.shutdown()
        window.close()
        app.processEvents()
