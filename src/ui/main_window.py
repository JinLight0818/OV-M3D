"""OV-M3D-ийн PySide6 desktop цонх."""

from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QScrollArea,
    QWidget,
)

import yaml

from src.app import measure
from src.geometry.spatial_3d import Intrinsics as GeometryIntrinsics, TrackSmoother
from src.media.media_source import (
    CameraIntrinsics,
    CameraSource,
    ImageSource,
    VideoSource,
    resolve_intrinsics,
)
from src.ui.controls import ControlsPanel
from src.ui.viewport import Viewport
from src.ui.worker import (
    CaptureWorker,
    DepthWorker,
    DetectorWorker,
    FrameJob,
    Generation,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default_config.yaml"
DEFAULT_CALIBRATION = ROOT / "config" / "camera_intrinsics.yaml"
DEFAULT_HFOV_DEG = 60.0


def _geometry_intrinsics(intrinsics: CameraIntrinsics) -> GeometryIntrinsics:
    return GeometryIntrinsics(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy)


class MainWindow(QMainWindow):
    def __init__(self, config: dict | None = None, calibration: dict | None = None, *,
                 detector_worker=None, depth_worker=None,
                 generation: Generation | None = None,
                 capture_factory=CaptureWorker):
        super().__init__()
        if config is None:
            config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        if calibration is None and DEFAULT_CALIBRATION.is_file():
            calibration = yaml.safe_load(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
        self.config = config
        self.calibration = calibration
        self.detector_config = dict(config.get("detector", {}))
        self.depth_config = dict(config.get("depth", {}))
        self.depth_scale = float(self.depth_config.get("depth_scale", 1.0))
        self.depth_config["depth_scale"] = 1.0
        self.sampling = dict(config.get("sampling", {"fraction": 0.38, "percentile": 30}))
        self.smoothing_config = dict(config.get("smoothing",
                                               {"method": "ema", "alpha": 0.35}))
        self.threshold = float(config.get("proximity_warning_m", 0.30))
        self.bev_range = float(config.get("bev_range_m", 4.0))
        self.confidence = float(self.detector_config.get("confidence", 0.1))
        self.generation = generation or Generation()
        self.detector = detector_worker or DetectorWorker(self.detector_config,
                                                          self.generation)
        self.depth = depth_worker or DepthWorker(self.depth_config, self.generation)
        self.capture_factory = capture_factory
        self.capture = None
        self.smoother = TrackSmoother(**self.smoothing_config)
        self.last_job = None
        self.current_frame = None
        self.current_frame_index = -1
        self.raw_detections = []
        self.detections = []
        self.detection_frame_index = None
        self.raw_depth = None
        self.depth_frame_index = None
        self.objects = []
        self.pairs = []
        self.intrinsics = None
        self.k = None
        self.intrinsics_locked = False
        self.source_kind = None
        self.undistort_enabled = False
        self.selected_track_id = None
        self.fps = 0.0
        self._last_frame_at = None
        self._detector_ms = 0.0
        self._depth_ms = 0.0
        self._depth_device = str(self.depth_config.get("device", "CPU")).upper()
        self._closed = False

        self._build_ui()
        self._connect_workers()
        self._bind_controls()
        self._initialise_controls()

    # ---- UI -------------------------------------------------------------
    def _build_ui(self):
        self.setWindowTitle("OV-M3D Desktop")
        self.resize(1280, 820)
        self.viewport = Viewport()
        self.controls = ControlsPanel()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.controls)
        scroll.setMinimumWidth(370)
        scroll.setMaximumWidth(470)
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.viewport, 1)
        layout.addWidget(scroll, 0)
        self.setCentralWidget(central)
        self._make_actions()
        self.statusBar().showMessage("Бэлэн")

    def _make_actions(self):
        menu = self.menuBar().addMenu("Файл")
        for label, slot in (("Зураг нээх…", self._choose_image),
                            ("Видео нээх…", self._choose_video),
                            ("Камер нээх", self._open_camera_from_controls)):
            action = QAction(label, self)
            action.triggered.connect(slot)
            menu.addAction(action)
        menu.addSeparator()
        quit_action = QAction("Гарах", self)
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)

    def _connect_workers(self):
        self.detector.result_ready.connect(self._on_detections)
        self.detector.prompts_updated.connect(self._on_prompts_updated)
        self.detector.model_loaded.connect(self._on_model_loaded)
        self.detector.worker_error.connect(self._on_worker_error)
        self.depth.result_ready.connect(self._on_depth)
        self.depth.model_loaded.connect(self._on_model_loaded)
        self.depth.worker_error.connect(self._on_worker_error)

    def _bind_controls(self):
        c = self.controls
        c.open_image_requested.connect(self._choose_image)
        c.open_video_requested.connect(self._choose_video)
        c.open_camera_requested.connect(self._open_camera_from_controls)
        c.undistort_toggled.connect(self._on_undistort)
        c.play_pause_requested.connect(self._on_play_pause)
        c.step_back_requested.connect(lambda: self._on_step(-1))
        c.step_forward_requested.connect(lambda: self._on_step(1))
        c.seek_requested.connect(self._on_seek)
        c.prompts_applied.connect(self._on_prompts)
        c.confidence_changed.connect(self._on_confidence)
        c.detector_model_applied.connect(self._on_detector_model)
        c.depth_device_changed.connect(self._on_depth_device)
        c.depth_model_applied.connect(self._on_depth_model)
        c.depth_scale_changed.connect(self._on_depth_scale)
        c.depth_range_changed.connect(self._on_depth_range)
        c.intrinsics_applied.connect(self._on_intrinsics)
        c.intrinsics_auto_requested.connect(self._on_intrinsics_auto)
        c.intrinsics_lock_changed.connect(self._on_intrinsics_lock)
        c.visual_mode_changed.connect(self.viewport.set_mode)
        c.bev_toggled.connect(self.viewport.set_show_bev)
        c.alpha_changed.connect(self._on_alpha)
        c.measurement_mode_changed.connect(self.viewport.set_measurement_mode)
        c.ruler_undo_requested.connect(self.viewport.undo_ruler)
        c.ruler_clear_requested.connect(self.viewport.clear_ruler)
        c.object_selected.connect(self._on_object_selected)
        self.viewport.object_selected.connect(self._on_object_selected)
        self.viewport.status_message.connect(self._on_status)

    def _initialise_controls(self):
        c = self.controls
        c.set_prompts(tuple(self.detector_config.get("prompts", ("cup", "phone", "laptop"))))
        c.set_confidence(self.confidence)
        c.set_detector_path(self.detector_config.get("ir_path", "models/detector.xml"))
        c.set_depth_device(self._depth_device if self._depth_device in ("CPU", "GPU", "AUTO")
                           else "AUTO")
        c.set_depth_path(self.depth_config.get("ir_path", "models/depth.xml"))
        c.set_depth_scale(self.depth_scale)
        c.set_depth_range(0.3, self.bev_range)
        c.set_visual_mode(self.viewport.mode)
        c.set_measurement_mode("Object")
        c.set_alpha(45)
        c.set_bev(False)
        c.set_undistort(False)
        c.set_intrinsics_lock(False)
        self.viewport.set_alpha(45)
        self.viewport.set_depth_range(0.3, self.bev_range)
        self.viewport.set_show_bev(False)
        c.set_performance(0, 0, 0, self._depth_device, -1, None)

    # ---- source opening -------------------------------------------------
    def _choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Зураг нээх", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if path:
            self.open_image(path)

    def _choose_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Видео нээх", "", "Videos (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.open_video(path)

    def _open_camera_from_controls(self):
        c = self.controls
        width = c.camera_width_spin.value() or None
        height = c.camera_height_spin.value() or None
        self.open_camera(c.camera_index_spin.value(), width, height)

    def open_image(self, path):
        source = ImageSource(path, apply_undistort=False, apply_calibration=False,
                             calibration=self.calibration)
        self._open_source(source, "image")
        self.setWindowTitle(f"OV-M3D — {Path(path).name}")

    def open_video(self, path):
        source = VideoSource(path, apply_undistort=False, apply_calibration=False,
                             calibration=self.calibration)
        self._open_source(source, "video")
        self.setWindowTitle(f"OV-M3D — {Path(path).name}")

    def open_camera(self, index=0, width=None, height=None):
        source = CameraSource(index, width, height, apply_undistort=True,
                              apply_calibration=True, calibration=self.calibration)
        self._open_source(source, "camera")
        self.setWindowTitle(f"OV-M3D — Camera {index}")

    def _open_source(self, source, kind):
        if self.capture is not None:
            self.capture.stop()
            self.capture.deleteLater()
            self.capture = None
        self.generation.next()
        self.undistort_enabled = kind == "camera"
        self.controls.set_undistort(self.undistort_enabled)
        self.controls.set_source(kind, fps=getattr(source, "fps", None),
                                 frame_count=getattr(source, "frame_count", None))
        self.source_kind = kind
        self.last_job = None
        self.current_frame = None
        self.current_frame_index = -1
        self.raw_detections = []
        self.detections = []
        self.detection_frame_index = None
        self.raw_depth = None
        self.depth_frame_index = None
        self.objects = []
        self.pairs = []
        self.selected_track_id = None
        self.smoother.reset()
        self._last_frame_at = None
        self.fps = 0.0
        self.viewport.clear_ruler()
        self.viewport.set_scene(None, None, [], [], -1, self.k)
        self.capture = self.capture_factory(source, self.generation,
                                            apply_undistort=self.undistort_enabled)
        self.capture.frame_ready.connect(self._on_frame)
        self.capture.source_changed.connect(self._on_source_changed)
        self.capture.source_eof.connect(self._on_source_eof)
        self.capture.worker_error.connect(self._on_worker_error)
        self.capture.add_consumer(self.detector.submit)
        self.capture.add_consumer(self.depth.submit)
        if not self.detector.isRunning():
            self.detector.start()
        if not self.depth.isRunning():
            self.depth.start()
        self.capture.start()
        self.controls.set_status(f"Эх сурвалж нээж байна: {kind}")

    # ---- worker callbacks ----------------------------------------------
    def _on_frame(self, job: FrameJob):
        if job.generation != self.generation.current():
            return
        self.last_job = job
        self.current_frame = job.frame.bgr.copy()
        self.current_frame_index = job.frame.index
        self.source_kind = job.source_kind
        now = time.monotonic()
        if self._last_frame_at is not None:
            delta = max(1e-6, now - self._last_frame_at)
            self.fps = 0.9 * self.fps + 0.1 / delta if self.fps else 1.0 / delta
        self._last_frame_at = now
        if job.frame.discontinuity:
            self.smoother.reset()
            if self.detection_frame_index != self.current_frame_index:
                self.raw_detections = []
                self.detections = []
                self.detection_frame_index = None
            if self.depth_frame_index != self.current_frame_index:
                self.raw_depth = None
                self.depth_frame_index = None
            self.objects = []
            self.pairs = []
        if not self.intrinsics_locked:
            self._resolve_for_frame(job.frame.bgr.shape[1], job.frame.bgr.shape[0],
                                    job.source_kind)
        self.controls.set_frame(self.current_frame_index)
        self.controls.set_playback(
            self.capture.paused if self.capture is not None else True,
            self.current_frame_index,
        )
        self._refresh_measurements()
        self._update_scene()

    def _on_depth(self, result):
        if result.generation != self.generation.current():
            return
        self.raw_depth = result.depth
        self.depth_frame_index = result.job.frame.index
        self._depth_ms = result.latency_ms
        self._depth_device = result.device
        self._refresh_measurements()

    def _on_detections(self, result):
        if result.generation != self.generation.current():
            return
        self.raw_detections = list(result.detections)
        self.detection_frame_index = result.job.frame.index
        self._detector_ms = result.latency_ms
        self._apply_confidence()
        self._refresh_measurements()

    def _on_prompts_updated(self, words):
        self.controls.set_status(f"Prompt: {', '.join(words)}")

    def _on_model_loaded(self, info):
        kind = info.get("kind", "model") if isinstance(info, dict) else "model"
        device = info.get("device", "") if isinstance(info, dict) else ""
        self.controls.set_status(f"{kind} ачаалагдлаа · {device}")
        if kind == "depth" and device:
            self._depth_device = str(device)

    def _on_worker_error(self, message):
        self.controls.set_status(f"Алдаа: {message}")
        self.statusBar().showMessage(str(message), 8000)

    def _on_source_changed(self, info):
        kind = info.get("kind", self.source_kind)
        fps = info.get("fps")
        count = info.get("frame_count")
        self.source_kind = kind
        self.controls.set_source(kind, fps=fps, frame_count=count)
        self.controls.set_undistort(self.undistort_enabled)
        self.controls.set_status(f"Эх сурвалж: {kind}")
        if kind == "video":
            self.controls.set_playback(False, 0)
        elif kind == "image":
            self.controls.set_playback(True, 0)

    def _on_source_eof(self):
        self.controls.set_status("Видеоны төгсгөл")
        self.controls.set_playback(True, self.current_frame_index)

    # ---- parameter callbacks -------------------------------------------
    def _resolve_for_frame(self, width, height, kind):
        resolved = resolve_intrinsics(
            self.calibration, width, height,
            apply_calibration=(kind == "camera"),
            hfov_deg=DEFAULT_HFOV_DEG,
        )
        self._set_intrinsics(resolved)

    def _set_intrinsics(self, intrinsics):
        self.intrinsics = intrinsics
        self.k = _geometry_intrinsics(intrinsics)
        self.controls.set_intrinsics(intrinsics)
        self.controls.set_intrinsics_lock(self.intrinsics_locked)

    def _on_intrinsics(self, fx, fy, cx, cy):
        if self.intrinsics is not None:
            width, height = self.intrinsics.width, self.intrinsics.height
            calibrated = self.intrinsics.calibrated
            distortion = self.intrinsics.distortion
        elif self.current_frame is not None:
            height, width = self.current_frame.shape[:2]
            calibrated = False
            distortion = ()
        else:
            width, height, calibrated, distortion = 640, 480, False, ()
        self.intrinsics_locked = True
        self.controls.set_intrinsics_lock(True)
        self._set_intrinsics(CameraIntrinsics(
            float(fx), float(fy), float(cx), float(cy),
            int(width), int(height), calibrated, tuple(distortion), "calibration",
        ))
        self.smoother.reset()
        self._refresh_measurements(reset_smoother=True)

    def _on_intrinsics_auto(self):
        self.intrinsics_locked = False
        self.controls.set_intrinsics_lock(False)
        if self.current_frame is not None:
            h, w = self.current_frame.shape[:2]
            self._resolve_for_frame(w, h, self.source_kind or "image")
            self.smoother.reset()
            self._refresh_measurements(reset_smoother=True)

    def _on_intrinsics_lock(self, locked):
        self.intrinsics_locked = bool(locked)
        if not locked and self.current_frame is not None:
            h, w = self.current_frame.shape[:2]
            self._resolve_for_frame(w, h, self.source_kind or "image")
            self._refresh_measurements()

    def _on_prompts(self, words):
        words = tuple(words)
        self.detector_config["prompts"] = list(words)
        self.smoother.reset()
        self.raw_detections = []
        self.detections = []
        self.detection_frame_index = None
        self.objects = []
        self.pairs = []
        generation = self.detector.set_prompts(words)
        self.controls.set_status(f"Prompt солигдож байна: {', '.join(words)}")
        if self._is_still_or_paused():
            self._resend_detector(generation)
            self._resend_depth(generation)
        self._refresh_measurements()

    def _on_confidence(self, value):
        self.confidence = float(value)
        self.detector_config["confidence"] = self.confidence
        self._apply_confidence()
        self._refresh_measurements()

    def _on_detector_model(self, path):
        if not path:
            self.controls.set_status("Detector model зам хоосон байна.")
            return
        config = dict(self.detector_config)
        config.update({"backend": "openvino", "ir_path": path})
        self.detector_config = config
        self.controls.set_detector_path(path)
        self.smoother.reset()
        self.raw_detections = []
        self.detections = []
        self.detection_frame_index = None
        self.objects = []
        self.pairs = []
        generation = self.detector.set_model(config)
        self.controls.set_status("Detector загвар солигдож байна…")
        if self._is_still_or_paused():
            self._resend_detector(generation)
            self._resend_depth(generation)
        self._refresh_measurements()

    def _on_depth_device(self, device):
        config = dict(self.depth_config)
        config.update({"device": device, "depth_scale": 1.0})
        self.depth_config = config
        self.raw_depth = None
        self.depth_frame_index = None
        self.smoother.reset()
        generation = self.depth.set_model(config)
        if self._is_still_or_paused():
            self._resend_depth(generation)
            self._resend_detector(generation)
        self._refresh_measurements(reset_smoother=True)
        self.controls.set_status(f"Depth төхөөрөмж: {device}")

    def _on_depth_model(self, path):
        if not path:
            self.controls.set_status("Depth model зам хоосон байна.")
            return
        config = dict(self.depth_config)
        config.update({"backend": "openvino", "ir_path": path, "depth_scale": 1.0})
        self.depth_config = config
        self.controls.set_depth_path(path)
        self.raw_depth = None
        self.depth_frame_index = None
        self.smoother.reset()
        generation = self.depth.set_model(config)
        if self._is_still_or_paused():
            self._resend_depth(generation)
            self._resend_detector(generation)
        self._refresh_measurements(reset_smoother=True)
        self.controls.set_status("Depth загвар солигдож байна…")

    def _on_depth_scale(self, value):
        self.depth_scale = float(value)
        self.smoother.reset()
        self._refresh_measurements(reset_smoother=True)

    def _on_depth_range(self, low, high):
        self.viewport.set_depth_range(low, high)

    def _on_alpha(self, value):
        self.viewport.set_alpha(value)

    def _on_visual_mode(self, mode):
        self.viewport.set_mode(mode)

    # ---- measurements ---------------------------------------------------
    def _effective_depth(self):
        if self.raw_depth is None:
            return None
        depth = np.asarray(self.raw_depth, dtype=np.float32) * self.depth_scale
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        return depth

    def _apply_confidence(self):
        self.detections = [d for d in self.raw_detections
                           if float(d.confidence) >= self.confidence]

    def _refresh_measurements(self, reset_smoother=False):
        if reset_smoother:
            self.smoother.reset()
        depth = self._effective_depth()
        if depth is None or self.k is None or not self.detections:
            self.objects, self.pairs = [], []
        else:
            self.objects, self.pairs = measure(
                self.detections, depth, self.k, self.smoother, self.sampling)
        live = {obj["track_id"] for obj in self.objects}
        if self.selected_track_id not in live:
            self.selected_track_id = None
        self._update_scene()
        self.controls.set_objects(self.objects)
        if self.selected_track_id is not None:
            self.controls.select_object(self.selected_track_id)
        self.controls.set_performance(
            self._detector_ms, self._depth_ms, self.fps, self._depth_device,
            self.current_frame_index, self.depth_frame_index,
            getattr(self.detector, "dropped", 0) + getattr(self.depth, "dropped", 0),
        )

    def _update_scene(self):
        depth = self._effective_depth()
        self.viewport.set_scene(
            self.current_frame, depth, self.objects, self.pairs,
            self.current_frame_index, self.k, self.fps, self._depth_device,
            self.threshold,
        )
        if self.selected_track_id is not None:
            self.viewport.set_selected_object(self.selected_track_id)

    def _on_object_selected(self, track_id):
        self.selected_track_id = None if int(track_id) < 0 else int(track_id)
        self.viewport.set_selected_object(self.selected_track_id)
        self.controls.select_object(self.selected_track_id)

    # ---- transport ------------------------------------------------------
    def _on_play_pause(self):
        if self.capture is None:
            return
        self.capture.toggle_pause()
        self.controls.set_playback(self.capture.paused, self.current_frame_index)

    def _on_step(self, delta):
        if self.capture is not None:
            if not self.capture.paused:
                self.capture.pause()
            self.capture.request_step(delta)
            self.controls.set_playback(True, self.current_frame_index + delta)

    def _on_seek(self, index):
        if self.capture is not None:
            self.capture.request_seek(index)
            self.controls.set_playback(self.capture.paused, index)

    def _on_undistort(self, enabled):
        self.undistort_enabled = bool(enabled)
        if self.capture is not None:
            self.capture.set_undistort(self.undistort_enabled)
            if (self.source_kind != "camera" and self.capture.paused
                    and self.current_frame_index >= 0):
                self.capture.request_seek(self.current_frame_index)

    def _on_status(self, text):
        self.controls.set_status(text)
        self.statusBar().showMessage(str(text), 4000)

    def _is_still_or_paused(self):
        return self.source_kind == "image" or (
            self.capture is not None and self.capture.paused)

    def _resend_detector(self, generation):
        if self.last_job is not None:
            self.detector.submit(replace(self.last_job, generation=generation))

    def _resend_depth(self, generation):
        if self.last_job is not None:
            self.depth.submit(replace(self.last_job, generation=generation))

    # ---- lifecycle ------------------------------------------------------
    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        if self.capture is not None:
            self.capture.stop()
        self.detector.stop()
        self.depth.stop()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
