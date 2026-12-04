"""OV-M3D-ийн PySide6 desktop цонх."""

import argparse
from dataclasses import replace
from datetime import datetime
import os
from pathlib import Path
import sys
import time

import numpy as np
from PySide6.QtCore import QSettings, QStandardPaths, QUrl
from PySide6.QtGui import QAction, QDesktopServices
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
from src.media.exporter import (
    VideoExportError,
    VideoRecorder,
    build_snapshot_record,
    save_csv,
    save_json,
    save_snapshot,
)
from src.media.media_source import (
    CameraIntrinsics,
    CameraSource,
    ImageSource,
    MediaError,
    VideoSource,
    resolve_intrinsics,
)
from src.ui.controls import ControlsPanel
from src.ui.mapping import ViewTransform
from src.ui.viewport import Viewport
from src.ui.worker import (
    CaptureWorker,
    DepthWorker,
    DetectorWorker,
    ExportWorker,
    FrameJob,
    Generation,
)

if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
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
                 capture_factory=CaptureWorker, settings=None):
        super().__init__()
        if config is None:
            config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        if calibration is None and DEFAULT_CALIBRATION.is_file():
            calibration = yaml.safe_load(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
        self.config = config
        self.calibration = calibration
        self.detector_config = dict(config.get("detector", {}))
        self.depth_config = dict(config.get("depth", {}))
        for key in ("detector", "depth"):
            section = self.config.get(key, {})
            for path_key in ("ir_path", "onnx_path", "weights"):
                value = section.get(path_key)
                if value:
                    path = Path(value)
                    if not path.is_absolute():
                        section[path_key] = str(ROOT / path)
        self.detector_config = dict(self.config.get("detector", {}))
        self.depth_config = dict(self.config.get("depth", {}))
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
        self.settings = settings or QSettings("OV-M3D", "OV-M3D")
        self.is_stream = False
        self._stream_pending_url = None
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
        app_data = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        self.output_dir = Path(app_data or (Path.home() / ".local" / "share" / "ov-m3d"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.source_ref = ""
        self._source_fps = None
        self.recorder = None
        self._exports = []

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
        c.connect_stream_requested.connect(self._on_stream_connect)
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
        c.snapshot_requested.connect(self._export_snapshot)
        c.export_csv_requested.connect(self._export_csv)
        c.export_json_requested.connect(self._export_json)
        c.record_toggle_requested.connect(self._toggle_recording)
        c.choose_output_dir_requested.connect(self._choose_output_dir)
        c.open_output_dir_requested.connect(self._open_output_dir)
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
        c.set_stream_url(str(self.settings.value("stream/last_url", "") or ""))
        c.set_output_dir(self.output_dir)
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

    def _on_stream_connect(self):
        url = self.controls.stream_url().strip()
        if not url:
            self.controls.set_status("Stream URL хоосон байна.")
            return
        if not url.lower().startswith(("http://", "https://", "rtsp://", "rtsps://")):
            self.controls.set_status("Stream URL http(s) эсвэл rtsp(s) байна.")
            return
        self.open_stream(url)

    def open_stream(self, url):
        url = str(url).strip()
        try:
            source = CameraSource(url, apply_undistort=False,
                                  apply_calibration=False,
                                  calibration=self.calibration)
        except (MediaError, ValueError) as exc:
            self.controls.set_status(f"Stream URL буруу: {exc}")
            return
        self._stream_pending_url = url
        self.controls.set_stream_url(url)
        self._open_source(source, "camera")
        self.setWindowTitle("OV-M3D — IP Camera Stream")

    def _open_source(self, source, kind):
        self._stop_recording()
        if self.capture is not None:
            self.capture.stop()
            self.capture.deleteLater()
            self.capture = None
        self.source_ref = (str(source.index) if kind == "camera"
                           else str(getattr(source, "path", "")))
        self.is_stream = bool(getattr(source, "is_stream", False))
        if not self.is_stream:
            self._stream_pending_url = None
        self._source_fps = None
        self.generation.next()
        self.undistort_enabled = bool(
            getattr(source, "apply_undistort", kind == "camera"))
        self.controls.set_undistort(self.undistort_enabled)
        self.controls.set_source(kind, fps=getattr(source, "fps", None),
                                 frame_count=getattr(source, "frame_count", None),
                                 stream=self.is_stream)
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
        self.is_stream = bool(job.is_stream)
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
                                    job.source_kind, job.is_stream)
        self.controls.set_frame(self.current_frame_index)
        self.controls.set_playback(
            self.capture.paused if self.capture is not None else True,
            self.current_frame_index,
        )
        self._refresh_measurements()
        self._update_scene()
        self._record_canvas()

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
        if self._stream_pending_url is not None:
            self._stream_pending_url = None
            self.is_stream = False
        self.controls.set_status(f"Алдаа: {message}")
        self.statusBar().showMessage(str(message), 8000)

    def _on_source_changed(self, info):
        kind = info.get("kind", self.source_kind)
        fps = info.get("fps")
        count = info.get("frame_count")
        self.source_kind = kind
        self.is_stream = bool(info.get("is_stream", self.is_stream))
        self._source_fps = float(fps) if fps else None
        self.controls.set_source(kind, fps=fps, frame_count=count,
                                 stream=self.is_stream)
        self.controls.set_undistort(self.undistort_enabled)
        if self.is_stream and self._stream_pending_url:
            self.settings.setValue("stream/last_url", self._stream_pending_url)
            self.settings.sync()
            self._stream_pending_url = None
        self.controls.set_status(
            "Сүлжээний камер: амьд" if self.is_stream else f"Эх сурвалж: {kind}")
        if kind == "video":
            self.controls.set_playback(False, 0)
        elif kind == "image":
            self.controls.set_playback(True, 0)

    def _on_source_eof(self):
        self.controls.set_status("Видеоны төгсгөл")
        self.controls.set_playback(True, self.current_frame_index)

    # ---- parameter callbacks -------------------------------------------
    def _resolve_for_frame(self, width, height, kind, is_stream=False):
        resolved = resolve_intrinsics(
            self.calibration, width, height,
            apply_calibration=(kind == "camera" and not is_stream),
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
            self._resolve_for_frame(w, h, self.source_kind or "image", self.is_stream)
            self.smoother.reset()
            self._refresh_measurements(reset_smoother=True)

    def _on_intrinsics_lock(self, locked):
        self.intrinsics_locked = bool(locked)
        if not locked and self.current_frame is not None:
            h, w = self.current_frame.shape[:2]
            self._resolve_for_frame(w, h, self.source_kind or "image", self.is_stream)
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

    # ---- export ---------------------------------------------------------
    def _snapshot_record(self):
        if self.current_frame is not None:
            height, width = self.current_frame.shape[:2]
        elif self.intrinsics is not None:
            width, height = self.intrinsics.width, self.intrinsics.height
        else:
            width, height = 0, 0
        prompts = tuple(self.detector_config.get("prompts", ()))
        return build_snapshot_record(
            source=self.source_ref, mode="mono",
            frame_index=self.current_frame_index,
            objects=self.objects, pairs=self.pairs,
            ruler_measurements=self.viewport.ruler_measurements,
            intrinsics=self.intrinsics, image_size=(width, height),
            prompts=prompts, depth_device=self._depth_device,
            detector_device=getattr(getattr(self.detector, "detector", None),
                                    "device_label", "CPU"),
            depth_frame_index=self.depth_frame_index,
            calibrated=bool(self.intrinsics.calibrated) if self.intrinsics else False,
            depth_every_n_frames=int(self.depth_config.get("depth_every_n_frames", 2)),
            scale=1.0, shift_m=0.0,
        )

    def _export_stem(self, prefix):
        return f"{prefix}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    def _start_export(self, worker, label):
        self._exports.append(worker)
        worker.completed.connect(
            lambda result, w=worker, name=label: self._export_done(w, name, result))
        worker.worker_error.connect(self._on_worker_error)
        worker.finished.connect(lambda w=worker: self._export_finished(w))
        worker.start()
        self.controls.set_status(f"{label} хадгалж байна…")

    def _export_done(self, worker, label, result):
        if isinstance(result, (tuple, list)):
            text = ", ".join(str(value) for value in result)
        else:
            text = str(result)
        self.controls.set_status(f"{label}: {text}")

    def _export_finished(self, worker):
        if worker in self._exports:
            self._exports.remove(worker)

    def _export_snapshot(self):
        canvas = self.viewport.canvas
        if canvas is None:
            self.controls.set_status("Snapshot хийх кадр байхгүй.")
            return
        worker = ExportWorker(save_snapshot, self.output_dir, canvas.copy(),
                              self._snapshot_record())
        self._start_export(worker, "Snapshot")

    def _export_csv(self):
        path = self.output_dir / (self._export_stem("ov-m3d-measurements") + ".csv")
        worker = ExportWorker(save_csv, path, self._snapshot_record())
        self._start_export(worker, "CSV")

    def _export_json(self):
        path = self.output_dir / (self._export_stem("ov-m3d-measurements") + ".json")
        worker = ExportWorker(save_json, path, self._snapshot_record())
        self._start_export(worker, "JSON")

    def _choose_output_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Гаралтын хавтас",
                                                str(self.output_dir))
        if path:
            self.output_dir = Path(path)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.controls.set_output_dir(self.output_dir)
            self.controls.set_status(f"Гаралтын хавтас: {self.output_dir}")

    def _open_output_dir(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_dir)))

    def _toggle_recording(self):
        if self.recorder is not None:
            self._stop_recording()
            return
        canvas = self.viewport.canvas
        if canvas is None:
            self.controls.set_status("Record хийх кадр байхгүй.")
            return
        height, width = canvas.shape[:2]
        fps = self.fps or self._source_fps or 30.0
        path = self.output_dir / (self._export_stem("ov-m3d-video") + ".mp4")
        try:
            recorder = VideoRecorder(path, width, height, fps)
        except (OSError, VideoExportError) as exc:
            self.controls.set_status(f"Record эхлүүлсэнгүй: {exc}")
            return
        recorder.start()
        recorder.submit(canvas)
        self.recorder = recorder
        self.controls.set_recording(True, path)
        self.controls.set_status(f"Record: {path}")

    def _stop_recording(self):
        if self.recorder is None:
            return
        recorder = self.recorder
        ok = recorder.stop()
        if ok:
            self.recorder = None
            self.controls.set_recording(False)
            self.controls.set_status(
                f"Record хадгалагдлаа: {recorder.path} · {recorder.written} кадр · "
                f"drop {recorder.dropped}")
        else:
            self.controls.set_recording(True)
            self.controls.set_status(f"Record зогсоох хугацаа хэтэрлээ: {recorder.path}")

    def _record_canvas(self):
        if self.recorder is None or self.viewport.canvas is None:
            return
        self.recorder.submit(self.viewport.canvas)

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
        self._stop_recording()
        for worker in list(self._exports):
            worker.stop()
        self._exports.clear()
        if self.capture is not None:
            self.capture.stop()
        self.detector.stop()
        self.depth.stop()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


def self_test():
    """Offscreen smoke test; models/camera байхгүй ч exit 0 буцаана."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    try:
        config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        calibration = yaml.safe_load(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"SELF-TEST FAIL: config: {exc}")
        return 2
    print(f"SELF-TEST config: {DEFAULT_CONFIG}")
    print(f"SELF-TEST calibration: {DEFAULT_CALIBRATION}")

    view = ViewTransform(200, 100, 400, 200)
    point = view.image_to_widget(25, 50)
    back = view.widget_to_image(*point)
    if back is None or not np.allclose(back, (25, 50), atol=1e-9):
        print("SELF-TEST FAIL: ViewTransform round-trip")
        return 2
    print("SELF-TEST ViewTransform: OK")

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    try:
        window = MainWindow(config=config, calibration=calibration)
        window.show()
        app.processEvents()
        window.shutdown()
        window.close()
        app.processEvents()
    except Exception as exc:
        print(f"SELF-TEST FAIL: MainWindow: {type(exc).__name__}: {exc}")
        return 2
    print("SELF-TEST MainWindow: OK")

    paths = []
    for key in ("detector", "depth"):
        path = Path(config[key]["ir_path"])
        paths.append(path if path.is_absolute() else ROOT / path)
    existing = [path for path in paths if path.is_file()]
    if not existing:
        print("SELF-TEST Runtime: models/ байхгүй тул dummy inference-ийг алгасав.")
        return 0
    try:
        from src.models.runtime import Runtime

        runtime = Runtime({"backend": "openvino", "device": "CPU",
                           "ir_path": str(existing[0])})
        shape = tuple(1 if dim in (None, -1) else int(dim) for dim in runtime.shape)
        output = runtime(np.zeros(shape, dtype=np.float32))
        print(f"SELF-TEST Runtime: OK {existing[0]} device={runtime.device} "
              f"output={tuple(output.shape)}")
    except Exception as exc:
        print(f"SELF-TEST FAIL: Runtime: {type(exc).__name__}: {exc}")
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="OV-M3D desktop")
    parser.add_argument("--self-test", action="store_true",
                        help="offscreen config/UI/Runtime smoke test")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return self_test()
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
