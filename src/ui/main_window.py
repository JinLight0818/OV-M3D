"""OV-M3D-ийн PySide6 desktop цонх."""

import json
import logging
import os
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
from math import atan, degrees
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import yaml
from PySide6.QtCore import QSettings, QStandardPaths, Qt, QUrl
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.app import measure
from src.calibration.scale_calibration import (
    ScaleProfile,
    profile_compatibility,
    relative_uncertainty,
)
from src.diagnostics.timing import TimingSeries
from src.geometry.spatial_3d import (
    STATUS_ESTIMATED,
    STATUS_INVALID,
    STATUS_STALE,
    STATUS_VALIDATED,
    TrackSmoother,
    measure_object_detailed,
    sample_point_depth,
)
from src.geometry.spatial_3d import (
    Intrinsics as GeometryIntrinsics,
)
from src.media.devices import list_video_devices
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
    IntrinsicsError,
    MediaError,
    VideoSource,
    redact_stream_url,
    resolve_intrinsics,
)
from src.models.depth_estimator import relative_focal_scale
from src.ui.calibration_wizard import CalibrationWizard
from src.ui.controls import ControlsPanel
from src.ui.mapping import ViewTransform
from src.ui.scale_dialog import MultiPointScaleDialog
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
        cache_location = QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
        if cache_location:
            cache_dir = Path(cache_location) / "ov_cache"
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logging.getLogger(__name__).warning("OpenVINO кэш үүссэнгүй: %s", exc)
            else:
                self.detector_config.setdefault("cache_dir", str(cache_dir))
                self.depth_config.setdefault("cache_dir", str(cache_dir))
        self._default_depth_scale = float(self.depth_config.get("depth_scale", 1.0))
        self.depth_scale = self._default_depth_scale
        self._depth_shift = 0.0
        self.scale_profile = None
        self._profile_validated = False
        self._profile_uncertainty = 0.0
        self._profile_model_uncertainty = 0.0
        self._measured_objects = []
        self._measured_pairs = []
        self._detection_cache = OrderedDict()
        self._session_id = uuid4().hex[:12]
        self._calibration_path = DEFAULT_CALIBRATION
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
        self.measurement_enabled = self._setting_bool(
            "performance/measurement_enabled",
            bool(self.config.get("performance", {}).get("measurement_enabled", True)),
        )
        self.depth_interval = max(1, min(10, self._setting_int(
            "performance/depth_interval",
            self.depth_config.get("depth_every_n_frames", 4))))
        self.detector_interval = max(1, min(10, self._setting_int(
            "performance/detector_interval",
            self.detector_config.get("detector_every_n_frames", 1))))
        self.detector_config["detector_every_n_frames"] = self.detector_interval
        self.detector_device = str(
            self.detector_config.get("device", "CPU")
        ).upper()
        if self.detector_device not in ("CPU", "GPU"):
            self.detector_device = "CPU"
        self.detector_downscale = min(1.0, max(0.25, self._setting_float(
            "performance/detector_downscale",
            self.detector_config.get("downscale", 1.0))))
        self.depth_config["depth_every_n_frames"] = self.depth_interval
        self.detector_config["downscale"] = self.detector_downscale
        self.is_stream = False
        self._stream_pending_url = None
        self._stream_status = "холбогдож байна…"
        self.capture = None
        self._retired_captures = set()
        self.smoother = TrackSmoother(**self.smoothing_config)
        self.last_job = None
        self.current_frame = None
        self.current_frame_index = -1
        self._analysis_generation = self.generation.current()
        self._profile_key = None
        self._profile_hfov = None
        self._stream_profile_digest = None
        self._clear_analysis()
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
        self._capture_ms = 0.0
        self._measure_ms = 0.0
        self._render_ms = 0.0
        self._end_to_end_ms = 0.0
        self._frame_age_ms = 0.0
        self._dropped_frames = 0
        self._detector_device = "CPU"
        self._detector_input_size = None
        self._detector_fps = 0.0
        self._detector_inference_at = None
        self._depth_device = str(self.depth_config.get("device", "CPU")).upper()
        self._detector_fallback_reason = ""
        self._depth_fallback_reason = ""
        self._paired_index = None
        self._timing_series = {
            name: TimingSeries(120)
            for name in ("capture", "detector", "depth", "measure", "render", "end_to_end")
        }
        self._timing_log_counter = 0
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
        for worker in (self.detector, self.depth):
            if hasattr(worker, "device_changed"):
                worker.device_changed.connect(self._on_device_changed)
        for worker in (self.detector, self.depth):
            worker.job_finished.connect(self._on_analysis_finished)
            worker.finished.connect(self._on_analysis_worker_finished)

    def _bind_controls(self):
        c = self.controls
        c.open_image_requested.connect(self._choose_image)
        c.open_video_requested.connect(self._choose_video)
        c.open_camera_requested.connect(self._open_camera_from_controls)
        c.camera_refresh_requested.connect(self._refresh_camera_devices)
        c.stream_preset_changed.connect(self._on_stream_preset_changed)
        c.connect_stream_requested.connect(self._on_stream_connect)
        c.undistort_toggled.connect(self._on_undistort)
        c.play_pause_requested.connect(self._on_play_pause)
        c.step_back_requested.connect(lambda: self._on_step(-1))
        c.step_forward_requested.connect(lambda: self._on_step(1))
        c.seek_requested.connect(self._on_seek)
        c.prompts_applied.connect(self._on_prompts)
        c.confidence_changed.connect(self._on_confidence)
        c.detector_interval_changed.connect(self._on_detector_interval)
        c.detector_device_changed.connect(self._on_detector_device)
        c.detector_model_applied.connect(self._on_detector_model)
        c.depth_device_changed.connect(self._on_depth_device)
        c.depth_model_applied.connect(self._on_depth_model)
        c.depth_scale_changed.connect(self._on_depth_scale)
        c.distance_calibration_requested.connect(self._calibrate_known_distance)
        c.multi_point_calibration_requested.connect(self._open_multi_point_calibration)
        c.calibration_wizard_requested.connect(self._open_calibration_wizard)
        c.profile_preset_changed.connect(self._apply_profile_preset)
        c.hfov_applied.connect(self._on_hfov)
        c.depth_range_changed.connect(self._on_depth_range)
        c.intrinsics_applied.connect(self._on_intrinsics)
        c.intrinsics_auto_requested.connect(self._on_intrinsics_auto)
        c.intrinsics_lock_changed.connect(self._on_intrinsics_lock)
        c.visual_mode_changed.connect(self.viewport.set_mode)
        c.bev_toggled.connect(self.viewport.set_show_bev)
        c.alpha_changed.connect(self._on_alpha)
        c.measurement_mode_changed.connect(self.viewport.set_measurement_mode)
        c.detector_downscale_changed.connect(self._on_detector_downscale)
        c.depth_interval_changed.connect(self._on_depth_interval)
        c.measurement_disabled_changed.connect(self._on_measurement_disabled)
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
        c.set_detector_device(self.detector_device)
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
        stored_url = str(self.settings.value("stream/last_url", "") or "")
        safe_url = redact_stream_url(stored_url)
        if safe_url != stored_url:
            self.settings.setValue("stream/last_url", safe_url)
            self.settings.sync()
        preset = str(self.settings.value("stream/preset", "custom") or "custom")
        c.set_stream_preset(preset, fill_url=not bool(safe_url))
        c.set_stream_url(safe_url or c.stream_url())
        c.set_output_dir(self.output_dir)
        c.set_depth_interval(self.depth_interval)
        c.set_detector_interval(self.detector_interval)
        c.set_detector_downscale(self.detector_downscale)
        c.set_measurement_disabled(not self.measurement_enabled)
        self._refresh_camera_devices(announce=False)
        self._apply_worker_settings()
        self.viewport.set_alpha(45)
        self.viewport.set_depth_range(0.3, self.bev_range)
        self.viewport.set_show_bev(False)
        c.set_performance(0, 0, 0, self._depth_device, -1, None,
                          detector_device=self._detector_device,
                          source_fps=0.0, frame_age_ms=0.0,
                          capture_ms=0.0, measure_ms=0.0, render_ms=0.0,
                          end_to_end_ms=0.0)
        self.viewport.set_timing(
            source_fps=0.0, frame_age_ms=0.0, dropped=0,
            capture_ms=0.0, detector_ms=0.0, depth_ms=0.0,
            measure_ms=0.0, render_ms=0.0, end_to_end_ms=0.0,
            detector_device=self._detector_device,
            depth_device=self._depth_device,
        )

    def _setting_bool(self, key, default):
        value = self.settings.value(key, default)
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    def _setting_int(self, key, default):
        try:
            return int(self.settings.value(key, default))
        except (TypeError, ValueError):
            return int(default)

    def _setting_float(self, key, default):
        try:
            return float(self.settings.value(key, default))
        except (TypeError, ValueError):
            return float(default)

    def _apply_worker_settings(self):
        try:
            self.detector.set_downscale(self.detector_downscale)
        except (AttributeError, ValueError):
            pass
        try:
            self.detector.set_interval(self.detector_interval)
        except (AttributeError, ValueError):
            pass
        try:
            self.depth.set_interval(self.depth_interval)
        except (AttributeError, ValueError):
            pass

    def _refresh_camera_devices(self, announce=True):
        devices = list_video_devices()
        selected = self._setting_int("camera/last_index", self.controls.camera_index())
        self.controls.set_camera_devices(devices, selected=selected)
        if announce:
            names = ", ".join(device.label for device in devices[:4])
            suffix = "…" if len(devices) > 4 else ""
            self._on_status(f"Камерын жагсаалт: {names}{suffix}")

    def _on_stream_preset_changed(self, key):
        self.settings.setValue("stream/preset", str(key))
        self.settings.sync()

    def _on_detector_downscale(self, value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        self.detector_downscale = min(1.0, max(0.25, value))
        self.detector_config["downscale"] = self.detector_downscale
        self.settings.setValue("performance/detector_downscale", self.detector_downscale)
        self.settings.sync()
        self.detector.set_downscale(self.detector_downscale)
        self.controls.set_status(
            f"Detector-ийн өмнөх жижигрүүлэлт: {self.detector_downscale:.2f}×"
        )

    def _on_depth_interval(self, value):
        self.depth_interval = max(1, min(10, int(value)))
        self.depth_config["depth_every_n_frames"] = self.depth_interval
        self.settings.setValue("performance/depth_interval", self.depth_interval)
        self.settings.sync()
        self.depth.set_interval(self.depth_interval)
        self.controls.set_status(
            f"Гүн {self.depth_interval} кадр тутамд бодогдоно."
        )

    def _on_detector_interval(self, value):
        self.detector_interval = max(1, min(10, int(value)))
        self.detector_config["detector_every_n_frames"] = self.detector_interval
        self.settings.setValue("performance/detector_interval", self.detector_interval)
        self.settings.sync()
        self.detector.set_interval(self.detector_interval)
        self.controls.set_status(
            f"Detector {self.detector_interval} кадр тутамд бүрэн ажиллана; "
            "хооронд нь track таамаглана."
        )

    def _on_measurement_disabled(self, disabled):
        self.measurement_enabled = not bool(disabled)
        self.settings.setValue("performance/measurement_enabled", self.measurement_enabled)
        self.settings.sync()
        if not self.measurement_enabled:
            self.raw_depth = None
            self._depth_job = None
            self.depth_frame_index = None
            self._pair_result = None
            self.objects = []
            self.pairs = []
            self._on_status("Хэмжилт идэвхгүй: зөвхөн detector ажиллана.")
            self._refresh_measurements(update_scene=True)
        else:
            self.objects = []
            self.pairs = []
            self._pair_result = None
            self._analysis_job = None
            self._on_status("Хэмжилт идэвхжлээ.")
            if self.last_job is not None:
                self._dispatch_analysis(self.last_job)
            self._refresh_measurements(update_scene=True)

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
        index = c.camera_index()
        self.settings.setValue("camera/last_index", index)
        self.settings.sync()
        self.open_camera(index, width, height)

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
        self.settings.setValue("camera/last_index", int(index))
        self.settings.sync()
        label = self.controls.camera_combo.currentText() if (
            self.controls.camera_index() == int(index)
        ) else f"Камер {index}"
        self._open_source(source, "camera")
        self.setWindowTitle(f"OV-M3D — {label}")

    def _on_stream_connect(self):
        url = self.controls.stream_url().strip()
        if not url:
            self.controls.set_status("Сүлжээний камерын URL хоосон байна.")
            return
        self.open_stream(url)

    def open_stream(self, url):
        url = str(url).strip()
        safe_url = redact_stream_url(url)
        if not safe_url:
            self.controls.set_status("Сүлжээний камерын URL нь http(s) эсвэл rtsp(s) хаяг байна.")
            return
        try:
            source = CameraSource(url, apply_undistort=False,
                                  apply_calibration=False,
                                  calibration=self.calibration)
        except (MediaError, ValueError):
            self.controls.set_status("Сүлжээний камерын URL буруу байна.")
            return
        self._stream_pending_url = safe_url
        self.controls.set_stream_url(url)
        self._open_source(source, "camera")
        self.setWindowTitle("OV-M3D — IP Camera Stream")

    def _open_source(self, source, kind):
        if self._closed:
            return
        self._stop_recording()
        self._retire_capture()
        self.source_ref = (str(source.index) if kind == "camera"
                           else str(getattr(source, "path", "")))
        self.is_stream = bool(getattr(source, "is_stream", False))
        self._stream_profile_digest = None
        if self.is_stream:
            url = QUrl(self.source_ref)
            url.setUserInfo("")
            url.setFragment("")
            # URL-ийн query нь камер/горимыг сонгож болно. Тохиргоонд хэш л бичнэ.
            self._stream_profile_digest = sha256(bytes(url.toEncoded())).hexdigest()
            self.source_ref = redact_stream_url(self.source_ref)
            self._stream_status = "холбогдож байна…"
        else:
            self._stream_pending_url = None
        self._source_fps = None
        self.generation.next()
        self.undistort_enabled = bool(
            getattr(source, "apply_undistort", kind == "camera"))
        self.controls.set_undistort(self.undistort_enabled)
        self.controls.set_source(kind, fps=getattr(source, "fps", None),
                                 frame_count=getattr(source, "frame_count", None),
                                 stream=self.is_stream)
        if self.is_stream:
            self.controls.set_stream_status(self._stream_status)
        self.source_kind = kind
        self.last_job = None
        self.current_frame = None
        self.current_frame_index = -1
        self._sync_analysis_generation(self.generation.current())
        self._profile_key = None
        self.intrinsics_locked = False
        self.intrinsics = self.k = None
        self.controls.distance_calibration_button.setEnabled(False)
        self._last_frame_at = None
        self.fps = 0.0
        self._detector_fps = 0.0
        self._detector_inference_at = None
        self.viewport.clear_ruler()
        self.viewport.set_scene(None, None, [], [], -1, self.k)
        self.capture = self.capture_factory(source, self.generation,
                                            apply_undistort=self.undistort_enabled)
        self.capture.frame_ready.connect(self._on_frame)
        self.capture.source_changed.connect(self._on_source_changed)
        self.capture.source_eof.connect(self._on_source_eof)
        self.capture.worker_error.connect(self._on_worker_error)
        self.capture.finished.connect(self._on_capture_finished)
        if isinstance(self.capture, CaptureWorker):
            self.capture.stream_status_changed.connect(self._on_stream_status)
            self.capture.coalesce_stream_frames = True
            self.capture.stream_frame_available.connect(self._on_latest_stream_frame)
        if not self.detector.isRunning():
            self.detector.start()
        if not self.depth.isRunning():
            self.depth.start()
        if not self._retired_captures:
            self.capture.start()
        self.controls.set_status(f"Эх сурвалж нээж байна: {kind}")

    def _retire_capture(self):
        capture, self.capture = self.capture, None
        if capture is None:
            return
        if capture.isRunning():
            self._retired_captures.add(capture)
            capture.request_stop()
        else:
            capture.wait()
            capture.deleteLater()

    def _on_capture_finished(self):
        capture = self.sender()
        if capture not in self._retired_captures:
            return
        self._retired_captures.remove(capture)
        capture.wait()
        capture.deleteLater()
        if not self._closed and self.capture is not None and not self._retired_captures:
            self.capture.start()

    def _on_latest_stream_frame(self):
        capture = self.sender()
        if capture is not None and capture is self.capture and not self._closed:
            job = capture.take_latest_stream_frame()
            if job is not None:
                self._on_frame(job)

    # ---- worker callbacks ----------------------------------------------
    def _clear_analysis(self):
        self.raw_detections = []
        self.detection_frame_index = None
        self.raw_depth = None
        self.depth_frame_index = None
        self._depth_job = None
        self._pair_result = None
        self._analysis_job = None
        self._analysis_pending = set()
        self.objects = []
        self.pairs = []
        self._measured_objects = []
        self._measured_pairs = []
        self._detection_cache.clear()
        self.selected_track_id = None
        self.smoother.reset()

    def _sync_analysis_generation(self, generation):
        if generation != self._analysis_generation:
            self._analysis_generation = generation
            self._clear_analysis()

    def _dispatch_analysis(self, job):
        previous_job = self._analysis_job
        if (self._closed or self._analysis_pending or previous_job is job
                or job.generation != self.generation.current()):
            return
        self._analysis_job = job
        workers = [self.detector]
        if self.measurement_enabled:
            workers.append(self.depth)
        for worker in workers:
            if worker.isRunning() and worker.submit(job):
                self._analysis_pending.add(worker)

    def _on_analysis_finished(self, job):
        if self._analysis_job is job:
            self._on_analysis_worker_finished()

    def _on_analysis_worker_finished(self):
        self._analysis_pending.discard(self.sender())
        if self.last_job is not None:
            self._dispatch_analysis(self.last_job)

    def _on_frame(self, job: FrameJob):
        if job.generation != self.generation.current():
            return
        self._sync_analysis_generation(job.generation)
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
        self._capture_ms = max(0.0, float(job.capture_ms))
        self._source_fps = float(job.source_fps or self.fps or 0.0)
        self._frame_age_ms = max(0.0, (now - float(job.captured_at)) * 1000.0)
        self._timing_series["capture"].add(self._capture_ms)
        height, width = self.current_frame.shape[:2]
        self._load_profile(width, height)
        if job.frame.discontinuity:
            self.smoother.reset()
            self._detection_cache.clear()
            # The detector/depth mailbox holds only the newest frame, so a
            # discontinuity can be overwritten before it is dispatched.
            for worker in (self.detector, self.depth):
                request_reset = getattr(worker, "request_reset", None)
                if request_reset is not None:
                    request_reset()
        if self.intrinsics is None:
            self._resolve_for_frame(width, height, job.source_kind, job.is_stream)
        self._dispatch_analysis(job)
        self.controls.set_frame(self.current_frame_index)
        self.controls.set_playback(
            self.capture.paused if self.capture is not None else True,
            self.current_frame_index,
        )
        self._refresh_measurements(
            update_scene=(self._depth_job is None or not self.measurement_enabled)
        )
        self._record_canvas()

    def _on_depth(self, result):
        if not self.measurement_enabled:
            return
        if (result.generation != self.generation.current()
                or not self._matches_profile(result.job)):
            return
        self._sync_analysis_generation(result.generation)
        self.raw_depth = result.depth
        self._depth_job = result.job
        self.depth_frame_index = result.job.frame.index
        self._depth_ms = result.latency_ms
        self._depth_device = result.device
        self._timing_series["depth"].add(result.latency_ms)
        self._refresh_measurements()
        self._record_end_to_end(result.job)
        self._update_performance_hud()

    def _on_detections(self, result):
        if (result.generation != self.generation.current()
                or not self._matches_profile(result.job)):
            return
        self._sync_analysis_generation(result.generation)
        self.raw_detections = list(result.detections)
        self.detection_frame_index = result.job.frame.index
        # Depth нь detector-оос удаан байж болох тул ижил frame-ийн илрүүлэлтийг
        # хязгаарлагдмал cache-д хадгалж, depth ирэхэд яг тэр кадрын хослолыг олно.
        self._detection_cache[self.detection_frame_index] = tuple(self.raw_detections)
        while len(self._detection_cache) > 32:
            self._detection_cache.popitem(last=False)
        self._detector_ms = result.latency_ms
        self._timing_series["detector"].add(result.latency_ms)
        if getattr(result, "ran_detection", True):
            now = time.monotonic()
            if self._detector_inference_at is not None:
                interval = max(1e-6, now - self._detector_inference_at)
                instantaneous = 1.0 / interval
                self._detector_fps = (
                    instantaneous if not self._detector_fps
                    else self._detector_fps * 0.9 + instantaneous * 0.1
                )
            self._detector_inference_at = now
        if not self.measurement_enabled:
            self.objects = self._detection_objects(
                self.raw_detections, self.confidence
            )
            self.pairs = []
            self.selected_track_id = None
            self.controls.set_objects(self.objects)
            self._update_scene()
            self._record_end_to_end(result.job)
            self._update_performance_hud()
        else:
            self._refresh_measurements()
            self._record_end_to_end(result.job)
            self._update_performance_hud()

    def _on_prompts_updated(self, words):
        self.controls.set_status(f"Prompt: {', '.join(words)}")

    def _on_model_loaded(self, info):
        kind = info.get("kind", "model") if isinstance(info, dict) else "model"
        device = info.get("device", "") if isinstance(info, dict) else ""
        reason = info.get("reason", "") if isinstance(info, dict) else ""
        self.controls.set_status(f"{kind} ачаалагдлаа · {device}")
        if kind == "depth" and device:
            self._depth_device = str(device)
            self.controls.set_active_depth_device(self._depth_device)
        if kind == "detector" and device:
            self._detector_device = str(device)
        if kind == "detector" and info.get("input_size"):
            self._detector_input_size = int(info["input_size"])
        if reason:
            if kind == "depth":
                self._depth_fallback_reason = str(reason)
            elif kind == "detector":
                self._detector_fallback_reason = str(reason)
            self.controls.set_fallback_reason(str(reason))
            self.statusBar().showMessage(f"{device} · GPU→CPU: {reason}", 12000)
        self._update_performance_hud()

    def _on_device_changed(self, info):
        if self._closed or info["generation"] != self.generation.current():
            return
        device = info["device"]
        reason = str(info.get("reason", "") or "")
        if info["kind"] == "depth":
            self._depth_device = str(device)
            self._depth_fallback_reason = reason
            self.controls.set_active_depth_device(self._depth_device)
            self._update_scene()
        elif info["kind"] == "detector":
            self._detector_device = str(device)
            self._detector_fallback_reason = reason
            self._update_performance_hud()
        if reason:
            self.controls.set_fallback_reason(reason)
            self.statusBar().showMessage(f"{info['kind']} · {device} · GPU→CPU: {reason}", 12000)
        self.controls.set_status(f"{info['kind']} · {device}")
        self._update_performance_hud()

    def _on_worker_error(self, message):
        sender = self.sender()
        if isinstance(sender, CaptureWorker) and sender is not self.capture:
            return
        if sender is self.capture and self._stream_pending_url is not None:
            self._stream_pending_url = None
        self.controls.set_status(f"Алдаа: {message}")
        self.statusBar().showMessage(str(message), 8000)

    def _on_source_changed(self, info):
        if self.sender() is not self.capture or self._closed:
            return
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
        if self.is_stream:
            if info.get("stream_state") is None:
                self._stream_status = "амьд"
            self.controls.set_stream_status(self._stream_status)
            self.controls.set_status(f"Сүлжээний камер: {self._stream_status}")
        else:
            self.controls.set_status(f"Эх сурвалж: {kind}")
        if kind == "video":
            self.controls.set_playback(False, 0)
        elif kind == "image":
            self.controls.set_playback(True, 0)

    def _on_stream_status(self, state):
        if self.sender() is not self.capture or self._closed:
            return
        messages = {
            "connecting": "холбогдож байна…",
            "live": "амьд",
            "reconnecting": "дахин холбогдож байна…",
            "frozen": "кадр хөлдлөө. Дахин холбогдож байна…",
        }
        if state in messages:
            self._stream_status = messages[state]
            self.controls.set_stream_status(self._stream_status)
            self.controls.set_status(f"Сүлжээний камер: {self._stream_status}")

    def _on_source_eof(self):
        if self.sender() is not self.capture or self._closed:
            return
        self.controls.set_status("Видеоны төгсгөл")
        self.controls.set_playback(True, self.current_frame_index)

    # ---- parameter callbacks -------------------------------------------
    def _matches_profile(self, job):
        return (self.current_frame is not None
                and self.current_frame.shape[:2] == job.frame.bgr.shape[:2])

    def _load_profile(self, width, height):
        kind = "stream" if self.is_stream else self.source_kind
        digest = self._stream_profile_digest or sha256(self.source_ref.encode("utf-8")).hexdigest()
        key = f"calibration/{kind}/{digest}/{width}x{height}"
        if key == self._profile_key:
            return
        if self._profile_key is not None:
            self._clear_analysis()
            self.viewport.clear_ruler()
        self._profile_key = key
        self.intrinsics_locked = False
        self.intrinsics = self.k = None
        self.depth_scale = self._profile_number("depth_scale", self._default_depth_scale, 0.1, 10.0)
        self._depth_shift = 0.0
        self.scale_profile = None
        self._profile_validated = False
        self._profile_uncertainty = 0.0
        self._profile_model_uncertainty = 0.0
        stored_profile = self.settings.value(f"{self._profile_key}/scale_profile")
        if stored_profile:
            try:
                candidate = ScaleProfile.from_dict(json.loads(str(stored_profile)))
            except (ValueError, TypeError, json.JSONDecodeError):
                candidate = None
            if candidate is not None:
                model_hash = self._depth_model_hash()
                compatible, _reason = profile_compatibility(
                    candidate, source=self.source_ref or None,
                    resolution=f"{width}x{height}", model_hash=model_hash)
                if compatible:
                    self.scale_profile = candidate
                    self.depth_scale = candidate.scale
                    self._depth_shift = candidate.shift_m
                    self._profile_validated = bool(candidate.validated)
                    self._profile_uncertainty = relative_uncertainty(candidate)
                    try:
                        rmse = float(candidate.validation.get("rmse_m", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        rmse = 0.0
                    self._profile_model_uncertainty = rmse if np.isfinite(rmse) and rmse > 0 else 0.0
        self._profile_hfov = self._profile_number("hfov", None, 1.0, 179.0)
        self.controls.set_depth_scale(self.depth_scale)

    def _profile_number(self, field, default, minimum, maximum):
        value = self.settings.value(f"{self._profile_key}/{field}")
        try:
            value = float(value)
        except (TypeError, ValueError):
            return default
        return value if minimum <= value <= maximum else default

    def _save_profile_number(self, field, value):
        if self._profile_key is None:
            return
        self.settings.setValue(f"{self._profile_key}/{field}", value)
        self.settings.sync()

    def _resolve_for_frame(self, width, height, kind, is_stream=False):
        use_calibration = (self._profile_hfov is None and kind == "camera"
                           and not is_stream and self.calibration is not None)
        if use_calibration:
            try:
                resolved = resolve_intrinsics(
                    self.calibration, width, height, allow_fallback=False,
                    source_id=self.source_ref or None)
            except IntrinsicsError as exc:
                self._on_status(f"{exc} 60° харах өнцгөөр тооцлоо.")
            else:
                self._set_intrinsics(resolved)
                return
        resolved = resolve_intrinsics(None, width, height,
                                      hfov_deg=self._profile_hfov or DEFAULT_HFOV_DEG)
        self._set_intrinsics(resolved)

    def _set_intrinsics(self, intrinsics):
        self.intrinsics = intrinsics
        self.k = _geometry_intrinsics(intrinsics)
        self.controls.set_intrinsics(intrinsics)
        hfov = degrees(2 * atan(intrinsics.width / (2 * intrinsics.fx)))
        self.controls.hfov_spin.setValue(hfov)
        self.controls.set_intrinsics_lock(self.intrinsics_locked)

    def _on_hfov(self, value):
        if self._profile_key is None:
            self._on_status("Харах өнцөг тохируулахын тулд эх сурвалж нээнэ үү.")
            return
        self._profile_hfov = float(value)
        self._save_profile_number("hfov", self._profile_hfov)
        self.intrinsics_locked = False
        h, w = self.current_frame.shape[:2]
        self._resolve_for_frame(w, h, self.source_kind, self.is_stream)
        self._refresh_measurements(reset_smoother=True)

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
        self._profile_hfov = None
        if self._profile_key is not None:
            self.settings.remove(f"{self._profile_key}/hfov")
            self.settings.sync()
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
            self._refresh_measurements(reset_smoother=True)

    def _on_prompts(self, words):
        words = tuple(words)
        self.detector_config["prompts"] = list(words)
        generation = self.detector.set_prompts(words)
        self.controls.set_status(f"Prompt солигдож байна: {', '.join(words)}")
        self._detector_fps = 0.0
        self._detector_inference_at = None
        self._restart_analysis(generation)
        self._refresh_measurements()

    def _on_confidence(self, value):
        self.confidence = float(value)
        self.detector_config["confidence"] = self.confidence
        self._refresh_measurements(reset_smoother=True)

    def _on_detector_device(self, device):
        device = str(device).upper()
        if device not in ("CPU", "GPU"):
            return
        config = dict(self.detector_config)
        config.update({"backend": "openvino", "device": device})
        self.detector_config = config
        self.detector_device = device
        generation = self.detector.set_model(config)
        self._restart_analysis(generation)
        self._detector_fps = 0.0
        self._detector_inference_at = None
        self.controls.set_status(f"Detector төхөөрөмж: {device}")

    def _on_detector_model(self, path):
        if not path:
            self.controls.set_status("Detector model зам хоосон байна.")
            return
        config = dict(self.detector_config)
        config.update({"backend": "openvino", "ir_path": path})
        self.detector_config = config
        self.controls.set_detector_path(path)
        generation = self.detector.set_model(config)
        self.controls.set_status("Detector загвар солигдож байна…")
        self._detector_fps = 0.0
        self._detector_inference_at = None
        self._restart_analysis(generation)
        self._refresh_measurements()

    def _on_depth_device(self, device):
        config = dict(self.depth_config)
        config.update({"device": device, "depth_scale": 1.0})
        self.depth_config = config
        generation = self.depth.set_model(config)
        self._restart_analysis(generation)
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
        generation = self.depth.set_model(config)
        self._restart_analysis(generation)
        self._refresh_measurements(reset_smoother=True)
        self.controls.set_status("Depth загвар солигдож байна…")

    def _on_depth_scale(self, value):
        self.depth_scale = float(value)
        self._depth_shift = 0.0
        self.scale_profile = None
        self._profile_validated = False
        self._profile_uncertainty = 0.0
        self._profile_model_uncertainty = 0.0
        self._save_profile_number("depth_scale", self.depth_scale)
        if self._profile_key is not None:
            self.settings.remove(f"{self._profile_key}/scale_profile")
            self.settings.sync()
        self.controls.set_depth_scale(self.depth_scale)
        self.viewport.clear_ruler()
        self._refresh_measurements(reset_smoother=True)

    def _calibrate_known_distance(self):
        if self._depth_job is None or self.k is None:
            return
        key = self._profile_key
        job = self._depth_job
        height, width = self.raw_depth.shape
        unscaled = self._effective_depth(self.raw_depth, scale=1.0)
        predicted = sample_point_depth(unscaled, width // 2, height // 2)
        if predicted is None:
            self._on_status("Кадрын төвд хүчинтэй гүн хүрэлцэхгүй байна.")
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Мэдэгдэж буй зайгаар калибрлах")
        layout = QVBoxLayout(dialog)
        instructions = QLabel(
            "Тэмдгийн ард эгц байрласан хавтгай гадаргуу хүртэлх зайг оруулна уу. "
            "Зайг камерын линзнээс хэмжинэ.")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        frame = job.frame.bgr
        image = QImage(frame.data, width, height, frame.strides[0],
                       QImage.Format.Format_BGR888).copy()
        preview = QPixmap.fromImage(image).scaled(
            480, 300, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        painter = QPainter(preview)
        painter.setPen(QPen(QColor("#ffff00"), 2))
        x, y = preview.width() // 2, preview.height() // 2
        painter.drawLine(x - 10, y, x + 10, y)
        painter.drawLine(x, y - 10, x, y + 10)
        painter.end()
        picture = QLabel()
        picture.setPixmap(preview)
        picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(picture)
        form = QFormLayout()
        distance = QDoubleSpinBox(dialog)
        distance.setRange(0.01, 100.0)
        distance.setDecimals(3)
        distance.setSuffix(" м")
        distance.setValue(predicted * self.depth_scale)
        form.addRow("Хэмжсэн зай", distance)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Хадгалах")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Цуцлах")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if key != self._profile_key or job.generation != self.generation.current():
            self._on_status("Эх сурвалж өөрчлөгдсөн тул калибрлалыг дахин хийнэ үү.")
            return
        scale = distance.value() / predicted
        spin = self.controls.depth_scale_spin
        if not spin.minimum() <= scale <= spin.maximum():
            self._on_status("Тооцоолсон масштаб 0.1–10-ын хязгаараас гарлаа.")
            return
        self._on_depth_scale(scale)
        self._on_status(f"Гүний масштаб хадгалагдлаа ({scale:.4f})")

    def _on_depth_range(self, low, high):
        self.viewport.set_depth_range(low, high)

    def _on_alpha(self, value):
        self.viewport.set_alpha(value)

    def _on_visual_mode(self, mode):
        self.viewport.set_mode(mode)

    # ---- measurements ---------------------------------------------------
    def _effective_depth(self, raw_depth, scale=None, shift=None):
        """raw → focal/model correction → profile (a·z+b) → valid mask дарааллаар."""
        if raw_depth is None or self.k is None:
            return None
        if scale is None:
            scale = self.depth_scale
        if shift is None:
            shift = self._depth_shift
        focal = relative_focal_scale(self.depth_config, self.k.fx, raw_depth.shape[1])
        base = np.asarray(raw_depth, dtype=np.float64) * focal
        depth = base * float(scale) + float(shift)
        depth = depth.astype(np.float32)
        depth[~np.isfinite(depth) | (depth <= 0) | ~np.isfinite(base) | (base <= 0)] = np.nan
        return depth

    def _depth_model_hash(self):
        worker = self.depth
        estimator = getattr(worker, "depth", None)
        metadata = getattr(estimator, "metadata", None)
        if isinstance(metadata, dict):
            return metadata.get("model_hash")
        return None

    def _depth_model_id(self):
        worker = self.depth
        estimator = getattr(worker, "depth", None)
        metadata = getattr(estimator, "metadata", None)
        if isinstance(metadata, dict):
            return metadata.get("model_id", "")
        return str(self.depth_config.get("hf_model") or self.depth_config.get("ir_path", ""))

    @staticmethod
    def _detection_objects(detections, minimum_confidence=0.0):
        return [
            {
                "track_id": int(det.track_id),
                "label": str(det.label),
                "confidence": float(det.confidence),
                "box": tuple(float(value) for value in det.box),
                "xyz_m": None,
                "distance_m": None,
                "width_cm": None,
                "height_cm": None,
                "predicted": bool(getattr(det, "predicted", False)),
            }
            for det in detections
            if float(det.confidence) >= float(minimum_confidence)
        ]

    def _record_end_to_end(self, job):
        if job is None:
            return
        self._end_to_end_ms = max(
            0.0, (time.monotonic() - float(job.frame.captured_at)) * 1000.0
        )
        self._timing_series["end_to_end"].add(self._end_to_end_ms)

    def _refresh_measurements(self, reset_smoother=False, update_scene=True):
        if reset_smoother:
            self.smoother.reset()
        if not self.measurement_enabled:
            self.objects = self._detection_objects(
                self.raw_detections, self.confidence
            )
            self.pairs = []
            self._measured_objects = []
            self._measured_pairs = []
            self._pair_result = None
            self._paired_index = None
            self._measure_ms = 0.0
            live = {obj["track_id"] for obj in self.objects}
            if self.selected_track_id not in live:
                self.selected_track_id = None
            if update_scene:
                self._update_scene()
            self.controls.set_objects(self.objects)
            if self.selected_track_id is not None:
                self.controls.select_object(self.selected_track_id)
            self.controls.set_calibration_available(False)
            self._update_performance_hud()
            return
        paired_index = self._pair_result[0] if self._pair_result is not None else None
        new_pair = False
        if (self.depth_frame_index is not None and self.raw_depth is not None
                and self.depth_frame_index != paired_index):
            cached_detections = self._detection_cache.get(self.depth_frame_index)
            if cached_detections is not None:
                paired_index = self.depth_frame_index
                self._pair_result = (paired_index, self.raw_depth, cached_detections)
                new_pair = True
        self._measure_ms = 0.0
        if self._pair_result is not None and self.k is not None and (new_pair or reset_smoother):
            started = time.perf_counter()
            _, raw_depth, detections = self._pair_result
            depth = self._effective_depth(raw_depth)
            detections = [d for d in detections if float(d.confidence) >= self.confidence]
            age = (max(0, self.current_frame_index - paired_index)
                   if paired_index is not None else None)
            self._measured_objects, self._measured_pairs = measure(
                detections, depth, self.k, self.smoother, self.sampling,
                calibrated=bool(self.intrinsics.calibrated) if self.intrinsics else False,
                profile_validated=self._profile_validated,
                relative_uncertainty=self._profile_uncertainty,
                model_uncertainty_m=self._profile_model_uncertainty,
                usable_range_m=(self.scale_profile.usable_range_m
                                if self.scale_profile is not None
                                and self._profile_validated else None),
                depth_age_frames=age,
                source=self._depth_device or "monocular_depth")
            self._measure_ms = (time.perf_counter() - started) * 1000.0
            self._timing_series["measure"].add(self._measure_ms)
        self._paired_index = paired_index
        age = (max(0, self.current_frame_index - paired_index)
               if paired_index is not None and self.current_frame_index >= 0 else None)
        self.objects = self._with_staleness(self._measured_objects, age)
        self.pairs = [dict(pair) for pair in self._measured_pairs]
        if age is not None and age > 0:
            for pair in self.pairs:
                pair["depth_age_frames"] = age
                if pair.get("status") in (STATUS_VALIDATED, STATUS_ESTIMATED):
                    pair["status"] = STATUS_STALE
        live = {obj["track_id"] for obj in self.objects}
        if self.selected_track_id not in live:
            self.selected_track_id = None
        if update_scene:
            self._update_scene()
        elif self.depth_frame_index is not None:
            self.viewport.set_frame_age(self.current_frame_index - self.depth_frame_index)
        self.controls.set_objects(self.objects)
        if self.selected_track_id is not None:
            self.controls.select_object(self.selected_track_id)
        self.controls.set_calibration_available(self._depth_job is not None)
        self._update_performance_hud()

    @staticmethod
    def _with_staleness(objects, age):
        result = []
        for obj in objects:
            item = dict(obj)
            item["depth_age_frames"] = age
            stale = age is not None and age > 0
            item["stale"] = bool(stale and item.get("valid", False))
            if stale and item.get("status") in (STATUS_VALIDATED, STATUS_ESTIMATED):
                base_reason = str(item.get("reason", "") or "")
                item["status"] = STATUS_STALE
                item["reason"] = (
                    f"Гүн {age} кадрын өмнөх үр дүн" +
                    (f" · {base_reason}" if base_reason else ""))
            result.append(item)
        return result

    def _update_scene(self):
        frame, index, depth = self.current_frame, self.current_frame_index, None
        objects, pairs = [], []
        if self.measurement_enabled:
            if self._depth_job is not None:
                frame, index = self._depth_job.frame.bgr, self.depth_frame_index
                depth = self._effective_depth(self.raw_depth)
                if self._pair_result is not None and self._pair_result[0] == index:
                    objects, pairs = self.objects, self.pairs
        else:
            objects = self.objects
        started = time.perf_counter()
        self.viewport.set_scene(
            frame, depth, objects, pairs, index, self.k,
            self._source_fps or self.fps, self._depth_device,
            self.threshold, frame_age=max(0, self.current_frame_index - index),
        )
        self._render_ms = (time.perf_counter() - started) * 1000.0
        self._timing_series["render"].add(self._render_ms)
        if self.selected_track_id is not None:
            self.viewport.set_selected_object(self.selected_track_id)

    def _update_performance_hud(self):
        dropped = (
            getattr(self.capture, "dropped_frames", 0)
            + getattr(self.detector, "dropped", 0)
            + getattr(self.depth, "dropped", 0)
        )
        self._dropped_frames = int(dropped)
        if self.last_job is not None:
            self._frame_age_ms = max(
                0.0, (time.monotonic() - float(self.last_job.captured_at)) * 1000.0)
        fallback = " | ".join(
            reason for reason in (
                self._detector_fallback_reason, self._depth_fallback_reason
            ) if reason
        )
        paired = self._pair_result[0] if self._pair_result is not None else None
        self.controls.set_performance(
            self._detector_ms,
            0.0 if not self.measurement_enabled else self._depth_ms,
            self._source_fps or self.fps,
            self._depth_device,
            self.current_frame_index,
            self.depth_frame_index,
            dropped,
            measurement_index=paired,
            detector_device=(
                f"{self._detector_device} · {self._detector_input_size}px"
                if self._detector_input_size else self._detector_device
            ),
            source_fps=self._source_fps or self.fps,
            frame_age_ms=self._frame_age_ms,
            capture_ms=self._capture_ms,
            measure_ms=self._measure_ms,
            render_ms=self._render_ms,
            end_to_end_ms=self._end_to_end_ms,
            fallback_reason=fallback,
            detector_fps=self._detector_fps,
            display_fps=self.fps,
        )
        self.viewport.set_timing(
            source_fps=self._source_fps or self.fps,
            frame_age_ms=self._frame_age_ms,
            dropped=dropped,
            capture_ms=self._capture_ms,
            detector_ms=self._detector_ms,
            depth_ms=0.0 if not self.measurement_enabled else self._depth_ms,
            measure_ms=self._measure_ms,
            render_ms=self._render_ms,
            end_to_end_ms=self._end_to_end_ms,
            detector_device=(
                f"{self._detector_device} · {self._detector_input_size}px"
                if self._detector_input_size else self._detector_device
            ),
            depth_device=self._depth_device,
            fallback_reason=fallback,
            detector_fps=self._detector_fps,
            display_fps=self.fps,
        )
        self._timing_log_counter += 1
        if self._timing_log_counter % 30 == 0:
            self._log_timings(fallback)

    def _log_timings(self, fallback_reason=""):
        parts = []
        for name in ("capture", "detector", "depth", "measure", "render", "end_to_end"):
            summary = self._timing_series[name].summary()
            if summary.count:
                parts.append(
                    f"{name} mean={summary.mean_ms:.1f} p95={summary.p95_ms:.1f} ms"
                )
        logging.getLogger(__name__).info(
            "TIMING source=%s age=%.0fms drop=%s %s detector=%s depth=%s fallback=%s",
            self.source_kind or "none", self._frame_age_ms, self._dropped_frames,
            "; ".join(parts), self._detector_device, self._depth_device,
            (fallback_reason or "none"),
        )

    def _on_object_selected(self, track_id):
        self.selected_track_id = None if int(track_id) < 0 else int(track_id)
        self.viewport.set_selected_object(self.selected_track_id)
        self.controls.select_object(self.selected_track_id)

    # ---- calibration & profiles ----------------------------------------
    def _apply_profile_preset(self, key):
        values = self.controls.profile_preset_values(key)
        if values is None:
            return
        detector_interval, depth_interval, downscale = values
        self.controls.set_profile_preset(key)
        self.controls.set_detector_interval(detector_interval)
        self.controls.set_depth_interval(depth_interval)
        self.controls.set_detector_downscale(downscale)
        self._on_detector_interval(detector_interval)
        self._on_depth_interval(depth_interval)
        self._on_detector_downscale(downscale)
        title = self.controls.profile_combo.currentText()
        self._on_status(
            f"Профайл «{title}»: detector {detector_interval}, гүн {depth_interval}, "
            f"жижигрүүлэлт {downscale:.2f}×")

    def _open_calibration_wizard(self):
        default_camera = self.controls.camera_index()
        dialog = CalibrationWizard(
            self, output_path=self._calibration_path,
            default_camera=max(0, int(default_camera)))
        dialog.calibration_saved.connect(self._on_calibration_saved)
        dialog.exec()

    def _on_calibration_saved(self, settings, path):
        if not isinstance(settings, dict):
            return
        self.calibration = settings
        self._calibration_path = Path(path)
        self.intrinsics_locked = False
        if self.capture is not None:
            try:
                self.capture.source.set_calibration(settings)
            except (AttributeError, ValueError):
                pass
        if self.current_frame is not None:
            height, width = self.current_frame.shape[:2]
            self._resolve_for_frame(width, height, self.source_kind or "camera",
                                    self.is_stream)
            self.smoother.reset()
            self._refresh_measurements(reset_smoother=True)
        self._on_status(f"Калибровк хэрэглэгдлээ: {self._calibration_path}")

    def _scale_sample_provider(self):
        if self.raw_depth is None or self.k is None:
            return None
        height, width = self.raw_depth.shape
        focal = relative_focal_scale(self.depth_config, self.k.fx, width)
        base = np.asarray(self.raw_depth, dtype=np.float64) * focal
        box = [width * 0.35, height * 0.35, width * 0.65, height * 0.65]
        detailed = measure_object_detailed(
            base, box, self.k, fraction=1.0, percentile=50,
            min_valid_ratio=0.5)
        if detailed is None:
            return None
        measurement, quality = detailed
        return {
            "raw_m": measurement.z,
            "valid_ratio": quality.valid_ratio,
            "sample_count": quality.sample_count,
            "frame_index": self.depth_frame_index,
        }

    def _open_multi_point_calibration(self):
        if self.raw_depth is None or self.k is None:
            self._on_status("Олон цэгийн калибровк хийхэд гүн бэлэн байх шаардлагатай.")
            return
        height, width = self.raw_depth.shape
        metadata = {
            "source": self.source_ref,
            "resolution": f"{width}x{height}",
            "model_id": self._depth_model_id(),
            "model_hash": self._depth_model_hash() or "",
        }
        dialog = MultiPointScaleDialog(
            self, sample_provider=self._scale_sample_provider, metadata=metadata)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.profile is not None:
            self._apply_scale_profile(dialog.profile)

    def _apply_scale_profile(self, profile: ScaleProfile):
        if self.current_frame is not None:
            height, width = self.current_frame.shape[:2]
            resolution = f"{width}x{height}"
        else:
            resolution = None
        compatible, reason = profile_compatibility(
            profile, source=self.source_ref or None, resolution=resolution,
            model_hash=self._depth_model_hash())
        if not compatible:
            self._on_status(f"Scale профайл тохирохгүй: {reason}")
            return False
        self.scale_profile = profile
        self.depth_scale = float(profile.scale)
        self._depth_shift = float(profile.shift_m)
        self._profile_validated = bool(profile.validated)
        self._profile_uncertainty = relative_uncertainty(profile)
        try:
            rmse = float(profile.validation.get("rmse_m", 0.0) or 0.0)
        except (TypeError, ValueError):
            rmse = 0.0
        self._profile_model_uncertainty = rmse if np.isfinite(rmse) and rmse > 0 else 0.0
        self.controls.set_depth_scale(self.depth_scale)
        if self._profile_key is not None:
            self._save_profile_number("depth_scale", self.depth_scale)
            self.settings.setValue(
                f"{self._profile_key}/scale_profile",
                json.dumps(profile.to_dict(), ensure_ascii=False))
            self.settings.sync()
        self.viewport.clear_ruler()
        self._refresh_measurements(reset_smoother=True)
        self._on_status(
            f"Scale профайл: a={profile.scale:.5f}, b={profile.shift_m * 1000:.2f} мм, "
            f"validation RMSE {float(profile.validation.get('rmse_m', 0)) * 1000:.1f} мм · "
            f"{'VALIDATED' if profile.validated else 'ESTIMATED'}")
        return True

    # ---- export ---------------------------------------------------------
    def _snapshot_record(self):
        if self.current_frame is not None:
            height, width = self.current_frame.shape[:2]
        elif self.intrinsics is not None:
            width, height = self.intrinsics.width, self.intrinsics.height
        else:
            width, height = 0, 0
        prompts = tuple(self.detector_config.get("prompts", ()))
        paired = self._pair_result[0] if self._pair_result is not None else None
        index = paired if paired is not None else self.current_frame_index
        has_pair = paired is not None and (
            self._depth_job is None or paired == self.depth_frame_index)
        age = (max(0, self.current_frame_index - paired)
               if paired is not None and self.current_frame_index >= 0 else None)
        objects = self._with_staleness(self._measured_objects, age) if has_pair else []
        statuses = {str(obj.get("status", "")) for obj in objects}
        if not objects:
            measurement_status = STATUS_INVALID if self.current_frame is not None else ""
        elif STATUS_STALE in statuses:
            measurement_status = STATUS_STALE
        elif STATUS_INVALID in statuses:
            measurement_status = STATUS_INVALID
        elif STATUS_VALIDATED in statuses:
            measurement_status = STATUS_VALIDATED
        else:
            measurement_status = STATUS_ESTIMATED
        detector_estimator = getattr(self.detector, "detector", None)
        detector_metadata = getattr(detector_estimator, "metadata", None)
        model_hashes = {
            "depth": self._depth_model_hash(),
            "detector": (detector_metadata.get("model_hash")
                         if isinstance(detector_metadata, dict) else None),
        }
        calibration_id = ""
        if isinstance(self.calibration, dict):
            calibration_id = str(self.calibration.get("calibration_id", ""))
        return build_snapshot_record(
            source=self.source_ref, mode="mono",
            frame_index=index,
            objects=objects,
            pairs=self.pairs if has_pair else (),
            ruler_measurements=self.viewport.ruler_measurements,
            intrinsics=self.intrinsics, image_size=(width, height),
            prompts=prompts, depth_device=self._depth_device,
            detector_device=getattr(detector_estimator, "device_label", "CPU"),
            depth_frame_index=self.depth_frame_index,
            detector_frame_index=self.detection_frame_index,
            calibrated=bool(self.intrinsics.calibrated) if self.intrinsics else False,
            calibration_id=calibration_id,
            profile_id=(self.scale_profile.calibration_id
                        if self.scale_profile is not None else ""),
            model_hashes=model_hashes,
            depth_age_frames=age,
            measurement_status=measurement_status,
            source_id=self.source_ref,
            session_id=self._session_id,
            depth_every_n_frames=int(self.depth_config.get("depth_every_n_frames", 2)),
            scale=self.depth_scale, shift_m=self._depth_shift,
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

    def _restart_analysis(self, generation):
        self._sync_analysis_generation(generation)
        if self.last_job is not None and self._is_still_or_paused():
            self.last_job = replace(self.last_job, generation=generation)
            self._dispatch_analysis(self.last_job)

    # ---- lifecycle ------------------------------------------------------
    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        workers = [self.detector, self.depth, *self._exports, *self._retired_captures]
        if self.capture is not None:
            workers.append(self.capture)
        for worker in workers:
            worker.request_stop()
        if self.recorder is not None:
            self.recorder.stop(timeout_ms=None)
            self.recorder.worker.wait()
            self.recorder = None
        for worker in workers:
            worker.wait()
        self._exports.clear()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)


def self_test():
    """Qt цонх болон fixed-vocabulary inference-ийг ажиллуулж шалгана."""
    try:
        config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        calibration = yaml.safe_load(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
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
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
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

    try:
        _self_test_models(config)
    except Exception as exc:
        print(f"SELF-TEST FAIL: OpenVINO: {type(exc).__name__}: {exc}")
        return 1
    return 0


def _self_test_models(config):
    import openvino as ov
    from openvino import opset13 as ops

    from src.models.depth_estimator import DepthEstimator
    from src.models.detector import Detector

    detector_path = ROOT / config["detector"]["ir_path"]
    synthetic = not detector_path.is_file()
    # Windows дээр OpenVINO compiled model файлын бариулыг түр зуурын хавтас
    # устгахаас өмнө гаргаж амжихгүй байж болзошгүй тул cleanup алдааг үл хэрэгсэнэ.
    with TemporaryDirectory(prefix="ov-m3d-self-test-", ignore_cleanup_errors=True) as tmp:
        detector_config = {**config["detector"], "backend": "openvino", "device": "CPU",
                           "dynamic_fallback": False}
        if synthetic:
            detector_path = Path(tmp) / "detector.xml"
            image = ops.parameter([1, 3, 32, 32], np.float32)
            prediction = ops.constant(np.array([[[16.], [16.], [12.], [12.], [.9]]], np.float32))
            ov.save_model(ov.Model([prediction], [image]), detector_path)
            detector_path.with_suffix(".labels.json").write_text(json.dumps(["cup"]), encoding="utf-8")
            detector_config.update(prompts=["cup"], image_size=32)
        detector_config["ir_path"] = str(detector_path)
        model = Detector(detector_config)
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        if not model.detect(frame, track=True) and synthetic:
            raise ValueError("Синтетик илрүүлэлтийн үр дүн хоосон.")
        print(f"SELF-TEST Detector: OK {model.device_label}")
    depth_path = ROOT / config["depth"]["ir_path"]
    if depth_path.is_file():
        depth = DepthEstimator({**config["depth"], "backend": "openvino", "device": "CPU",
                                "ir_path": str(depth_path)})
        output = depth.estimate(frame, 0, fx=None)
        print(f"SELF-TEST Depth: OK {tuple(output.shape)}")


def main(argv=None):
    from src.ui.desktop import main as desktop_main

    return desktop_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
