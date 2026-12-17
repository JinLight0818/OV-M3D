"""Баруун талын удирдлагын самбар: эх сурвалж, inference, калибровк, хэмжилт."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

VISUAL_MODES = ("RGB + Overlay", "Depth Colormap", "Side-by-Side", "Alpha Blend")
MEASUREMENT_MODES = ("Object", "Ruler", "Both")
STREAM_PRESETS = (
    ("wifi", "Wi-Fi (DroidCam)", "http://192.168.0.224:4747/video"),
    ("usb", "iPhone USB (127.0.0.1:4747)", "http://127.0.0.1:4747/video"),
    ("custom", "Custom", ""),
)
DETECTOR_DOWNSCALES = (("1.0×", 1.0), ("0.75×", 0.75), ("0.5×", 0.5))
PROFILE_PRESETS = (
    ("balanced", "Тэнцвэртэй", 1, 4, 1.0),
    ("fast", "Хурдан таних", 2, 6, 0.75),
    ("accurate", "Нарийвчлалтай хэмжих", 1, 1, 1.0),
)


def _spin(minimum, maximum, value, step=0.1, decimals=2, suffix=""):
    widget = QDoubleSpinBox()
    widget.setRange(minimum, maximum)
    widget.setDecimals(decimals)
    widget.setSingleStep(step)
    widget.setValue(value)
    if suffix:
        widget.setSuffix(suffix)
    return widget


class ControlsPanel(QWidget):
    open_image_requested = Signal()
    open_video_requested = Signal()
    open_camera_requested = Signal()
    camera_refresh_requested = Signal()
    connect_stream_requested = Signal()
    stream_preset_changed = Signal(str)
    undistort_toggled = Signal(bool)
    play_pause_requested = Signal()
    step_back_requested = Signal()
    step_forward_requested = Signal()
    seek_requested = Signal(int)
    prompts_applied = Signal(object)
    confidence_changed = Signal(float)
    detector_interval_changed = Signal(int)
    detector_device_changed = Signal(str)
    detector_model_applied = Signal(str)
    depth_device_changed = Signal(str)
    depth_model_applied = Signal(str)
    depth_scale_changed = Signal(float)
    distance_calibration_requested = Signal()
    multi_point_calibration_requested = Signal()
    calibration_wizard_requested = Signal()
    profile_preset_changed = Signal(str)
    hfov_applied = Signal(float)
    depth_range_changed = Signal(float, float)
    intrinsics_applied = Signal(float, float, float, float)
    intrinsics_auto_requested = Signal()
    intrinsics_lock_changed = Signal(bool)
    visual_mode_changed = Signal(str)
    bev_toggled = Signal(bool)
    alpha_changed = Signal(int)
    measurement_mode_changed = Signal(str)
    ruler_undo_requested = Signal()
    ruler_clear_requested = Signal()
    detector_downscale_changed = Signal(float)
    depth_interval_changed = Signal(int)
    measurement_disabled_changed = Signal(bool)
    object_selected = Signal(int)
    snapshot_requested = Signal()
    export_csv_requested = Signal()
    export_json_requested = Signal()
    record_toggle_requested = Signal()
    choose_output_dir_requested = Signal()
    open_output_dir_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._selected_track_id = None
        self._intrinsics_width = 0
        self._intrinsics_height = 0
        self._source_kind = "image"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self._source_group())
        layout.addWidget(self._playback_group())
        layout.addWidget(self._detection_group())
        layout.addWidget(self._depth_group())
        layout.addWidget(self._intrinsics_group())
        layout.addWidget(self._visual_group())
        layout.addWidget(self._measurement_group())
        layout.addWidget(self._export_group())
        layout.addWidget(self._performance_group())
        layout.addStretch(1)

    # ---- groups ---------------------------------------------------------
    def _source_group(self):
        group = QGroupBox("Эх сурвалж")
        layout = QVBoxLayout(group)
        row = QHBoxLayout()
        self.open_image_button = QPushButton("Зураг")
        self.open_video_button = QPushButton("Видео")
        self.open_camera_button = QPushButton("Камер")
        row.addWidget(self.open_image_button)
        row.addWidget(self.open_video_button)
        row.addWidget(self.open_camera_button)
        layout.addLayout(row)
        self.open_image_button.clicked.connect(self.open_image_requested.emit)
        self.open_video_button.clicked.connect(self.open_video_requested.emit)
        self.open_camera_button.clicked.connect(self.open_camera_requested.emit)

        form = QFormLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.setObjectName("cameraDeviceCombo")
        self.camera_refresh_button = QPushButton("↻")
        self.camera_refresh_button.setToolTip("Камерын жагсаалтыг дахин унших")
        camera_row = QHBoxLayout()
        camera_row.addWidget(self.camera_combo, 1)
        camera_row.addWidget(self.camera_refresh_button)
        form.addRow("Камер", camera_row)
        self.camera_width_spin = QSpinBox()
        self.camera_width_spin.setRange(0, 7680)
        self.camera_width_spin.setSpecialValueText("native")
        self.camera_width_spin.setValue(0)
        self.camera_height_spin = QSpinBox()
        self.camera_height_spin.setRange(0, 4320)
        self.camera_height_spin.setSpecialValueText("native")
        self.camera_height_spin.setValue(0)
        res = QHBoxLayout()
        res.addWidget(self.camera_width_spin)
        res.addWidget(QLabel("×"))
        res.addWidget(self.camera_height_spin)
        form.addRow("Нягтрал", res)
        self.stream_preset_combo = QComboBox()
        self.stream_preset_combo.setObjectName("streamPresetCombo")
        for key, title, _url in STREAM_PRESETS:
            self.stream_preset_combo.addItem(title, key)
        form.addRow("Stream preset", self.stream_preset_combo)
        self.stream_url_edit = QLineEdit()
        self.stream_url_edit.setPlaceholderText("http://192.168.1.x:8080/video эсвэл rtsp://…")
        form.addRow("Stream URL", self.stream_url_edit)
        self.camera_refresh_button.clicked.connect(self.camera_refresh_requested.emit)
        self.stream_preset_combo.currentIndexChanged.connect(self._on_stream_preset)
        self.stream_url_edit.textEdited.connect(self._on_stream_url_edited)
        self.connect_stream_button = QPushButton("Connect Stream")
        form.addRow("", self.connect_stream_button)
        self.connect_stream_button.clicked.connect(self.connect_stream_requested.emit)
        self.undistort_checkbox = QCheckBox("Undistort")
        self.undistort_checkbox.toggled.connect(self.undistort_toggled.emit)
        form.addRow(self.undistort_checkbox)
        layout.addLayout(form)
        self.source_label = QLabel("Эх сурвалж нээгдээгүй")
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        return group

    def _playback_group(self):
        group = QGroupBox("Тоглуулалт")
        layout = QVBoxLayout(group)
        row = QHBoxLayout()
        self.step_back_button = QPushButton("‹")
        self.play_button = QPushButton("Тоглуулах")
        self.step_forward_button = QPushButton("›")
        row.addWidget(self.step_back_button)
        row.addWidget(self.play_button)
        row.addWidget(self.step_forward_button)
        layout.addLayout(row)
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setRange(0, 0)
        layout.addWidget(self.timeline)
        self.time_label = QLabel("0 / 0")
        layout.addWidget(self.time_label)
        self.play_button.clicked.connect(self.play_pause_requested.emit)
        self.step_back_button.clicked.connect(self.step_back_requested.emit)
        self.step_forward_button.clicked.connect(self.step_forward_requested.emit)
        self.timeline.sliderReleased.connect(
            lambda: self.seek_requested.emit(self.timeline.value()))
        return group

    def _detection_group(self):
        group = QGroupBox("Илрүүлэлт")
        form = QFormLayout(group)
        self.prompts_edit = QLineEdit("cup, phone, laptop")
        form.addRow("Prompt", self.prompts_edit)
        self.prompt_apply_button = QPushButton("Prompt хэрэглэх")
        form.addRow("", self.prompt_apply_button)
        self.confidence_spin = _spin(0.01, 1.0, 0.1, 0.01)
        form.addRow("Confidence", self.confidence_spin)
        self.detector_interval_spin = QSpinBox()
        self.detector_interval_spin.setRange(1, 10)
        self.detector_interval_spin.setValue(1)
        self.detector_interval_spin.setToolTip(
            "Detector-ийг хэдэн кадр тутамд бүрэн ажиллуулах вэ; хооронд нь track таамаглана.")
        form.addRow("Detector алхам", self.detector_interval_spin)
        self.detector_interval_spin.valueChanged.connect(
            self.detector_interval_changed.emit)
        self.detector_device_combo = QComboBox()
        self.detector_device_combo.addItems(("CPU", "GPU"))
        form.addRow("Detector төхөөрөмж", self.detector_device_combo)
        self.detector_device_combo.currentTextChanged.connect(
            self.detector_device_changed.emit)
        path_row = QHBoxLayout()
        self.detector_path_edit = QLineEdit()
        self.detector_path_edit.setPlaceholderText("models/detector.xml")
        self.detector_browse_button = QPushButton("…")
        path_row.addWidget(self.detector_path_edit)
        path_row.addWidget(self.detector_browse_button)
        form.addRow("Detector model", path_row)
        self.detector_apply_button = QPushButton("Загвар солих")
        form.addRow("", self.detector_apply_button)
        self.prompt_apply_button.clicked.connect(self._emit_prompts)
        self.confidence_spin.valueChanged.connect(self.confidence_changed.emit)
        self.detector_browse_button.clicked.connect(self._browse_detector)
        self.detector_apply_button.clicked.connect(
            lambda: self.detector_model_applied.emit(self.detector_path_edit.text().strip()))
        return group

    def _depth_group(self):
        group = QGroupBox("Гүн")
        form = QFormLayout(group)
        self.depth_device_combo = QComboBox()
        self.depth_device_combo.addItems(("AUTO", "CPU", "GPU"))
        form.addRow("Төхөөрөмж", self.depth_device_combo)
        path_row = QHBoxLayout()
        self.depth_path_edit = QLineEdit()
        self.depth_path_edit.setPlaceholderText("models/depth.xml")
        self.depth_browse_button = QPushButton("…")
        path_row.addWidget(self.depth_path_edit)
        path_row.addWidget(self.depth_browse_button)
        form.addRow("Depth model", path_row)
        self.depth_apply_button = QPushButton("Загвар солих")
        form.addRow("", self.depth_apply_button)
        self.depth_scale_spin = _spin(0.1, 10.0, 1.0, 0.05, decimals=4)
        form.addRow("Гүний масштаб", self.depth_scale_spin)
        self.distance_calibration_button = QPushButton("Мэдэгдэж буй зайгаар калибрлах…")
        self.distance_calibration_button.setEnabled(False)
        form.addRow(self.distance_calibration_button)
        self.multi_point_calibration_button = QPushButton("Олон цэгийн scale калибровк…")
        self.multi_point_calibration_button.setEnabled(False)
        form.addRow(self.multi_point_calibration_button)
        self.depth_min_spin = _spin(0.05, 20.0, 0.3, 0.1, suffix=" м")
        self.depth_max_spin = _spin(0.1, 20.0, 4.0, 0.1, suffix=" м")
        range_row = QHBoxLayout()
        range_row.addWidget(self.depth_min_spin)
        range_row.addWidget(QLabel("–"))
        range_row.addWidget(self.depth_max_spin)
        form.addRow("Colormap", range_row)
        self.depth_device_combo.currentTextChanged.connect(self.depth_device_changed.emit)
        self.depth_browse_button.clicked.connect(self._browse_depth)
        self.depth_apply_button.clicked.connect(
            lambda: self.depth_model_applied.emit(self.depth_path_edit.text().strip()))
        self.depth_scale_spin.valueChanged.connect(self.depth_scale_changed.emit)
        self.distance_calibration_button.clicked.connect(self.distance_calibration_requested.emit)
        self.multi_point_calibration_button.clicked.connect(
            self.multi_point_calibration_requested.emit)
        self.depth_min_spin.valueChanged.connect(self._emit_depth_range)
        self.depth_max_spin.valueChanged.connect(self._emit_depth_range)
        return group

    def _intrinsics_group(self):
        group = QGroupBox("Камерын дотоод үзүүлэлт")
        form = QFormLayout(group)
        self.fx_spin = _spin(0.1, 100000.0, 600.0, 1.0)
        self.fy_spin = _spin(0.1, 100000.0, 600.0, 1.0)
        self.cx_spin = _spin(-100000.0, 100000.0, 320.0, 1.0)
        self.cy_spin = _spin(-100000.0, 100000.0, 240.0, 1.0)
        form.addRow("fx", self.fx_spin)
        form.addRow("fy", self.fy_spin)
        form.addRow("cx", self.cx_spin)
        form.addRow("cy", self.cy_spin)
        self.intrinsics_size_label = QLabel("—")
        form.addRow("Хэмжээ", self.intrinsics_size_label)
        hfov_row = QHBoxLayout()
        self.hfov_spin = _spin(1.0, 179.0, 60.0, 1.0, suffix="°")
        self.hfov_apply_button = QPushButton("Тохируулах")
        hfov_row.addWidget(self.hfov_spin)
        hfov_row.addWidget(self.hfov_apply_button)
        form.addRow("Хэвтээ харах өнцөг", hfov_row)
        self.hfov_apply_button.clicked.connect(
            lambda: self.hfov_applied.emit(self.hfov_spin.value()))
        row = QHBoxLayout()
        self.intrinsics_apply_button = QPushButton("Хэрэглэх")
        self.intrinsics_auto_button = QPushButton("Auto")
        row.addWidget(self.intrinsics_apply_button)
        row.addWidget(self.intrinsics_auto_button)
        form.addRow(row)
        self.intrinsics_lock_checkbox = QCheckBox("Гараар түгжих")
        form.addRow(self.intrinsics_lock_checkbox)
        self.calibration_wizard_button = QPushButton("Калибровк wizard…")
        form.addRow(self.calibration_wizard_button)
        self.calibration_wizard_button.clicked.connect(
            self.calibration_wizard_requested.emit)
        self.intrinsics_apply_button.clicked.connect(
            lambda: self.intrinsics_applied.emit(
                self.fx_spin.value(), self.fy_spin.value(),
                self.cx_spin.value(), self.cy_spin.value()))
        self.intrinsics_auto_button.clicked.connect(self.intrinsics_auto_requested.emit)
        self.intrinsics_lock_checkbox.toggled.connect(self.intrinsics_lock_changed.emit)
        return group

    def _visual_group(self):
        group = QGroupBox("Дүрслэл")
        form = QFormLayout(group)
        self.visual_mode_combo = QComboBox()
        self.visual_mode_combo.addItems(VISUAL_MODES)
        form.addRow("Горим", self.visual_mode_combo)
        self.bev_checkbox = QCheckBox("Show BEV")
        form.addRow(self.bev_checkbox)
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(45)
        self.alpha_label = QLabel("45%")
        alpha_row = QHBoxLayout()
        alpha_row.addWidget(self.alpha_slider)
        alpha_row.addWidget(self.alpha_label)
        form.addRow("Alpha blend", alpha_row)
        self.visual_mode_combo.currentTextChanged.connect(self.visual_mode_changed.emit)
        self.bev_checkbox.toggled.connect(self.bev_toggled.emit)
        self.alpha_slider.valueChanged.connect(self._alpha_changed)
        return group

    def _measurement_group(self):
        group = QGroupBox("Хэмжилт")
        layout = QVBoxLayout(group)
        self.measurement_mode_combo = QComboBox()
        self.measurement_mode_combo.addItems(MEASUREMENT_MODES)
        layout.addWidget(self.measurement_mode_combo)
        row = QHBoxLayout()
        self.ruler_undo_button = QPushButton("Undo")
        self.ruler_clear_button = QPushButton("Clear")
        row.addWidget(self.ruler_undo_button)
        row.addWidget(self.ruler_clear_button)
        layout.addLayout(row)
        self.objects_table = QTableWidget(0, 6)
        self.objects_table.setHorizontalHeaderLabels(
            ("#", "Объект", "Зай (м)", "Өргөн", "Өндөр", "Төлөв"))
        self.objects_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.objects_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.objects_table.setMaximumHeight(150)
        self.objects_table.cellClicked.connect(self._object_cell_clicked)
        layout.addWidget(self.objects_table)
        self.measurement_mode_combo.currentTextChanged.connect(
            self.measurement_mode_changed.emit)
        self.ruler_undo_button.clicked.connect(self.ruler_undo_requested.emit)
        self.ruler_clear_button.clicked.connect(self.ruler_clear_requested.emit)
        return group

    def _export_group(self):
        group = QGroupBox("Экспорт")
        layout = QVBoxLayout(group)
        row = QHBoxLayout()
        self.snapshot_button = QPushButton("Snapshot")
        self.csv_button = QPushButton("CSV")
        self.json_button = QPushButton("JSON")
        row.addWidget(self.snapshot_button)
        row.addWidget(self.csv_button)
        row.addWidget(self.json_button)
        layout.addLayout(row)
        self.record_button = QPushButton("Record эхлүүлэх")
        layout.addWidget(self.record_button)
        self.output_dir_label = QLabel("—")
        self.output_dir_label.setWordWrap(True)
        layout.addWidget(self.output_dir_label)
        path_row = QHBoxLayout()
        self.choose_output_button = QPushButton("Хавтас сонгох")
        self.open_output_button = QPushButton("Нээх")
        path_row.addWidget(self.choose_output_button)
        path_row.addWidget(self.open_output_button)
        layout.addLayout(path_row)
        self.snapshot_button.clicked.connect(self.snapshot_requested.emit)
        self.csv_button.clicked.connect(self.export_csv_requested.emit)
        self.json_button.clicked.connect(self.export_json_requested.emit)
        self.record_button.clicked.connect(self.record_toggle_requested.emit)
        self.choose_output_button.clicked.connect(self.choose_output_dir_requested.emit)
        self.open_output_button.clicked.connect(self.open_output_dir_requested.emit)
        return group

    def _performance_group(self):
        group = QGroupBox("Гүйцэтгэл")
        layout = QVBoxLayout(group)
        form = QFormLayout()
        self.profile_combo = QComboBox()
        for key, title, _detector, _depth, _scale in PROFILE_PRESETS:
            self.profile_combo.addItem(title, key)
        self.profile_combo.setToolTip(
            "Detector/depth алхам ба нарийвчлалын тэнцвэр. Accurate нь кадр бүрт "
            "detector ба depth ажиллуулна.")
        form.addRow("Профайл", self.profile_combo)
        self.profile_combo.currentIndexChanged.connect(
            lambda _index: self.profile_preset_changed.emit(
                str(self.profile_combo.currentData())))
        self.depth_interval_spin = QSpinBox()
        self.depth_interval_spin.setRange(1, 10)
        self.depth_interval_spin.setValue(4)
        self.depth_interval_spin.setToolTip(
            "Хэдэн кадр тутамд гүн бодох вэ. CPU дээр 4–6 хурдан.")
        form.addRow("Гүн алхам", self.depth_interval_spin)
        self.detector_downscale_combo = QComboBox()
        for title, value in DETECTOR_DOWNSCALES:
            self.detector_downscale_combo.addItem(title, value)
        self.detector_downscale_combo.setToolTip(
            "Detector руу өгөхөөс өмнө кадрыг жижигрүүлэх. Моделийн оролт 640 хэвээр.")
        form.addRow("Detector жижигрүүлэх", self.detector_downscale_combo)
        self.measurement_disabled_checkbox = QCheckBox("Идэвхгүй хэмжилт")
        self.measurement_disabled_checkbox.setToolTip(
            "Зөвхөн detector ажиллуулж, гүн/хэмжилтийг зогсооно.")
        form.addRow(self.measurement_disabled_checkbox)
        layout.addLayout(form)
        self.device_label = QLabel("—")
        self.metric_label = QLabel("—")
        self.timing_label = QLabel("Timing: capture — · detector — · depth — · measure — · render — · E2E —")
        self.fallback_label = QLabel("")
        self.status_label = QLabel("Бэлэн")
        for label in (self.device_label, self.metric_label, self.timing_label,
                      self.fallback_label, self.status_label):
            label.setWordWrap(True)
            layout.addWidget(label)
        self.fallback_label.setStyleSheet("color: #c97932;")
        self.depth_interval_spin.valueChanged.connect(self.depth_interval_changed.emit)
        self.detector_downscale_combo.currentIndexChanged.connect(
            lambda _index: self.detector_downscale_changed.emit(
                float(self.detector_downscale_combo.currentData())))
        self.measurement_disabled_checkbox.toggled.connect(
            self.measurement_disabled_changed.emit)
        return group

    # ---- helpers --------------------------------------------------------
    def _emit_prompts(self):
        words = tuple(part.strip() for part in self.prompts_edit.text().split(",")
                      if part.strip())
        if words:
            self.prompts_applied.emit(words)

    def _browse_detector(self):
        path, _ = QFileDialog.getOpenFileName(self, "Detector model", "", "OpenVINO (*.xml)")
        if path:
            self.detector_path_edit.setText(path)

    def _browse_depth(self):
        path, _ = QFileDialog.getOpenFileName(self, "Depth model", "", "OpenVINO (*.xml)")
        if path:
            self.depth_path_edit.setText(path)

    def _emit_depth_range(self):
        low, high = self.depth_min_spin.value(), self.depth_max_spin.value()
        if low < high:
            self.depth_range_changed.emit(low, high)

    def _alpha_changed(self, value):
        self.alpha_label.setText(f"{value}%")
        self.alpha_changed.emit(value)

    def _object_cell_clicked(self, row, _column):
        item = self.objects_table.item(row, 0)
        if item is not None:
            self.object_selected.emit(int(item.data(Qt.UserRole)))

    # ---- presets and devices -------------------------------------------
    def _preset_url(self, key):
        for preset_key, _title, url in STREAM_PRESETS:
            if preset_key == key:
                return url
        return ""

    def _on_stream_preset(self, _index):
        key = str(self.stream_preset_combo.currentData() or "custom")
        if key != "custom":
            self.stream_url_edit.setText(self._preset_url(key))
        self.stream_preset_changed.emit(key)

    def _on_stream_url_edited(self, _text):
        index = self.stream_preset_combo.findData("custom")
        if index >= 0 and self.stream_preset_combo.currentIndex() != index:
            self.stream_preset_combo.blockSignals(True)
            self.stream_preset_combo.setCurrentIndex(index)
            self.stream_preset_combo.blockSignals(False)
            self.stream_preset_changed.emit("custom")

    def stream_preset(self):
        return str(self.stream_preset_combo.currentData() or "custom")

    def set_stream_preset(self, key, *, fill_url=False):
        index = self.stream_preset_combo.findData(str(key))
        if index < 0:
            index = self.stream_preset_combo.findData("custom")
        self.stream_preset_combo.blockSignals(True)
        self.stream_preset_combo.setCurrentIndex(index)
        self.stream_preset_combo.blockSignals(False)
        if fill_url and self.stream_preset_combo.currentData() != "custom":
            self.stream_url_edit.setText(self._preset_url(self.stream_preset_combo.currentData()))

    def set_camera_devices(self, devices, selected=None):
        current = self.camera_index()
        wanted = selected if selected is not None else current
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for device in devices:
            self.camera_combo.addItem(device.label, int(device.index))
        if self.camera_combo.count() == 0:
            self.camera_combo.addItem("0: Камер 0", 0)
        index = self.camera_combo.findData(int(wanted))
        self.camera_combo.setCurrentIndex(max(index, 0))
        self.camera_combo.blockSignals(False)

    def camera_index(self):
        data = self.camera_combo.currentData()
        try:
            return int(data)
        except (TypeError, ValueError):
            return 0

    def set_depth_interval(self, value):
        self.depth_interval_spin.blockSignals(True)
        self.depth_interval_spin.setValue(int(value))
        self.depth_interval_spin.blockSignals(False)

    def set_detector_interval(self, value):
        self.detector_interval_spin.blockSignals(True)
        self.detector_interval_spin.setValue(int(value))
        self.detector_interval_spin.blockSignals(False)

    def set_detector_downscale(self, value):
        index = self.detector_downscale_combo.findData(float(value))
        index = max(index, 0)
        self.detector_downscale_combo.blockSignals(True)
        self.detector_downscale_combo.setCurrentIndex(index)
        self.detector_downscale_combo.blockSignals(False)

    def set_measurement_disabled(self, disabled):
        self.measurement_disabled_checkbox.blockSignals(True)
        self.measurement_disabled_checkbox.setChecked(bool(disabled))
        self.measurement_disabled_checkbox.blockSignals(False)

    # ---- updates --------------------------------------------------------
    def set_stream_status(self, status):
        self.source_label.setText(f"IP camera stream · {status}")

    def set_source(self, kind, fps=None, frame_count=None, stream=False):
        self._source_kind = kind
        self.undistort_checkbox.setEnabled(True)
        self.play_button.setEnabled(kind != "image")
        self.step_back_button.setEnabled(kind == "video")
        self.step_forward_button.setEnabled(kind == "video")
        self.timeline.setEnabled(kind == "video")
        if kind == "image":
            self.source_label.setText("Зураг · 1 кадр")
            self.timeline.setRange(0, 0)
            self.time_label.setText("1 / 1")
        elif kind == "camera":
            self.source_label.setText("IP camera stream · амьд" if stream
                                      else "USB камер · амьд")
            self.timeline.setRange(0, 0)
            self.time_label.setText("LIVE")
        else:
            count = int(frame_count) if frame_count else 0
            self.timeline.setRange(0, max(0, count - 1))
            self.source_label.setText(
                f"Видео · {count or '?'} кадр · {fps:.1f} fps" if fps else "Видео")
            self.time_label.setText(f"0 / {count or '?'}")

    def set_playback(self, paused, index=0):
        self.play_button.setText("Тоглуулах" if paused else "Түр зогсоох")
        if self.timeline.isEnabled():
            self.timeline.blockSignals(True)
            self.timeline.setValue(int(index))
            self.timeline.blockSignals(False)
            self.time_label.setText(f"{int(index)} / {self.timeline.maximum() + 1}")

    def set_frame(self, index):
        if self.timeline.isEnabled():
            self.timeline.blockSignals(True)
            self.timeline.setValue(int(index))
            self.timeline.blockSignals(False)
            self.time_label.setText(f"{int(index)} / {self.timeline.maximum() + 1}")

    def set_prompts(self, words):
        self.prompts_edit.setText(", ".join(words))

    def stream_url(self):
        return self.stream_url_edit.text().strip()

    def set_stream_url(self, url):
        self.stream_url_edit.setText(str(url or ""))

    def set_confidence(self, value):
        self.confidence_spin.blockSignals(True)
        self.confidence_spin.setValue(float(value))
        self.confidence_spin.blockSignals(False)

    def set_detector_path(self, path):
        self.detector_path_edit.setText(str(path))

    def set_detector_device(self, device):
        self.detector_device_combo.blockSignals(True)
        self.detector_device_combo.setCurrentText(str(device))
        self.detector_device_combo.blockSignals(False)

    def set_depth_device(self, device):
        self.depth_device_combo.blockSignals(True)
        self.depth_device_combo.setCurrentText(device)
        self.depth_device_combo.blockSignals(False)

    def set_depth_path(self, path):
        self.depth_path_edit.setText(str(path))

    def set_depth_scale(self, value):
        self.depth_scale_spin.blockSignals(True)
        self.depth_scale_spin.setValue(float(value))
        self.depth_scale_spin.blockSignals(False)

    def set_depth_range(self, low, high):
        for widget, value in ((self.depth_min_spin, low), (self.depth_max_spin, high)):
            widget.blockSignals(True)
            widget.setValue(float(value))
            widget.blockSignals(False)

    def set_intrinsics(self, intrinsics):
        self._intrinsics_width = int(intrinsics.width)
        self._intrinsics_height = int(intrinsics.height)
        for widget, value in ((self.fx_spin, intrinsics.fx), (self.fy_spin, intrinsics.fy),
                              (self.cx_spin, intrinsics.cx), (self.cy_spin, intrinsics.cy)):
            widget.blockSignals(True)
            widget.setValue(float(value))
            widget.blockSignals(False)
        self.intrinsics_size_label.setText(f"{intrinsics.width} × {intrinsics.height}")

    def set_intrinsics_lock(self, locked):
        self.intrinsics_lock_checkbox.blockSignals(True)
        self.intrinsics_lock_checkbox.setChecked(bool(locked))
        self.intrinsics_lock_checkbox.blockSignals(False)

    def set_visual_mode(self, mode):
        self.visual_mode_combo.blockSignals(True)
        self.visual_mode_combo.setCurrentText(mode)
        self.visual_mode_combo.blockSignals(False)

    def set_measurement_mode(self, mode):
        self.measurement_mode_combo.blockSignals(True)
        self.measurement_mode_combo.setCurrentText(mode)
        self.measurement_mode_combo.blockSignals(False)

    def set_profile_preset(self, key):
        for index in range(self.profile_combo.count()):
            if self.profile_combo.itemData(index) == key:
                self.profile_combo.blockSignals(True)
                self.profile_combo.setCurrentIndex(index)
                self.profile_combo.blockSignals(False)
                return True
        return False

    def profile_preset_values(self, key):
        for item_key, _title, detector, depth, downscale in PROFILE_PRESETS:
            if item_key == key:
                return detector, depth, downscale
        return None

    def set_calibration_available(self, available):
        self.multi_point_calibration_button.setEnabled(bool(available))
        self.distance_calibration_button.setEnabled(bool(available))

    def set_alpha(self, alpha):
        self.alpha_slider.blockSignals(True)
        self.alpha_slider.setValue(int(alpha))
        self.alpha_slider.blockSignals(False)
        self.alpha_label.setText(f"{int(alpha)}%")

    def set_bev(self, enabled):
        self.bev_checkbox.blockSignals(True)
        self.bev_checkbox.setChecked(bool(enabled))
        self.bev_checkbox.blockSignals(False)

    def set_undistort(self, enabled):
        self.undistort_checkbox.blockSignals(True)
        self.undistort_checkbox.setChecked(bool(enabled))
        self.undistort_checkbox.blockSignals(False)

    def set_objects(self, objects):
        selected = self._selected_track_id
        self.objects_table.blockSignals(True)
        self.objects_table.setRowCount(0)
        status_names = {
            "VALIDATED": "✓ баталгаажсан",
            "ESTIMATED": "≈ тооцоолсон",
            "STALE": "хуучирсан",
            "INVALID": "хүчингүй",
            "UNVERIFIED": "шалгаагүй",
        }
        for obj in objects:
            row = self.objects_table.rowCount()
            self.objects_table.insertRow(row)
            predicted = bool(obj.get("predicted", False))
            distance = obj.get("distance_m")
            if distance is not None and obj.get("uncertainty_m") is not None:
                distance_text = f"{distance:.2f} ±{obj['uncertainty_m']:.2f}"
            elif distance is not None:
                distance_text = f"{distance:.2f}"
            else:
                distance_text = "—"
            status = str(obj.get("status", ""))
            status_text = status_names.get(status, status or "—")
            if obj.get("stale"):
                age = obj.get("depth_age_frames")
                status_text = f"хуучирсан ({age} кадр)" if age is not None else "хуучирсан"
            values = (
                f"{obj['track_id']} (P)" if predicted else obj["track_id"],
                f"{obj['label']} · таамаглал" if predicted else obj["label"],
                distance_text,
                "—" if obj.get("width_cm") is None else f"{obj['width_cm']:.1f}",
                "—" if obj.get("height_cm") is None else f"{obj['height_cm']:.1f}",
                status_text,
            )
            reason = str(obj.get("reason", "") or "")
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column == 0:
                    item.setData(Qt.UserRole, int(obj["track_id"]))
                if reason:
                    item.setToolTip(reason)
                self.objects_table.setItem(row, column, item)
        self.objects_table.blockSignals(False)
        if selected is not None:
            self.select_object(selected)
        else:
            self.objects_table.clearSelection()

    def select_object(self, track_id):
        self._selected_track_id = int(track_id) if track_id is not None else None
        self.objects_table.blockSignals(True)
        found = False
        for row in range(self.objects_table.rowCount()):
            item = self.objects_table.item(row, 0)
            if item is not None and int(item.data(Qt.UserRole)) == self._selected_track_id:
                self.objects_table.selectRow(row)
                found = True
                break
        if not found:
            self.objects_table.clearSelection()
            self._selected_track_id = None
        self.objects_table.blockSignals(False)

    def set_active_depth_device(self, device):
        self.device_label.setText(f"Гүний төхөөрөмж: {device}")

    def set_performance(self, detector_ms, depth_ms, fps, device, frame_index,
                        depth_index, dropped=0, measurement_index=None, *,
                        detector_device=None, source_fps=None, frame_age_ms=None,
                        capture_ms=None, measure_ms=None, render_ms=None,
                        end_to_end_ms=None, fallback_reason=None,
                        detector_fps=None, display_fps=None):
        depth_text = f"Depth төхөөрөмж: {device}"
        if detector_device:
            depth_text = f"Detector: {detector_device} · {depth_text}"
        self.device_label.setText(depth_text)
        age = "—" if depth_index is None else max(0, int(frame_index) - int(depth_index))
        measurement_age = ("—" if measurement_index is None else
                           max(0, int(frame_index) - int(measurement_index)))
        self.metric_label.setText(
            f"Detector {detector_ms:.1f} ms · Depth {depth_ms:.1f} ms · "
            f"{fps:.1f} fps · кадр {frame_index} · гүн +{age} · "
            f"хэмжилт +{measurement_age} · drop {dropped}")
        def number(value):
            return "—" if value is None else f"{float(value):.1f}"
        source = "—" if source_fps is None else f"{float(source_fps):.1f}"
        detector_rate = "—" if detector_fps is None else f"{float(detector_fps):.1f}"
        display_rate = "—" if display_fps is None else f"{float(display_fps):.1f}"
        age_ms = "—" if frame_age_ms is None else f"{float(frame_age_ms):.0f}"
        self.timing_label.setText(
            f"Timing: capture {number(capture_ms)} · detector {number(detector_ms)} · "
            f"depth {number(depth_ms)} · measure {number(measure_ms)} · "
            f"render {number(render_ms)} · E2E {number(end_to_end_ms)} ms\n"
            f"Эх {source} fps · Detector {detector_rate} fps · "
            f"Display {display_rate} fps · frame age {age_ms} ms · drop {dropped}")
        self.set_fallback_reason(fallback_reason)

    def set_fallback_reason(self, reason):
        self.fallback_label.setText(f"GPU→CPU: {reason}" if reason else "")

    def set_output_dir(self, path):
        self.output_dir_label.setText(str(path))

    def set_recording(self, active, path=None):
        self.record_button.setText("Record зогсоох" if active else "Record эхлүүлэх")
        if path:
            self.set_status(f"Бичлэг: {path}")

    def set_status(self, text):
        self.status_label.setText(str(text))

