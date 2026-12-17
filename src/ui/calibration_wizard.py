"""Qt калибровкын wizard: зураг/камераас шатрын самбар цуглуулж, holdout-оор шалгана."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import yaml
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from src.calibration.camera_calibrate import (
    MIN_VIEWS,
    calibrate_views,
    corners,
    save_calibration,
    view_quality,
)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


class CalibrationWizard(QDialog):
    calibration_saved = Signal(object, str)

    def __init__(self, parent=None, *, output_path=None, default_camera=0):
        super().__init__(parent)
        self.setWindowTitle("Камерын калибровк")
        self.resize(820, 620)
        self.output_path = Path(output_path or "config/camera_intrinsics.yaml")
        self.views = []
        self.image_size = None
        self.last_settings = None
        self._capture = None
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._grab_live)
        self._current_frame = None
        self._current_points = None
        self._build_ui(default_camera)

    def _build_ui(self, default_camera):
        layout = QVBoxLayout(self)
        info = QLabel(
            "9×6 дотоод булантай шатрын самбарыг 15–25 өөр өнцөг, зай, налуугаар "
            "бүрэн харагдуулж авна. Нүдний бодит хэмжээг миллиметрээр хэмжиж оруулна. "
            "Хамгийн багадаа 8 ялгаатай, хурц, ирмэгээс таслагдаагүй кадр хэрэгтэй."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        source_row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Зургийн хавтас…")
        self.browse_button = QPushButton("Хавтас сонгох")
        self.load_folder_button = QPushButton("Унших")
        source_row.addWidget(self.folder_edit, 1)
        source_row.addWidget(self.browse_button)
        source_row.addWidget(self.load_folder_button)
        layout.addLayout(source_row)
        self.browse_button.clicked.connect(self._browse_folder)
        self.load_folder_button.clicked.connect(
            lambda: self.load_folder(self.folder_edit.text().strip()))

        live_row = QHBoxLayout()
        live_row.addWidget(QLabel("Камер"))
        self.camera_spin = QSpinBox()
        self.camera_spin.setRange(0, 16)
        self.camera_spin.setValue(int(default_camera))
        live_row.addWidget(self.camera_spin)
        self.live_button = QPushButton("Камер эхлүүлэх")
        self.capture_button = QPushButton("Кадр авах")
        self.capture_button.setEnabled(False)
        live_row.addWidget(self.live_button)
        live_row.addWidget(self.capture_button)
        live_row.addStretch(1)
        layout.addLayout(live_row)
        self.live_button.clicked.connect(self.toggle_live)
        self.capture_button.clicked.connect(self.capture_live_frame)

        self.preview = QLabel("Урьдчилсан харагдац")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(320)
        self.preview.setStyleSheet("background: #181818; color: #888;")
        layout.addWidget(self.preview, 1)

        form = QFormLayout()
        self.square_spin = QDoubleSpinBox()
        self.square_spin.setRange(1.0, 500.0)
        self.square_spin.setDecimals(2)
        self.square_spin.setValue(25.0)
        self.square_spin.setSuffix(" мм")
        self.square_spin.setToolTip(
            "Хэвлэсэн самбарын нэг нүдний бодит талын урт. Хэмжиж баталгаажуулна.")
        form.addRow("Нүдний хэмжээ", self.square_spin)
        self.output_edit = QLineEdit(str(self.output_path))
        form.addRow("Хадгалах зам", self.output_edit)
        layout.addLayout(form)

        self.status_label = QLabel("0 кадр цуглуулсан")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        row = QHBoxLayout()
        self.fit_button = QPushButton("Тохируулах ба хадгалах")
        self.restore_button = QPushButton("Сүүлчийн backup сэргээх")
        row.addWidget(self.fit_button)
        row.addWidget(self.restore_button)
        layout.addLayout(row)
        self.fit_button.clicked.connect(self.fit_and_save)
        self.restore_button.clicked.connect(self.restore_backup)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Хаах")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Зургийн хавтас")
        if path:
            self.folder_edit.setText(path)

    def _set_status(self, text):
        self.status_label.setText(str(text))

    def _preview_frame(self, frame, points=None):
        image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0],
                       QImage.Format.Format_BGR888).copy()
        pixmap = QPixmap.fromImage(image)
        if points is not None:
            from PySide6.QtGui import QColor, QPainter, QPen

            painter = QPainter(pixmap)
            painter.setPen(QPen(QColor("#00ff66"), 1))
            for point in np.asarray(points).reshape(-1, 2):
                painter.drawEllipse(int(point[0]) - 2, int(point[1]) - 2, 4, 4)
            painter.end()
        self.preview.setPixmap(pixmap.scaled(
            max(1, self.preview.width()), max(1, self.preview.height()),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def _add_view(self, frame, points):
        if points is None:
            self._set_status("Самбарын булан олдсонгүй.")
            return False
        shape = (frame.shape[1], frame.shape[0])
        if self.image_size is not None and self.image_size != shape:
            self._set_status("Бүх кадр ижил нягтралтай байх шаардлагатай.")
            return False
        quality = view_quality(frame, points, shape)
        if quality["clipped"]:
            self._set_status("Самбар ирмэгээр таслагдсан байна. Бүрэн харагдуулна уу.")
            return False
        if not quality["sharp"]:
            self._set_status("Кадр хэт бүдэг байна. Камерыг тогтворжуулна уу.")
            return False
        if any(np.linalg.norm(points - old, axis=2).mean() < 4 for old in self.views):
            self._set_status("Өмнөх кадртай давхцаж байна. Өнцөг/зайг өөрчилнө үү.")
            return False
        self.views.append(points)
        self.image_size = shape
        self._set_status(
            f"{len(self.views)} кадр цуглуулсан · хурц {quality['blur_variance']:.0f} · "
            f"хамрах {quality['area_fraction'] * 100:.0f}%")
        return True

    def load_folder(self, path):
        folder = Path(path)
        if not folder.is_dir():
            self._set_status(f"Хавтас олдсонгүй: {folder}")
            return 0
        added = 0
        files = sorted(
            item for item in folder.iterdir()
            if item.suffix.lower() in IMAGE_SUFFIXES
        )
        for item in files:
            frame = cv2.imread(str(item))
            if frame is None:
                continue
            points = corners(frame)
            if points is not None and self._add_view(frame, points):
                added += 1
                self._preview_frame(frame, points)
        if not files:
            self._set_status("Хавтаст зураг алга.")
        else:
            self._set_status(
                f"{folder.name}: {added} кадр нэмэгдлээ · нийт {len(self.views)}")
        return added

    def toggle_live(self):
        if self._capture is not None:
            self._stop_live()
            return
        capture = cv2.VideoCapture(self.camera_spin.value())
        if not capture.isOpened():
            capture.release()
            self._set_status("Камер нээгдсэнгүй.")
            return
        self._capture = capture
        self.live_button.setText("Камер зогсоох")
        self.capture_button.setEnabled(True)
        self._timer.start()

    def _stop_live(self):
        self._timer.stop()
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self.live_button.setText("Камер эхлүүлэх")
        self.capture_button.setEnabled(False)

    def _grab_live(self):
        if self._capture is None:
            return
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return
        self._current_frame = frame
        self._current_points = corners(frame)
        self._preview_frame(frame, self._current_points)

    def capture_live_frame(self):
        if self._current_frame is None or self._current_points is None:
            self._set_status("Кадрт шатрын самбар олдсонгүй.")
            return False
        return self._add_view(self._current_frame, self._current_points)

    def fit_and_save(self):
        if len(self.views) < MIN_VIEWS:
            self._set_status(
                f"Дор хаяж {MIN_VIEWS} ялгаатай кадр хэрэгтэй (одоо {len(self.views)}).")
            return None
        if self.image_size is None:
            self._set_status("Эхлээд кадр цуглуулна уу.")
            return None
        try:
            settings = calibrate_views(
                self.views, self.image_size, float(self.square_spin.value()))
        except ValueError as exc:
            self._set_status(f"Калибровкын алдаа: {exc}")
            return None
        target = Path(self.output_edit.text().strip() or self.output_path)
        try:
            save_calibration(target, settings, backup=True)
        except OSError as exc:
            self._set_status(f"Хадгалах алдаа: {exc}")
            return None
        self.last_settings = settings
        self._set_status(
            f"Хадгалагдлаа: fit RMS {settings['fit_rms_px']:.3f} px · "
            f"holdout p95 {settings['heldout_p95_px']:.3f} px · "
            f"{settings['fit_views']} fit / {settings['validation_views']} holdout · "
            f"{target}")
        self.calibration_saved.emit(settings, str(target))
        return settings

    def restore_backup(self):
        target = Path(self.output_edit.text().strip() or self.output_path)
        backup = target.with_name(target.name + ".bak")
        if not backup.is_file():
            self._set_status("Backup файл олдсонгүй.")
            return False
        try:
            data = yaml.safe_load(backup.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "fx" not in data:
                raise ValueError("Backup калибровкын файл биш байна.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=target.parent, delete=False,
                                    encoding="utf-8") as tmp:
                yaml.safe_dump(data, tmp, sort_keys=False, allow_unicode=True)
                temp_path = Path(tmp.name)
            temp_path.replace(target)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            self._set_status(f"Сэргээх алдаа: {exc}")
            return False
        self.calibration_saved.emit(data, str(target))
        self._set_status(f"Backup сэргээгдлээ: {target}")
        return True

    def done(self, result):
        self._stop_live()
        super().done(result)

    def closeEvent(self, event):
        self._stop_live()
        super().closeEvent(event)
