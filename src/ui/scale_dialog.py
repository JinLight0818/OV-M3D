"""Олон зайн scale калибровкын Qt dialog: train/validation ажиглалт цуглуулна."""

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from src.calibration.scale_calibration import (
    ScaleObservation,
    build_profile,
    calibrate_scale,
)


class MultiPointScaleDialog(QDialog):
    def __init__(self, parent=None, *, sample_provider=None, metadata=None):
        super().__init__(parent)
        self.setWindowTitle("Олон цэгийн scale калибровк")
        self.resize(720, 520)
        self.sample_provider = sample_provider
        self.metadata = dict(metadata or {})
        self.observations: list[ScaleObservation] = []
        self.result = None
        self.profile = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        info = QLabel(
            "Камерыг тогтвортой бэхэлж, линз/фокус/zoom-ыг өөрчлөхгүй. Хэмжих боломжтой "
            "3+ зайд (жишээ нь 0.5, 1, 1.5, 2, 2.5, 3 м) target байрлуулж, туузаар "
            "хэмжсэн бодит зайг оруулан дээж нэмнэ. Зарим зайг validation гэж тэмдэглэж, "
            "фитэд оруулахгүй. Нэг байрлалд 30–100 fresh кадрын медианыг ашиглана."
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        form = QFormLayout()
        self.reference_spin = QDoubleSpinBox()
        self.reference_spin.setRange(0.05, 50.0)
        self.reference_spin.setDecimals(3)
        self.reference_spin.setSingleStep(0.1)
        self.reference_spin.setValue(1.0)
        self.reference_spin.setSuffix(" м")
        form.addRow("Хэмжсэн reference зай", self.reference_spin)
        self.split_combo = QComboBox()
        self.split_combo.addItem("train (фит)", "train")
        self.split_combo.addItem("validation (holdout)", "validation")
        form.addRow("Хуваарилалт", self.split_combo)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("жишээ нь 1.0 м төв")
        form.addRow("Тэмдэглэл", self.label_edit)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.add_button = QPushButton("Одоогийн кадраас дээж нэмэх")
        self.remove_button = QPushButton("Сонгосон мөрийг хасах")
        row.addWidget(self.add_button)
        row.addWidget(self.remove_button)
        layout.addLayout(row)
        self.add_button.clicked.connect(self.add_current_sample)
        self.remove_button.clicked.connect(self.remove_selected)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("#", "Тэмдэглэл", "Raw (м)", "Reference (м)"))
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table)
        self.summary_label = QLabel("Ажиглалт нэмээгүй")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        buttons = QDialogButtonBox()
        self.fit_button = buttons.addButton("Тохируулах", QDialogButtonBox.ButtonRole.ActionRole)
        self.save_button = buttons.addButton("Профайл хэрэглэх", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self.save_button.setEnabled(False)
        self.fit_button.clicked.connect(self.fit)
        self.save_button.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _split(self):
        return str(self.split_combo.currentData())

    def add_sample(self, raw_m, reference_m, split="train", label=""):
        observation = ScaleObservation(
            float(raw_m), float(reference_m), split=split, label=str(label))
        self.observations.append(observation)
        self._refresh_table()
        return observation

    def add_current_sample(self):
        if self.sample_provider is None:
            self.summary_label.setText("Эх сурвалж эсвэл гүн бэлэн биш байна.")
            return None
        sample = self.sample_provider()
        if not sample or sample.get("raw_m") is None:
            self.summary_label.setText("Одоогийн кадраас хүчинтэй гүн түүвэр авсангүй.")
            return None
        observation = self.add_sample(
            sample["raw_m"], self.reference_spin.value(),
            self._split(), self.label_edit.text().strip())
        self.summary_label.setText(
            f"Нэмэгдлээ: raw {sample['raw_m']:.3f} м → reference "
            f"{self.reference_spin.value():.3f} м ({self._split()})")
        return observation

    def remove_selected(self):
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            if 0 <= row < len(self.observations):
                del self.observations[row]
        self._refresh_table()

    def _refresh_table(self):
        self.table.setRowCount(0)
        for row, item in enumerate(self.observations):
            self.table.insertRow(row)
            values = (str(row + 1), item.label or item.split, f"{item.raw_m:.4f}",
                      f"{item.reference_m:.4f}")
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))

    def fit(self):
        try:
            result = calibrate_scale(self.observations)
        except ValueError as exc:
            self.summary_label.setText(f"Тохируулга хийгдсэнгүй: {exc}")
            self.save_button.setEnabled(False)
            return None
        validation = result.validation
        self.result = result
        self.profile = build_profile(
            result,
            source=str(self.metadata.get("source", "")),
            lens=str(self.metadata.get("lens", "")),
            resolution=str(self.metadata.get("resolution", "")),
            model_id=str(self.metadata.get("model_id", "")),
            model_hash=str(self.metadata.get("model_hash", "")),
            reference_uncertainty_m=float(self.metadata.get("reference_uncertainty_m", 0.0)),
        )
        self.summary_label.setText(
            f"{result.fit.model}: a={result.fit.a:.5f}, b={result.fit.b * 1000:.2f} мм · "
            f"train RMSE {result.fit.residual_rms_m * 1000:.1f} мм · "
            f"validation n={validation.count}, MAE {validation.mae_m * 1000:.1f} мм, "
            f"RMSE {validation.rmse_m * 1000:.1f} мм, p95 {validation.p95_abs_m * 1000:.1f} мм, "
            f"Emax {validation.max_abs_m * 1000:.1f} мм, coverage {validation.coverage * 100:.0f}% · "
            f"{result.reason}")
        self.save_button.setEnabled(bool(self.profile.validated))
        return result
