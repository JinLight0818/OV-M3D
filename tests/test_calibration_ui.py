"""Калибровкын wizard, олон цэгийн scale dialog, профайл ба stale төлөвийн тест."""

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
import yaml
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from src.calibration.scale_calibration import (
    ScaleObservation,
    build_profile,
    calibrate_scale,
)
from src.media.media_source import CameraIntrinsics, Frame
from src.ui.calibration_wizard import CalibrationWizard
from src.ui.main_window import MainWindow
from src.ui.scale_dialog import MultiPointScaleDialog
from src.ui.worker import DepthResult, DetectorResult, FrameJob, Generation


@pytest.fixture
def app():
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def _write_board_images(folder, count=16):
    board = np.kron((np.indices((7, 10)).sum(axis=0) % 2).astype("uint8") * 255,
                    np.ones((60, 60), np.uint8))
    source = np.float32([[0, 0], [599, 0], [599, 419], [0, 419]])
    world = np.float32([[-125, -87.5, 0], [125, -87.5, 0],
                        [125, 87.5, 0], [-125, 87.5, 0]])
    matrix = np.array([[600., 0, 319.5], [0, 600., 239.5], [0, 0, 1.]])
    rng = np.random.default_rng(12)
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        rotation = rng.uniform([-.48, -.45, -.17], [.48, .45, .17])
        translation = rng.uniform([-40, -30, 460], [40, 30, 680])
        projected = cv2.projectPoints(world, rotation, translation, matrix, None)[0].reshape(4, 2)
        transform = cv2.getPerspectiveTransform(source, projected)
        frame = cv2.warpPerspective(board, transform, (640, 480), borderValue=165)
        assert cv2.imwrite(str(folder / f"{index:02d}.png"), frame)


def test_calibration_wizard_folder_fit_backup_and_restore(tmp_path, app):
    folder = tmp_path / "boards"
    _write_board_images(folder)
    output = tmp_path / "camera_intrinsics.yaml"
    wizard = CalibrationWizard(output_path=output)
    saved = []
    wizard.calibration_saved.connect(lambda settings, path: saved.append((settings, path)))
    try:
        assert wizard.load_folder(folder) == 16
        assert len(wizard.views) == 16
        wizard.square_spin.setValue(25.0)
        first = wizard.fit_and_save()
        assert first is not None and output.is_file()
        assert first["fit_rms_px"] <= 0.5
        assert first["heldout_p95_px"] <= 1.0
        assert first["fx"] == pytest.approx(600.0, rel=0.02)
        assert "holdout p95" in wizard.status_label.text()
        first_text = output.read_text(encoding="utf-8")
        second = wizard.fit_and_save()
        assert second is not None
        backup = tmp_path / "camera_intrinsics.yaml.bak"
        assert backup.is_file()
        assert backup.read_text(encoding="utf-8") == first_text
        output.write_text("fx: 1.0\n", encoding="utf-8")
        assert wizard.restore_backup() is True
        assert yaml.safe_load(output.read_text(encoding="utf-8"))["fx"] == pytest.approx(
            first["fx"])
        assert len(saved) == 3
    finally:
        wizard.close()


def test_calibration_wizard_rejects_blur_clipped_duplicate(app, tmp_path):
    wizard = CalibrationWizard(output_path=tmp_path / "cam.yaml")
    try:
        frame = np.full((480, 640, 3), 120, np.uint8)
        # Хурц бус хавтгай кадр татгалзана.
        points = np.zeros((54, 1, 2), np.float32)
        points[:, 0, 0] = np.tile(np.arange(9), 6) * 50 + 80
        points[:, 0, 1] = np.repeat(np.arange(6), 9) * 50 + 50
        assert wizard._add_view(frame, points) is False
        assert "бүдэг" in wizard.status_label.text()
        # Хурц хээтэй кадр нэмэгдэж, давхардал татгалзана.
        pattern = ((np.indices((480, 640)).sum(axis=0) % 2) * 255).astype(np.uint8)
        sharp = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
        assert wizard._add_view(sharp, points) is True
        assert wizard._add_view(sharp, points) is False
        assert "давхцаж" in wizard.status_label.text()
        # Ирмэгт таслагдсан булан татгалзана.
        clipped = points.copy()
        clipped[0, 0, 0] = 0
        assert wizard._add_view(sharp, clipped) is False
        assert "таслагдсан" in wizard.status_label.text()
        assert wizard.fit_and_save() is None
    finally:
        wizard.close()


def _scale_profile(scale=1.2, shift=0.05, source="0", resolution="80x48"):
    train = [ScaleObservation(raw, scale * raw + shift, split="train")
             for raw in (0.5, 0.8, 1.2, 1.7, 2.2)]
    validation = [ScaleObservation(raw, scale * raw + shift, split="validation")
                  for raw in (0.6, 1.0, 1.5)]
    result = calibrate_scale(train + validation)
    return build_profile(result, source=source, resolution=resolution, model_id="depth",
                         model_hash="", reference_uncertainty_m=0.002)


def test_multi_point_scale_dialog_collects_fits_and_builds_profile(app):
    samples = iter([0.5, 0.8, 1.2, 1.7, 2.2, 0.6, 1.0, 1.5])

    def provider():
        return {"raw_m": next(samples), "valid_ratio": 1.0, "sample_count": 900}

    dialog = MultiPointScaleDialog(
        sample_provider=provider,
        metadata={"source": "0", "resolution": "80x48", "model_id": "depth"})
    try:
        for index in range(5):
            dialog.reference_spin.setValue(1.2 * [0.5, 0.8, 1.2, 1.7, 2.2][index] + 0.05)
            dialog.split_combo.setCurrentIndex(0)
            assert dialog.add_current_sample() is not None
        for index in range(3):
            dialog.reference_spin.setValue(1.2 * [0.6, 1.0, 1.5][index] + 0.05)
            dialog.split_combo.setCurrentIndex(1)
            assert dialog.add_current_sample() is not None
        assert dialog.table.rowCount() == 8
        result = dialog.fit()
        assert result is not None and dialog.profile is not None
        assert dialog.profile.validated
        assert dialog.profile.scale == pytest.approx(1.2, abs=1e-6)
        assert dialog.profile.shift_m == pytest.approx(0.05, abs=1e-6)
        assert dialog.save_button.isEnabled()
        assert "validation" in dialog.summary_label.text()
        dialog.table.selectRow(0)
        dialog.remove_selected()
        assert dialog.table.rowCount() == 7
        assert dialog.fit() is not None  # train 4, validation 3 хэвээр хангалттай
    finally:
        dialog.close()


def test_multi_point_scale_dialog_insufficient_data(app):
    dialog = MultiPointScaleDialog(sample_provider=lambda: None)
    try:
        assert dialog.add_current_sample() is None
        assert dialog.fit() is None
        assert "хийгдсэнгүй" in dialog.summary_label.text()
    finally:
        dialog.close()


def _job(index, generation, width=80, height=48):
    frame = Frame(np.full((height, width, 3), index, np.uint8), index, index / 30)
    k = CameraIntrinsics(40.0, 40.0, width / 2, height / 2, width, height)
    return FrameJob(frame, generation.current(), k, source_kind="camera")


def test_profile_applied_persisted_and_stale_measurement_flow(tmp_path, app):
    path = tmp_path / "settings.ini"
    settings = QSettings(str(path), QSettings.Format.IniFormat)
    config = {"depth": {"train_focal_px": 40.0, "focal_reference_width": 80}}
    generation = Generation()
    window = MainWindow(config, calibration={}, generation=generation, settings=settings)
    first, second = _job(0, generation), _job(1, generation)
    detection = SimpleNamespace(track_id=1, label="cup", box=(20, 10, 60, 38), confidence=0.9)
    raw = np.full((48, 80), 2.0, np.float32)
    profile = _scale_profile()
    try:
        window.source_ref = "0"
        window._on_frame(first)
        window.controls.hfov_spin.setValue(90.0)
        window.controls.hfov_apply_button.click()
        assert window.k.fx == pytest.approx(40.0)
        window._on_depth(DepthResult(first, raw, 1.0, generation.current(), "CPU"))
        window._on_detections(DetectorResult(first, (detection,), 1.0, generation.current()))
        assert window.objects and window.objects[0]["status"] == "ESTIMATED"
        assert window.objects[0]["depth_age_frames"] == 0
        assert window._apply_scale_profile(profile) is True
        assert window.depth_scale == pytest.approx(1.2)
        assert window._depth_shift == pytest.approx(0.05)
        assert window._profile_validated is True
        expected_z = 2.0 * 1.2 + 0.05
        assert window.objects[0]["xyz_m"][2] == pytest.approx(expected_z)
        record = window._snapshot_record()
        assert record["profile_id"] == profile.calibration_id
        assert record["scale"] == pytest.approx(1.2)
        assert record["shift_m"] == pytest.approx(0.05)
        assert record["unit"] == "m"
        assert record["measurement_status"] == "ESTIMATED"
        assert record["detector_frame_index"] == 0
        assert "depth" in record["model_hashes"]

        # Дараагийн кадр дээр шинэ гүн/илрүүлэлт ирээгүй → STALE.
        window._on_frame(second)
        assert window.objects[0]["status"] == "STALE"
        assert window.objects[0]["depth_age_frames"] == 1
        assert window._snapshot_record()["measurement_status"] == "STALE"
        table_status = window.controls.objects_table.item(0, 5).text()
        assert "хуучирсан" in table_status

        # Ижил кадрын шинэ depth+detection → дахин хүчинтэй.
        window._on_depth(DepthResult(second, raw, 1.0, generation.current(), "CPU"))
        window._on_detections(DetectorResult(second, (detection,), 1.0, generation.current()))
        assert window.objects[0]["status"] == "ESTIMATED"
        assert window.objects[0]["depth_age_frames"] == 0
    finally:
        window.close()

    reopened = MainWindow(config, calibration={}, generation=generation,
                          settings=QSettings(str(path), QSettings.Format.IniFormat))
    try:
        reopened.source_ref = "0"
        reopened._on_frame(first)
        assert reopened.depth_scale == pytest.approx(1.2)
        assert reopened._depth_shift == pytest.approx(0.05)
        assert reopened.scale_profile is not None
        assert reopened._profile_validated is True
    finally:
        reopened.close()


def test_invalid_depth_measurement_is_reported_with_reason(app):
    from src import app as app_module
    from src.geometry.spatial_3d import Intrinsics, TrackSmoother
    from src.models.detector import Detection

    depth = np.full((100, 100), np.nan, np.float32)
    k = Intrinsics(100.0, 100.0, 50.0, 50.0)
    objects, pairs = app_module.measure(
        [Detection(1, "cup", (20, 20, 80, 80), 0.9)], depth, k, TrackSmoother(),
        {"fraction": 0.38, "percentile": 30})
    assert pairs == []
    assert len(objects) == 1
    assert objects[0]["valid"] is False
    assert objects[0]["status"] == "INVALID"
    assert objects[0]["xyz_m"] is None
    assert objects[0]["reason"]


def test_live_pairing_uses_cached_detections_for_same_frame(app, tmp_path):
    from PySide6.QtCore import QSettings

    settings = QSettings(str(tmp_path / "pair.ini"), QSettings.Format.IniFormat)
    config = {"depth": {"train_focal_px": 40.0, "focal_reference_width": 80}}
    generation = Generation()
    window = MainWindow(config, calibration={}, generation=generation, settings=settings)
    frames = [_job(index, generation) for index in range(3)]
    detection = SimpleNamespace(track_id=7, label="cup", box=(20, 10, 60, 38), confidence=0.9)
    raw = np.full((48, 80), 2.0, np.float32)
    try:
        window.source_ref = "0"
        window._on_frame(frames[0])
        window.controls.hfov_spin.setValue(90.0)
        window.controls.hfov_apply_button.click()
        # Detector frame 0, 1 хоёрыг эхлээд дуусгаж, дараа нь depth 0 ирнэ.
        window._on_detections(DetectorResult(frames[0], (detection,), 1.0,
                                             generation.current()))
        window._on_frame(frames[1])
        window._on_detections(DetectorResult(frames[1], (detection,), 1.0,
                                             generation.current()))
        assert not window.objects
        window._on_depth(DepthResult(frames[0], raw, 1.0, generation.current(), "CPU"))
        assert window._pair_result is not None and window._pair_result[0] == 0
        assert window.objects and window.objects[0]["track_id"] == 7
        # Depth 1 одоо ирэхэд frame 1-ийн cached detection-той хослоно.
        window._on_depth(DepthResult(frames[1], raw, 1.0, generation.current(), "CPU"))
        assert window._pair_result[0] == 1
        assert window._snapshot_record()["frame_index"] == 1
    finally:
        window.close()


def test_profile_presets_change_intervals(app, tmp_path):
    from PySide6.QtCore import QSettings

    settings = QSettings(str(tmp_path / "preset.ini"), QSettings.Format.IniFormat)
    window = MainWindow({}, calibration={}, settings=settings)
    try:
        window._apply_profile_preset("fast")
        assert (window.detector_interval, window.depth_interval,
                window.detector_downscale) == (2, 6, 0.75)
        window._apply_profile_preset("accurate")
        assert (window.detector_interval, window.depth_interval,
                window.detector_downscale) == (1, 1, 1.0)
        assert "Нарийвчлалтай" in window.controls.status_label.text()
        window._apply_profile_preset("balanced")
        assert (window.detector_interval, window.depth_interval,
                window.detector_downscale) == (1, 4, 1.0)
    finally:
        window.close()
