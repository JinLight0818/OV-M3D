"""Хэмжилтийн чанар, synthetic fixture, олон цэгийн scale calibration-ыг шалгана."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.calibration.camera_calibrate import calibrate_views, save_calibration, view_quality
from src.calibration.scale_calibration import (
    ScaleObservation,
    build_profile,
    calibrate_scale,
    load_profile,
    profile_compatibility,
    relative_uncertainty,
    save_profile,
)
from src.geometry.spatial_3d import (
    STATUS_ESTIMATED,
    STATUS_VALIDATED,
    Intrinsics,
    closest_surface_distance,
    measure_object,
    measure_object_detailed,
    measure_points_detailed,
)
from src.models.depth_estimator import DepthEstimator, model_metadata, relative_focal_scale

FIXTURE = Path(__file__).parent / "fixtures" / "metric_fixtures.json"


def test_shared_synthetic_fixture_python():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    k = Intrinsics(**data["intrinsics"])
    bp = data["back_projection"]
    from src.geometry.spatial_3d import back_project

    x, y, z = back_project(bp["u"], bp["v"], bp["z"], k)
    assert (x, y, z) == pytest.approx((bp["x"], bp["y"], bp["z_out"]), abs=1e-12)
    assert np.hypot(np.hypot(x, y), z) == pytest.approx(bp["radial"], abs=1e-12)

    depth = np.full((480, 640), data["planar_size"]["z"], dtype=np.float64)
    box = [bp["u"] - data["planar_size"]["du_px"] / 2,
           bp["v"] - data["planar_size"]["dv_px"] / 2,
           bp["u"] + data["planar_size"]["du_px"] / 2,
           bp["v"] + data["planar_size"]["dv_px"] / 2]
    measured = measure_object(depth, box, k)
    assert measured.width_cm / 100 == pytest.approx(data["planar_size"]["width_m"], abs=1e-12)
    assert measured.height_cm / 100 == pytest.approx(data["planar_size"]["height_m"], abs=1e-12)

    for name in ("pair_same_depth", "pair_different_depth"):
        case = data[name]
        pair_depth = np.empty((480, 640), dtype=np.float64)
        pair_depth[:] = 0
        for point, z_value in ((case["a"], case["z_a"]), (case["b"], case["z_b"])):
            u, v = int(point[0]), int(point[1])
            pair_depth[v - 3:v + 4, u - 3:u + 4] = z_value
        pair = measure_points_detailed(pair_depth, case["a"], case["b"], k)
        assert pair is not None
        assert pair.distance_m == pytest.approx(case["distance_m"], abs=1e-12)
        assert (pair.delta_x_m, pair.delta_y_m, pair.delta_z_m) == pytest.approx(
            case["delta"], abs=1e-12)

    focal = data["focal_scale"]
    config = {"train_focal_px": focal["train_focal_px"],
              "focal_reference_width": focal["reference_width"]}
    assert relative_focal_scale(config, focal["fx"], focal["width"]) == pytest.approx(
        focal["factor"], abs=1e-12)
    assert relative_focal_scale({"train_focal_px": None}, 600, 640) == 1.0


def test_measure_object_requires_valid_ratio_and_min_samples():
    k = Intrinsics(600, 600, 320, 240)
    depth = np.full((480, 640), np.nan, dtype=np.float32)
    box = [100, 100, 300, 300]
    # Нэг л хүчинтэй пиксел: өмнө нь хэмжилт болдог байсан, одоо INVALID.
    depth[150, 150] = 2.0
    assert measure_object(depth, box, k) is None
    # 50%-иас бага хүчинтэй ROI татгалзана.
    depth[100:300, 100:160] = 2.0
    assert measure_object(depth, box, k) is None
    # Хангалттай хүчинтэй ROI хэмжилт өгч, чанарыг буцаана.
    depth[100:300, 100:300] = 2.0
    result = measure_object_detailed(depth, box, k, calibrated=True, profile_validated=True,
                                     relative_uncertainty=0.01)
    assert result is not None
    measurement, quality = result
    assert measurement.z == pytest.approx(2.0)
    assert quality.status == STATUS_VALIDATED
    assert quality.valid_ratio == 1.0
    assert quality.sample_count == 76 * 76
    assert quality.uncertainty_m > 0.019
    uncalibrated = measure_object_detailed(depth, box, k)
    assert uncalibrated[1].status == STATUS_ESTIMATED
    with pytest.raises(ValueError):
        measure_object_detailed(depth, box, k, relative_uncertainty=-0.1)
    with pytest.raises(ValueError):
        measure_object_detailed(depth, box, k, min_samples=0)


def test_measurement_uncertainty_tracks_noise_and_geometry():
    k = Intrinsics(600, 600, 320, 240)
    depth = np.full((480, 640), 2.0, dtype=np.float64)
    depth[150:250, 200:300] = np.linspace(1.9, 2.1, 100 * 100).reshape(100, 100)
    result = measure_object_detailed(depth, [200, 150, 300, 250], k,
                                     calibrated=True, profile_validated=True)
    assert result is not None
    _measurement, quality = result
    assert quality.spread_m > 0
    assert quality.uncertainty_m > 0
    # Тогтвортой хавтгайд spread 0, uncertainty зөвхөн relative-ээс.
    flat = np.full((100, 100), 2.0)
    _, flat_quality = measure_object_detailed(flat, [20, 20, 80, 80], k,
                                              calibrated=True, profile_validated=True)
    assert flat_quality.uncertainty_m == pytest.approx(0.0)


def test_closest_surface_distance_between_boxes():
    k = Intrinsics(100, 100, 50, 50)
    depth = np.zeros((100, 100), dtype=np.float32)
    depth[40:60, 10:30] = 2.0
    depth[40:60, 50:70] = 2.0
    distance = closest_surface_distance(
        depth, [10, 40, 30, 60], [50, 40, 70, 60], k, fraction=1.0)
    assert distance == pytest.approx(0.42, abs=1e-6)
    depth[:] = np.nan
    assert closest_surface_distance(depth, [10, 40, 30, 60], [50, 40, 70, 60], k) is None


def _observations(scale=1.2, shift=0.05, outlier=False):
    train_raw = [0.5, 0.8, 1.2, 1.7, 2.2, 2.6]
    validation_raw = [0.6, 1.0, 1.5, 2.4]
    items = []
    for index, raw in enumerate(train_raw):
        ref = scale * raw + shift
        if outlier and index == 0:
            ref += 0.4
        items.append(ScaleObservation(raw, ref, label="train", split="train"))
    for raw in validation_raw:
        items.append(ScaleObservation(raw, scale * raw + shift, split="validation"))
    return items


def test_scale_calibration_chooses_affine_only_when_validation_improves():
    result = calibrate_scale(_observations())
    assert result.fit.model == "affine"
    assert result.fit.a == pytest.approx(1.2, abs=1e-6)
    assert result.fit.b == pytest.approx(0.05, abs=1e-6)
    assert result.validated
    assert not result.extrapolation
    assert result.validation.rmse_m < 1e-9
    # Цэвэр пропорциональ өгөгдөлд affine шаардлагагүй.
    pure = [ScaleObservation(raw, 1.2 * raw, split=split)
            for raw, split in [(0.5, "train"), (1.0, "train"), (1.5, "train"),
                               (2.0, "train"), (0.8, "validation"),
                               (1.2, "validation"), (1.8, "validation")]]
    pure_result = calibrate_scale(pure)
    assert pure_result.fit.model == "scale"
    assert pure_result.fit.b == 0.0
    assert pure_result.fit.a == pytest.approx(1.2, abs=1e-9)


def test_scale_calibration_huber_resists_outlier_and_extrapolation_flags():
    result = calibrate_scale(_observations(outlier=True), method="huber")
    assert result.fit.a == pytest.approx(1.2, abs=0.02)
    assert result.fit.b == pytest.approx(0.05, abs=0.03)
    # Validation-д train-ийн мужаас гадуур зай орвол extrapolation тэмдэглэнэ.
    items = _observations() + [ScaleObservation(3.2, 1.2 * 3.2 + 0.05, split="validation")]
    flagged = calibrate_scale(items)
    assert flagged.extrapolation


def test_scale_calibration_requires_separate_validation_split():
    train_only = [ScaleObservation(raw, 1.2 * raw, split="train") for raw in (0.5, 1.0, 1.5)]
    with pytest.raises(ValueError):
        calibrate_scale(train_only)
    with pytest.raises(ValueError):
        ScaleObservation(-1, 1.0)
    with pytest.raises(ValueError):
        ScaleObservation(1.0, 1.0, split="test")


def test_scale_profile_metadata_apply_and_backup(tmp_path):
    result = calibrate_scale(_observations())
    profile = build_profile(
        result, source="camera:/dev/video0", lens="fixed", resolution="640x480",
        model_id="depth-anything-v2-metric-indoor-small",
        model_hash="abc123", reference_uncertainty_m=0.002,
    )
    assert profile.validated and profile.profile_version == 1
    assert profile.calibration_id
    assert profile.metadata == {}
    raw = np.array([0.0, 0.5, 2.0, np.nan], dtype=np.float32)
    corrected = profile.apply(raw)
    assert np.isnan(corrected[0]) and np.isnan(corrected[3])
    np.testing.assert_allclose(corrected[1:3], [1.2 * 0.5 + 0.05, 1.2 * 2 + 0.05], rtol=1e-6)
    assert relative_uncertainty(profile) >= 0.0
    ok, reason = profile_compatibility(profile, source="camera:/dev/video0",
                                       resolution="640x480", model_hash="abc123")
    assert ok and reason
    ok, reason = profile_compatibility(profile, source="camera:/dev/video1")
    assert not ok and "source" in reason
    path = tmp_path / "scale_profile.yaml"
    save_profile(path, profile)
    first = path.read_text(encoding="utf-8")
    second_profile = build_profile(result, source="camera:/dev/video1")
    save_profile(path, second_profile)
    backup = tmp_path / "scale_profile.yaml.bak"
    assert backup.read_text(encoding="utf-8") == first
    loaded = load_profile(path)
    assert loaded.source == "camera:/dev/video1"
    assert loaded.scale == pytest.approx(profile.scale)
    with pytest.raises(ValueError):
        load_profile(tmp_path / "missing.yaml")


def test_camera_calibration_reports_heldout_metrics_and_backup(tmp_path):
    board = np.kron((np.indices((7, 10)).sum(axis=0) % 2).astype("uint8") * 255,
                    np.ones((60, 60), np.uint8))
    corners = np.float32([[0, 0], [599, 0], [599, 419], [0, 419]])
    world = np.float32([[-125, -87.5, 0], [125, -87.5, 0],
                        [125, 87.5, 0], [-125, 87.5, 0]])
    matrix = np.array([[600., 0, 319.5], [0, 600., 239.5], [0, 0, 1.]])
    rng = np.random.default_rng(12)
    views = []
    for _ in range(16):
        rotation = rng.uniform([-.48, -.45, -.17], [.48, .45, .17])
        translation = rng.uniform([-40, -30, 460], [40, 30, 680])
        projected = cv2_project(world, rotation, translation, matrix)
        transform = cv2_get_perspective(corners, projected)
        frame = cv2_warp(board, transform)
        from src.calibration.camera_calibrate import corners as detect_corners

        points = detect_corners(frame)
        assert points is not None
        views.append(points)
        quality = view_quality(frame, points)
        assert quality["sharp"] and not quality["clipped"]
    settings = calibrate_views(views, (640, 480), 25.0)
    assert settings["calibrated"] and settings["model"] == "pinhole_radial"
    assert settings["fit_views"] + settings["validation_views"] == 16
    assert settings["fit_rms_px"] <= 0.5
    assert settings["heldout_p95_px"] <= 1.0
    assert len(settings["per_view_rms_px"]) == 16
    assert settings["calibration_id"]
    path = tmp_path / "intrinsics.yaml"
    save_calibration(path, settings)
    original = path.read_text(encoding="utf-8")
    save_calibration(path, settings)
    assert (tmp_path / "intrinsics.yaml.bak").read_text(encoding="utf-8") == original
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert loaded["fx"] == pytest.approx(600.0, rel=0.02)


def cv2_project(world, rotation, translation, matrix):
    import cv2

    return cv2.projectPoints(world, rotation, translation, matrix, None)[0].reshape(4, 2)


def cv2_get_perspective(corners, projected):
    import cv2

    return cv2.getPerspectiveTransform(corners, projected)


def cv2_warp(board, transform):
    import cv2

    return cv2.warpPerspective(board, transform, (640, 480), borderValue=165)


def test_depth_metadata_and_profile_version(monkeypatch, tmp_path):
    from src.models import depth_estimator

    ir = tmp_path / "depth.xml"
    ir.write_text("<net/>", encoding="utf-8")
    ir.with_suffix(".bin").write_bytes(b"weights")
    config = {
        "backend": "openvino", "ir_path": str(ir), "onnx_path": str(tmp_path / "d.onnx"),
        "input_height": 28, "input_width": 42, "depth_scale": 1.0,
        "depth_every_n_frames": 2, "profile_version": 1,
    }
    metadata = model_metadata(config)
    assert metadata["profile_version"] == 1
    assert metadata["units"] == "m"
    assert metadata["output_convention"] == "axial_depth_estimated"
    assert metadata["model_hash"] and len(metadata["model_hash"]) == 64
    assert metadata["preprocessing_id"].startswith("letterbox")
    assert metadata["train_focal_px"] is None

    class FakeRuntime:
        shape = (1, 3, 28, 42)
        device = "CPU"
        fallback_reason = ""

        def __call__(self, tensor):
            return np.full((1, 28, 42), 2.0, dtype=np.float32)

    monkeypatch.setattr(depth_estimator, "Runtime", lambda _config: FakeRuntime())
    model = DepthEstimator(config)
    assert model.metadata["model_hash"] == metadata["model_hash"]
    assert model.model_hash == metadata["model_hash"]
    with pytest.raises(ValueError):
        DepthEstimator({**config, "profile_version": 0})
    with pytest.raises(ValueError):
        relative_focal_scale({"train_focal_px": -1}, 600, 640)


def test_calibration_profile_rejects_source_and_lens_mismatch():
    from src.media.media_source import resolve_intrinsics

    calibration = {
        "calibrated": True, "width": 640, "height": 480,
        "fx": 600.0, "fy": 600.0, "cx": 319.5, "cy": 239.5,
        "distortion": [0, 0, 0, 0, 0],
        "source_id": "camera:0", "lens": "wide-fixed",
    }
    resolved = resolve_intrinsics(
        calibration, 640, 480, allow_fallback=False,
        source_id="camera:0", lens="wide-fixed")
    assert resolved.calibrated and resolved.origin == "calibration"
    with pytest.raises(Exception, match="source"):
        resolve_intrinsics(calibration, 640, 480, allow_fallback=False,
                           source_id="camera:1")
    with pytest.raises(Exception, match="lens"):
        resolve_intrinsics(calibration, 640, 480, allow_fallback=False,
                           lens="tele")
    fallback = resolve_intrinsics(calibration, 640, 480, source_id="camera:1")
    assert fallback.origin == "fallback" and not fallback.calibrated


def test_measurement_outside_profile_usable_range_is_estimated_extrapolation():
    k = Intrinsics(600, 600, 320, 240)
    depth = np.full((100, 100), 1.0, np.float64)
    inside = measure_object_detailed(
        depth, [20, 20, 80, 80], k, calibrated=True, profile_validated=True,
        usable_range_m=(0.5, 2.0))
    assert inside is not None and inside[1].status == STATUS_VALIDATED
    depth[:] = 3.0
    outside = measure_object_detailed(
        depth, [20, 20, 80, 80], k, calibrated=True, profile_validated=True,
        usable_range_m=(0.5, 2.0))
    assert outside is not None
    assert outside[1].status == STATUS_ESTIMATED
    assert "extrapolation" in outside[1].reason
    with pytest.raises(ValueError):
        measure_object_detailed(depth, [20, 20, 80, 80], k, usable_range_m=(2.0, 0.5))


def test_model_uncertainty_is_added_in_quadrature():
    k = Intrinsics(600, 600, 320, 240)
    depth = np.full((480, 640), 2.0, np.float64)
    box = [270, 190, 370, 290]  # centre at principal point (320, 240)
    base = measure_object_detailed(
        depth, box, k, calibrated=True, profile_validated=True,
        relative_uncertainty=0.01)
    combined = measure_object_detailed(
        depth, box, k, calibrated=True, profile_validated=True,
        relative_uncertainty=0.01, model_uncertainty_m=0.25)
    assert base is not None and combined is not None
    assert combined[1].uncertainty_m > base[1].uncertainty_m
    expected_sigma_z = (0.25 ** 2 + (0.01 * 2.0) ** 2) ** 0.5
    assert combined[1].uncertainty_m == pytest.approx(expected_sigma_z, rel=1e-6)
    with pytest.raises(ValueError):
        measure_object_detailed(depth, box, k, model_uncertainty_m=-0.1)
