"""TUM RGB-D benchmark protocol helpers: association, split, masks, metrics, manifest."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import rgbd_benchmark as bench

ROOT = Path(__file__).resolve().parents[1]


def test_timestamp_association_is_nearest_unique_and_bounded():
    rgb = [(0.000, "rgb/0.png"), (0.040, "rgb/1.png"), (0.100, "rgb/2.png")]
    depth = [(0.005, "depth/0.png"), (0.036, "depth/1.png"), (0.200, "depth/2.png")]
    pairs = bench.associate_timestamps(rgb, depth, max_dt=0.02)
    assert [pair["rgb_path"] for pair in pairs] == ["rgb/0.png", "rgb/1.png"]
    assert [pair["depth_path"] for pair in pairs] == ["depth/0.png", "depth/1.png"]
    assert max(pair["dt_s"] for pair in pairs) <= 0.02
    assert len({pair["depth_path"] for pair in pairs}) == len(pairs)
    with pytest.raises(ValueError):
        bench.associate_timestamps(rgb, depth, max_dt=0)


def test_contiguous_split_after_stride_does_not_shuffle():
    pairs = [{"rgb_timestamp": float(index)} for index in range(100)]
    selected = bench.select_split(pairs, "all", stride=5)
    assert [item["rgb_timestamp"] for item in selected] == [float(i) for i in range(0, 100, 5)]
    calibration = bench.select_split(pairs, "calibration", stride=5)
    validation = bench.select_split(pairs, "validation", stride=5)
    assert calibration + validation == selected
    assert max(item["rgb_timestamp"] for item in calibration) < min(
        item["rgb_timestamp"] for item in validation)
    assert len(calibration) == int(len(selected) * 0.7)
    assert bench.select_split(pairs, "holdout", stride=5) == selected
    with pytest.raises(ValueError):
        bench.select_split(pairs, "validation", stride=0)
    with pytest.raises(ValueError):
        bench.select_split([], "all")
    with pytest.raises(ValueError):
        bench.select_split(pairs, "bogus")


def test_reference_depth_scaling_and_validation(tmp_path):
    import cv2

    raw = np.zeros((4, 4), np.uint16)
    raw[0, 0] = 5000
    raw[1, 1] = 10000
    raw[2, 2] = 0
    path = tmp_path / "depth.png"
    assert cv2.imwrite(str(path), raw)
    depth = bench.load_reference_depth(path)
    assert depth[0, 0] == pytest.approx(1.0)
    assert depth[1, 1] == pytest.approx(2.0)
    assert np.isnan(depth[2, 2])
    with pytest.raises(ValueError):
        bench.load_reference_depth(path, size=(5, 5))
    with pytest.raises(ValueError):
        bench.load_reference_depth(tmp_path / "missing.png")


def test_depth_metrics_coverage_masks_invalid_prediction_and_bins():
    ref = np.full((10, 10), 1.0, np.float32)
    ref[0, :] = 0.0          # invalid reference
    ref[1, :] = 6.0          # outside 0.3..5.0 m
    ref[2, :2] = 2.0         # bin 2-3 m (20 pixels total? 2 pixels here)
    pred = np.full((10, 10), 1.1, np.float32)
    pred[3, :5] = np.nan     # invalid prediction
    pred[4, :5] = -1.0
    metrics = bench.depth_metrics(pred, ref)
    assert metrics["reference_valid_pixels"] == 80
    assert metrics["evaluated_pixels"] == 70
    assert metrics["coverage"] == pytest.approx(70 / 80)
    assert metrics["bias_m"] == pytest.approx((68 * 0.1 + 2 * -0.9) / 70)
    assert metrics["mae_m"] == pytest.approx((68 * 0.1 + 2 * 0.9) / 70)
    assert metrics["rmse_m"] == pytest.approx(((68 * 0.01 + 2 * 0.81) / 70) ** 0.5)
    assert metrics["p95_abs_m"] == pytest.approx(0.1)
    assert metrics["emax_m"] == pytest.approx(0.9)
    bin_2_3 = metrics["distance_bins"]["2.0-3.0"]
    assert bin_2_3["count"] == 2
    assert bin_2_3["mae_m"] == pytest.approx(0.9)
    with pytest.raises(ValueError):
        bench.depth_metrics(np.ones((5, 5)), np.ones((4, 4)))
    with pytest.raises(ValueError):
        bench.depth_metrics(np.ones((2, 2, 3)), np.ones((2, 2)))


def test_roi_reference_depth_uses_valid_median_and_handles_empty():
    ref = np.full((100, 100), np.nan, np.float32)
    ref[40:60, 40:60] = 2.0
    ref[40:50, 40:50] = 3.0
    value = bench._roi_reference_depth(ref, [20, 20, 80, 80])
    assert value == pytest.approx(2.0, abs=0.2)
    assert bench._roi_reference_depth(np.full((10, 10), np.nan, np.float32),
                                      [0, 0, 5, 5]) is None
    assert bench._roi_reference_depth(ref, [80, 80, 70, 70]) is None


def test_manifest_and_protocol_are_consistent_and_locked():
    manifest = json.loads((ROOT / "data/benchmark/video_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "data/benchmark/protocol.json").read_text(encoding="utf-8"))
    ids = {entry["id"] for entry in manifest["entries"]}
    assert {"tum_freiburg1_desk", "tum_freiburg1_desk2", "arkitscenes_3dod",
            "challenge_fair_walk", "ovm3d_det_reference_demo"} <= ids
    for entry in manifest["entries"]:
        assert entry["license"]
        assert "role" in entry and "metric_use" in entry
    tum = next(entry for entry in manifest["entries"] if entry["id"] == "tum_freiburg1_desk")
    assert "CC BY 4.0" in tum["license"]
    assert tum["archive_sha256"] and len(tum["archive_sha256"]) == 64
    assert tum["has_rgb"] and tum["has_depth"]
    assert manifest["entries"][2]["metric_use"].startswith("NOT_APPLICABLE")
    assert protocol["locked"] is True
    assert protocol["calibration_rule"]["fit_input"].startswith("RGB-only")
    assert protocol["metric_definitions"]["reference_valid_mask"]
    assert len(protocol["datasets"]) == 2
