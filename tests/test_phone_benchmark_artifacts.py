"""Phone RGB-only benchmark artifacts: required outputs, provenance and no false claims."""

import csv
import json
from pathlib import Path

import cv2

from src.calibration.phone_profile import compatible, load_profile

ROOT = Path(__file__).resolve().parents[1]


def test_phone_manifest_protocol_and_required_artifacts():
    manifest = json.loads((ROOT / "data/phone_benchmark/manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "data/phone_benchmark/protocol.json").read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "data/phone_benchmark/profile_schema.json").read_text(encoding="utf-8"))
    assert schema["title"] == "OV-M3D PhoneCameraProfile v1"
    assert "reference depth" in manifest["rgb_only_contract"]
    assert manifest["phone_connection_probe_2026_12_17"]["physical_phone_status"] == "UNVERIFIED"
    ids = {entry["id"] for entry in manifest["entries"]}
    assert {"iphone15pro_live_usb_tunnel", "iphone15pro_live_wifi_mjpeg",
            "replay_tum_desk2_rgb_only_fixture"} <= ids
    replay = next(entry for entry in manifest["entries"]
                  if entry["id"] == "replay_tum_desk2_rgb_only_fixture")
    assert replay["phone_recorded"] is False
    assert replay["status"] == "REPLAY_FIXTURE_NOT_PHONE"
    assert protocol["locked"] is True
    assert protocol["physical_reference_protocol"]["current_status"].startswith("UNVERIFIED")
    assert "ToF" in protocol["runtime_contract"]["forbidden_runtime_inputs"]
    assert "reference depth" in protocol["runtime_contract"]["forbidden_runtime_inputs"]
    profile = load_profile(ROOT / replay["profile"])
    ok, _ = compatible(profile, device_id="replay-fixture", lens="tum-freiburg1-640x480",
                       zoom=1.0, resolution=(640, 480), orientation="landscape_right",
                       mirror=False)
    assert ok
    assert profile.provenance.get("phone_recorded") is False
    required = [
        "baseline_metrics.json", "final_metrics.json", "per_frame.csv", "per_trial.csv",
        "per_object.csv", "environment.json", "error_vs_distance.png",
        "error_distribution.png", "uncertainty_calibration.png", "latency_fps.png",
        "temporal_stability.png",
    ]
    for name in required:
        assert (ROOT / "results/phone_benchmark" / name).is_file(), name
    demo = [
        "results/demo/phone_rgb_only_demo.mp4",
        "results/demo/phone_rgb_only_screenshot.png",
        "results/demo/phone_rgb_only_preview.gif",
    ]
    for name in demo:
        assert (ROOT / name).is_file(), name


def test_phone_benchmark_provenance_is_honest_and_trials_unverified():
    baseline = json.loads((ROOT / "results/phone_benchmark/baseline_metrics.json").read_text(encoding="utf-8"))
    final = json.loads((ROOT / "results/phone_benchmark/final_metrics.json").read_text(encoding="utf-8"))
    for report in (baseline, final):
        assert report["provenance"]["evaluation_kind"] == "offline_replay_fixture_not_phone"
        assert report["provenance"]["phone_recorded"] is False
        assert report["provenance"]["physical_phone_holdout"] == "UNVERIFIED"
        assert report["provenance"]["reference_depth_used_in_runtime"] is False
        assert report["phone_replay_pipeline"]["profile_compatible"] is True
    assert final["metrics"]["mae_m"] < baseline["metrics"]["mae_m"]
    assert final["metrics"]["coverage"] == baseline["metrics"]["coverage"]
    with (ROOT / "results/phone_benchmark/per_trial.csv").open(newline="", encoding="utf-8-sig") as stream:
        trials = list(csv.DictReader(stream))
    assert len(trials) == 1
    assert trials[0]["status"] == "UNVERIFIED"
    assert "No physical iPhone" in trials[0]["reason"]
    replay = json.loads((ROOT / "results/phone_benchmark/replay/pipeline_summary.json").read_text(encoding="utf-8"))
    assert replay["replay_fixture"] is True
    assert replay["phone_recorded"] is False
    assert replay["live_phone_verified"] is False
    assert replay["reference_depth_used_in_runtime"] is False
    assert replay["external_depth_sensor_used"] is False
    assert replay["frames"]["processed"] == 127


def test_phone_demo_video_decodes_and_screenshot_valid():
    path = ROOT / "results/demo/phone_rgb_only_demo.mp4"
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened()
    count = 0
    shape = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        count += 1
        shape = frame.shape
    capture.release()
    assert count == 127 and shape == (536, 1280, 3)
    screenshot = cv2.imread(str(ROOT / "results/demo/phone_rgb_only_screenshot.png"))
    assert screenshot is not None and screenshot.shape == (536, 1280, 3)
    with (ROOT / "results/phone_benchmark/pixel_error_stats.json").open(encoding="utf-8") as stream:
        stats = json.load(stream)
    assert stats["phone_recorded"] is False
    assert stats["evaluation_kind"] == "offline_replay_fixture_not_phone"
    assert stats["uncertainty_calibration"]["production_2sigma_coverage"] > 0.85
