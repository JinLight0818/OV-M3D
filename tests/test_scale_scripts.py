"""Scale calibration CSV/CLI болон capture script-ийн software гэрээг шалгана."""

import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from scripts.calibrate_scale import load_observations
from scripts.capture_scale_samples import center_roi_raw, summarize
from src.geometry.spatial_3d import Intrinsics

ROOT = Path(__file__).resolve().parents[1]


def _write_observations(path):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("raw_m", "reference_m", "weight",
                                "reference_uncertainty_m", "label", "split"))
        writer.writeheader()
        for raw in (0.5, 0.8, 1.2, 1.7, 2.2):
            writer.writerow({"raw_m": raw, "reference_m": 1.2 * raw + 0.05,
                             "weight": 30, "reference_uncertainty_m": 0.002,
                             "label": f"{raw}", "split": "train"})
        for raw in (0.6, 1.0, 1.5):
            writer.writerow({"raw_m": raw, "reference_m": 1.2 * raw + 0.05,
                             "weight": 30, "reference_uncertainty_m": 0.002,
                             "label": f"{raw}", "split": "validation"})


def test_calibrate_scale_cli_writes_validated_profile_with_backup(tmp_path):
    csv_path = tmp_path / "observations.csv"
    _write_observations(csv_path)
    observations = load_observations(csv_path)
    assert len(observations) == 8
    output = tmp_path / "profile.yaml"
    command = [
        sys.executable, str(ROOT / "scripts/calibrate_scale.py"),
        "--observations", str(csv_path), "--output", str(output),
        "--source", "camera:0", "--resolution", "640x480", "--model-id", "depth",
        "--model-hash", "hash1", "--metadata", '{"note": "test"}',
    ]
    first = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    assert first.returncode == 0, first.stderr
    assert "affine" in first.stdout and "holdout" in first.stdout
    data = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert data["profile_version"] == 1
    assert data["validated"] is True
    assert data["scale"] == pytest.approx(1.2, abs=1e-6)
    assert data["shift_m"] == pytest.approx(0.05, abs=1e-6)
    assert data["source"] == "camera:0"
    assert data["model_hash"] == "hash1"
    assert data["metadata"] == {"note": "test"}
    assert data["validation"]["rmse_m"] < 1e-6
    assert data["validation_count"] == 3
    first_text = output.read_text(encoding="utf-8")
    second = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    assert second.returncode == 0, second.stderr
    assert (tmp_path / "profile.yaml.bak").read_text(encoding="utf-8") == first_text


def test_calibrate_scale_cli_reports_missing_validation(tmp_path):
    csv_path = tmp_path / "train_only.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("raw_m", "reference_m", "split"))
        writer.writeheader()
        for raw in (0.5, 1.0, 1.5):
            writer.writerow({"raw_m": raw, "reference_m": raw, "split": "train"})
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/calibrate_scale.py"),
         "--observations", str(csv_path), "--output", str(tmp_path / "out.yaml")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    assert result.returncode == 1
    assert "validation" in result.stderr


def test_capture_helper_roi_and_summary():
    k = Intrinsics(100.0, 100.0, 50.0, 50.0)
    depth = np.full((100, 100), 2.0, np.float32)
    z, valid_ratio, count = center_roi_raw(depth, k, {"train_focal_px": None})
    assert z == pytest.approx(2.0)
    assert valid_ratio == 1.0 and count == 30 * 30
    depth[:] = np.nan
    z, valid_ratio, count = center_roi_raw(depth, k, {"train_focal_px": None})
    assert z is None and count == 0
    stats = summarize([1.0, 1.1, 0.9, 1.0, None])
    assert stats["count"] == 4
    assert stats["median"] == pytest.approx(1.0)
    assert summarize([None]) is None


def test_capture_scale_samples_real_model_on_video(tmp_path):
    model = ROOT / "models" / "depth.xml"
    image = ROOT / "assets" / "docs" / "indoor_cup_desk.png"
    if not model.is_file() or not image.is_file():
        pytest.skip("models/depth.xml эсвэл sample зураг байхгүй")
    frame = cv2.imread(str(image))
    if frame is None:
        pytest.skip("sample зураг уншигдсангүй")
    frame = cv2.resize(frame, (320, 240))
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(12):
        writer.write(frame)
    writer.release()
    output = tmp_path / "summary.csv"
    raw_output = tmp_path / "raw.csv"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/capture_scale_samples.py"),
         "--source", str(video), "--distances", "0.5,1.0,1.5,2.0",
         "--frames", "2", "--warmup", "1", "--validation-every", "2",
         "--non-interactive", "--depth-device", "CPU",
         "--output", str(output), "--raw-output", str(raw_output)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    assert result.returncode == 0, result.stderr
    with output.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert {row["split"] for row in rows} == {"train", "validation"}
    assert all(float(row["raw_m"]) > 0 for row in rows)
    with raw_output.open(newline="", encoding="utf-8-sig") as stream:
        raw_rows = list(csv.DictReader(stream))
    assert len(raw_rows) == 8
    assert all(row["reference_m"] for row in raw_rows)
