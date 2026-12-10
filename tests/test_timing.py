"""Timing aggregation and benchmark CLI contract."""

import subprocess
import sys
from pathlib import Path

import pytest

from src.diagnostics.timing import TimingSeries, percentile

ROOT = Path(__file__).resolve().parents[1]


def test_timing_empty_and_invalid():
    series = TimingSeries(4)
    summary = series.summary()
    assert summary.count == 0
    assert summary.mean_ms == 0
    assert summary.p95_ms == 0
    assert summary.fps == 0
    with pytest.raises(ValueError):
        TimingSeries(0)
    with pytest.raises(ValueError):
        series.add(-1)
    with pytest.raises(ValueError):
        series.add(float("nan"))


def test_timing_mean_p95_and_window():
    series = TimingSeries(5)
    for value in (10, 20, 30, 40, 50):
        series.add(value)
    summary = series.summary()
    assert summary.count == 5
    assert summary.mean_ms == pytest.approx(30)
    assert summary.p95_ms == 50
    assert summary.fps == pytest.approx(1000 / 30)
    assert percentile([1, 2, 3, 4], 0.5) == 2
    series.add(100)
    assert series.summary().count == 5
    assert series.summary().p95_ms == 100


def test_benchmark_help_works_without_models():
    result = subprocess.run(
        [sys.executable, "scripts/bench_pipeline.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--image" in result.stdout
    assert "--depth-device" in result.stdout


def test_benchmark_missing_models_prints_export_and_exits_one(tmp_path):
    import cv2
    import numpy as np
    import yaml

    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.zeros((16, 16, 3), np.uint8))
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({
            "detector": {
                "ir_path": str(tmp_path / "missing-detector.xml"),
                "prompts": ["cup"],
            },
            "depth": {
                "ir_path": str(tmp_path / "missing-depth.xml"),
                "input_height": 28,
                "input_width": 42,
            },
        }),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable, "scripts/bench_pipeline.py",
            "--image", str(image), "--config", str(config),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Загвар олдсонгүй" in result.stderr
    assert "src.models.export_openvino" in result.stderr
