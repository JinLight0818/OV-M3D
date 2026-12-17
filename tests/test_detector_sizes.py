"""Detector size export paths and compare-script skip behaviour."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from src.models import export_openvino


class FakeYOLOWorld:
    last_kwargs = None
    return_path = None

    def __init__(self, weights):
        self.weights = weights
        self.names = ()

    def set_classes(self, names):
        self.names = tuple(names)

    def export(self, **kwargs):
        FakeYOLOWorld.last_kwargs = dict(kwargs)
        path = Path(FakeYOLOWorld.return_path)
        path.write_bytes(b"onnx")
        return str(path)


def _config(tmp_path):
    return {
        "weights": tmp_path / "weights.pt",
        "onnx_path": tmp_path / "detector.onnx",
        "ir_path": tmp_path / "detector.xml",
        "image_size": 640,
        "prompts": ["cup", "phone"],
    }


def test_export_detector_imgsz_names_and_default_unchanged(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLOWorld=FakeYOLOWorld))
    monkeypatch.setattr(export_openvino, "convert_ir", lambda onnx, ir: Path(ir).touch())
    FakeYOLOWorld.return_path = tmp_path / "exported-320.onnx"
    config = _config(tmp_path)
    output = export_openvino.export_detector(config, 320)
    assert output.name == "detector_320.xml"
    assert (tmp_path / "detector_320.onnx").is_file()
    assert (tmp_path / "detector_320.labels.json").is_file()
    assert (tmp_path / "detector_320.xml").is_file()
    assert FakeYOLOWorld.last_kwargs["imgsz"] == 320

    FakeYOLOWorld.return_path = tmp_path / "exported-default.onnx"
    default_output = export_openvino.export_detector(config)
    assert default_output.name == "detector.xml"
    assert FakeYOLOWorld.last_kwargs["imgsz"] == 640
    assert (tmp_path / "detector.labels.json").is_file()


def test_compare_detector_sizes_skips_empty_folders(tmp_path):
    images = tmp_path / "images"
    models = tmp_path / "models"
    images.mkdir()
    models.mkdir()
    result = subprocess.run(
        [
            sys.executable, "scripts/compare_detector_sizes.py",
            "--images", str(images), "--models", str(models),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "Алгаслаа" in result.stderr


def test_compare_detector_sizes_help_works():
    result = subprocess.run(
        [sys.executable, "scripts/compare_detector_sizes.py", "--help"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--images" in result.stdout


def test_compare_detector_sizes_skips_model_without_labels(tmp_path):
    import cv2
    import numpy as np

    images = tmp_path / "images"
    models = tmp_path / "models"
    images.mkdir()
    models.mkdir()
    assert cv2.imwrite(str(images / "frame.png"), np.zeros((16, 16, 3), np.uint8))
    (models / "detector.xml").touch()
    result = subprocess.run(
        [
            sys.executable, "scripts/compare_detector_sizes.py",
            "--images", str(images), "--models", str(models),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "labels sidecar" in result.stdout
