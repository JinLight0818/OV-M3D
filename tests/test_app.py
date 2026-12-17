"""Камергүйгээр үндсэн програмын горим солилт, дүрслэл ба агшин хадгалалтыг шалгана."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src import app
from src.models.detector import Detection
from src.sensor.esp32_tof import Packet


def test_live_toggle_and_snapshot(monkeypatch, tmp_path):
    cfg = yaml.safe_load(Path("config/default_config.yaml").read_text(encoding="utf-8"))
    cfg.update(snapshot_dir=str(tmp_path))
    # Legacy ToF fusion path is opt-in; production default is RGB-only.
    cfg["fusion"].update(enabled=True, dx_m=0., dy_m=0.)
    cfg["serial"]["enabled"] = True
    frame = np.full((240, 320, 3), 45, np.uint8)
    cap = SimpleNamespace(isOpened=lambda: True, set=lambda *args: True,
                          read=lambda: (True, frame.copy()), release=lambda: None)
    monkeypatch.setattr(app.cv2, "VideoCapture", lambda source: cap)
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(app.cv2, name, lambda *args: None)
    monkeypatch.setattr(app.cv2, "getWindowProperty", lambda *args: 1)
    controls = iter("smsq")
    monkeypatch.setattr(app.cv2, "waitKey", lambda ms: ord(next(controls)))
    def detect(_img):
        return [Detection(i, "cup", (100 + i*15, 100, 112 + i*15, 120), 0.9)
                for i in (1, 2)]

    monkeypatch.setattr(app, "Detector", lambda c: SimpleNamespace(
        device="CPU", prompts=("cup",), detect=detect))

    class Depth:
        device = "CPU"
        def estimate(self, image, index, fx):
            self.last_frame_index = index
            return np.ones(image.shape[:2], np.float32)

    monkeypatch.setattr(app, "DepthEstimator", lambda c: Depth())
    sensor = SimpleNamespace(start=lambda: None, close=lambda: None,
                             latest=lambda at: Packet("VL53L1X", 1, 2, (2000,), (0,), at))
    from src.sensor import esp32_tof

    monkeypatch.setattr(esp32_tof, "SerialReader", lambda **kwargs: sensor)
    app.run(cfg, 0)
    records = {rec["mode"]: rec for rec in
               [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*.json")]}
    assert set(records) == {"mono", "fusion"}
    for mode, z in [("mono", 1), ("fusion", 2)]:
        record = records[mode]
        assert record["objects"][0]["xyz_m"][2] == z
        assert record["pairs"][0]["distance_m"] == pytest.approx(15*z/300)
        assert record["pairs"][0]["ids"] == [1, 2]
    files = list(tmp_path.glob("*.png"))
    assert len(files) == 2
    assert app.cv2.imread(str(files[0])).shape == (240, 560, 3)


def test_measure_marks_predicted_track_additively():
    from src.geometry.spatial_3d import Intrinsics, TrackSmoother

    depth = np.full((100, 100), 2.0, np.float32)
    k = Intrinsics(100.0, 100.0, 50.0, 50.0)
    detections = [Detection(4, "cup", (20, 20, 80, 80), 0.9, predicted=True)]
    objects, _pairs = app.measure(
        detections, depth, k, TrackSmoother(),
        {"fraction": 0.38, "percentile": 30},
    )
    assert objects[0]["predicted"] is True
    assert "distance_m" in objects[0]


def test_default_config_is_rgb_only_and_never_starts_tof(monkeypatch, tmp_path):
    """Default production path must not instantiate ESP32/ToF or serial reader."""
    cfg = yaml.safe_load(Path("config/default_config.yaml").read_text(encoding="utf-8"))
    assert cfg["mode"] == "rgb_only"
    assert cfg["fusion"]["enabled"] is False
    assert cfg["serial"]["enabled"] is False
    cfg.update(snapshot_dir=str(tmp_path))
    frame = np.full((120, 160, 3), 40, np.uint8)
    cap = SimpleNamespace(isOpened=lambda: True, set=lambda *args: True,
                          read=lambda: (True, frame.copy()), release=lambda: None)
    monkeypatch.setattr(app.cv2, "VideoCapture", lambda source: cap)
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(app.cv2, name, lambda *args: None)
    monkeypatch.setattr(app.cv2, "getWindowProperty", lambda *args: 1)
    controls = iter("sq")
    monkeypatch.setattr(app.cv2, "waitKey", lambda ms: ord(next(controls)))
    monkeypatch.setattr(app, "Detector", lambda c: SimpleNamespace(
        device="CPU", prompts=("cup",), detect=lambda image: []))
    monkeypatch.setattr(app, "DepthEstimator", lambda c: SimpleNamespace(
        device="CPU", last_frame_index=0,
        estimate=lambda image, index, fx: (setattr(SimpleNamespace(), "x", None),
                                            np.ones(image.shape[:2], np.float32))[1]))
    import sys as _sys

    monkeypatch.setitem(_sys.modules, "src.sensor.esp32_tof", SimpleNamespace(
        SerialReader=lambda **kwargs: (_ for _ in ()).throw(AssertionError("SerialReader must not load")),
        ToFFusion=lambda **kwargs: (_ for _ in ()).throw(AssertionError("ToFFusion must not load"))))
    app.run(cfg, 0)
    records = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert len(records) == 1
    assert records[0]["mode"] == "mono"
    assert records[0]["sensor"] is None
    assert records[0]["tof_seq"] is None
