"""RGB-only phone contract, phone profile binding, replay pipeline and capture workflow."""

import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from scripts import phone_reference_capture as capture
from scripts import phone_rgb_pipeline as phone
from src.calibration.phone_profile import (
    calibration_dict,
    compatible,
    from_calibration,
    load_profile,
    save_profile,
)
from src.calibration.scale_calibration import (
    ScaleObservation,
    build_profile,
    calibrate_scale,
)
from src.calibration.scale_calibration import (
    save_profile as save_scale_profile,
)
from src.media.media_source import IntrinsicsError, resolve_intrinsics

ROOT = Path(__file__).resolve().parents[1]


def _calibration():
    return {
        "calibrated": True, "model": "pinhole_radial", "calibration_id": "cal-phone-1",
        "width": 320, "height": 240, "fx": 260.0, "fy": 260.0, "cx": 159.5, "cy": 119.5,
        "distortion": [0.1, -0.2, 0.0, 0.0, 0.0], "square_mm": 25.0,
    }


def _profile(**overrides):
    kwargs = {
        "device_id": "iphone15pro-test", "lens": "wide-1x", "zoom": 1.0, "resolution": (320, 240),
        "orientation": "landscape_right", "mirror": False, "transport": "wifi_mjpeg",
        "model_id": "depth-model", "model_hash": "a" * 64, "valid_working_range_m": (0.3, 3.0),
        "notes": "test profile"}
    kwargs.update(overrides)
    return from_calibration(_calibration(), **kwargs)


def _fake_scale_profile(model_hash="a" * 64):
    train = [ScaleObservation(raw, 1.2 * raw, split="train")
             for raw in (0.5, 0.8, 1.2, 1.7, 2.2)]
    validation = [ScaleObservation(raw, 1.2 * raw, split="validation")
                  for raw in (0.6, 1.0, 1.5)]
    result = calibrate_scale(train + validation)
    return build_profile(result, source="phone", resolution="320x240",
                         model_id="fake-depth", model_hash=model_hash)


def _make_video(path, width=320, height=240, frames=4):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0,
                             (width, height))
    for index in range(frames):
        frame = np.full((height, width, 3), 20 + index * 10, np.uint8)
        cv2.rectangle(frame, (60, 50), (200, 190), (40, 200, 80), -1)
        writer.write(frame)
    writer.release()


class _FakeDepth:
    def __init__(self, model_hash="a" * 64, value=1.5):
        self.metadata = {
            "model_id": "fake-depth", "model_hash": model_hash, "units": "m",
            "output_convention": "axial_depth_estimated", "input_size": [42, 28],
            "preprocessing_id": "fake",
        }
        self.model_hash = model_hash
        self.device = "CPU (fake)"
        self.value = value
        self.calls = 0
        self.last_frame_index = None

    def reset(self):
        self.last_frame_index = None

    def estimate_raw(self, frame, frame_index):
        self.calls += 1
        self.last_frame_index = frame_index
        return np.full(frame.shape[:2], self.value, np.float32)


class _FakeDetector:
    device_label = "CPU (fake)"
    prompts = ("cup",)

    def __init__(self):
        self.calls = 0

    def reset(self):
        pass

    def detect(self, frame, track=True):
        self.calls += 1
        return [SimpleNamespace(track_id=1, label="cup", box=(80.0, 50.0, 180.0, 160.0),
                                confidence=0.91, predicted=False)]


def _mini_config():
    return {
        "mode": "rgb_only",
        "camera_width": 320, "camera_height": 240,
        "sampling": {"fraction": 0.38, "percentile": 30},
        "smoothing": {"method": "ema", "alpha": 1.0},
        "detector": {}, "depth": {},
    }


def test_phone_profile_roundtrip_backup_and_binding_checks(tmp_path):
    profile = _profile()
    assert profile.profile_id and profile.calibration_id == "cal-phone-1"
    assert profile.validated is True
    ok, reason = compatible(profile, device_id="iphone15pro-test", lens="wide-1x",
                            zoom=1.0, resolution=(320, 240),
                            orientation="landscape_right", mirror=False,
                            model_hash="a" * 64)
    assert ok and reason
    for kwargs, token in (
        ({"device_id": "other-phone"}, "device_id"),
        ({"lens": "ultrawide"}, "lens"),
        ({"zoom": 2.0}, "zoom"),
        ({"resolution": (640, 480)}, "resolution"),
        ({"orientation": "portrait"}, "orientation"),
        ({"mirror": True}, "mirror"),
        ({"model_hash": "b" * 64}, "model_hash"),
    ):
        bad, reason = compatible(profile, **kwargs)
        assert not bad and token in reason
    path = tmp_path / "phone_profile.yaml"
    save_profile(path, profile)
    first = path.read_text(encoding="utf-8")
    rotated = _profile(orientation="portrait")
    save_profile(path, rotated)
    assert (tmp_path / "phone_profile.yaml.bak").read_text(encoding="utf-8") == first
    loaded = load_profile(path)
    assert loaded.profile_id == rotated.profile_id
    assert loaded.resolution == (320, 240)
    with pytest.raises(ValueError):
        load_profile(tmp_path / "missing.yaml")
    with pytest.raises(ValueError):
        from_calibration(_calibration(), device_id="", lens="wide")
    with pytest.raises(ValueError):
        from_calibration({**_calibration(), "width": 999}, device_id="x", lens="y",
                         resolution=(320, 240))


def test_phone_profile_calibration_dict_rejects_runtime_mismatch():
    profile = _profile()
    cal = calibration_dict(profile)
    resolved = resolve_intrinsics(
        cal, 320, 240, allow_fallback=False, source_id="iphone15pro-test",
        lens="wide-1x", zoom=1.0, orientation="landscape_right", mirror=False)
    assert resolved.calibrated and resolved.fx == pytest.approx(260.0)
    for kwargs, token in (
        ({"source_id": "other"}, "source"),
        ({"lens": "tele"}, "lens"),
        ({"zoom": 2.0}, "zoom"),
        ({"orientation": "portrait"}, "orientation"),
        ({"mirror": True}, "mirror"),
    ):
        call = {"source_id": "iphone15pro-test", "lens": "wide-1x", "zoom": 1.0,
                "orientation": "landscape_right", "mirror": False}
        call.update(kwargs)
        with pytest.raises(IntrinsicsError, match=token):
            resolve_intrinsics(cal, 320, 240, allow_fallback=False, **call)


def test_phone_replay_pipeline_profile_scale_status_and_outputs(tmp_path):
    video = tmp_path / "replay.mp4"
    _make_video(video)
    profile_path = tmp_path / "phone.yaml"
    scale_path = tmp_path / "scale.yaml"
    save_profile(profile_path, _profile())
    scale_profile = _fake_scale_profile()
    save_scale_profile(scale_path, scale_profile)
    out_dir = tmp_path / "out"
    result, frame_rows, object_rows = phone.run_pipeline(
        video, _mini_config(), device="CPU", detector_device="CPU",
        profile_path=profile_path, scale_profile_path=scale_path, max_frames=3,
        device_id="iphone15pro-test", lens="wide-1x", zoom=1.0,
        orientation="landscape_right", transport="replay", out_dir=out_dir,
        depth_factory=lambda: _FakeDepth(value=1.5), detector_factory=_FakeDetector)
    assert result["pipeline"] == "phone_rgb_only"
    assert result["replay_fixture"] is True
    assert result["reference_depth_used_in_runtime"] is False
    assert result["external_depth_sensor_used"] is False
    assert result["profile_compatible"] is True
    assert result["intrinsics"]["calibrated"] is True
    assert result["frames"]["processed"] == 3
    assert len(frame_rows) == 3 and len(object_rows) == 3
    row = object_rows[0]
    assert float(row["z_m"]) == pytest.approx(1.5 * scale_profile.scale + scale_profile.shift_m)
    assert row["status"] == "VALIDATED"
    assert row["unit"] == "m"
    assert row["source"] == "rgb_monocular_depth"
    assert row["model_hash"] == "a" * 64
    assert (out_dir / "per_frame.csv").is_file()
    assert (out_dir / "per_object.csv").is_file()
    assert (out_dir / "pipeline_summary.json").is_file()
    with (out_dir / "per_object.csv").open(newline="", encoding="utf-8-sig") as stream:
        saved = list(csv.DictReader(stream))
    assert saved[0]["status"] == "VALIDATED"


def test_phone_pipeline_profile_mismatch_uses_estimated_fallback(tmp_path):
    video = tmp_path / "replay.mp4"
    _make_video(video)
    profile_path = tmp_path / "phone.yaml"
    save_profile(profile_path, _profile())
    result, frame_rows, object_rows = phone.run_pipeline(
        video, _mini_config(), device="CPU", detector_device="CPU",
        profile_path=profile_path, max_frames=2,
        device_id="iphone15pro-test", lens="ultrawide-wrong",
        orientation="landscape_right", transport="replay",
        depth_factory=lambda: _FakeDepth(value=2.0), detector_factory=_FakeDetector)
    assert result["profile_compatible"] is False
    assert "profile mismatch" in result["profile_reason"]
    assert result["intrinsics"]["calibrated"] is False
    assert frame_rows[0]["intrinsics_origin"] == "fallback"
    assert object_rows[0]["status"] == "ESTIMATED"
    assert object_rows[0]["reason"]


def test_phone_pipeline_demo_outputs_and_extrapolation_status(tmp_path):
    video = tmp_path / "replay.mp4"
    _make_video(video, frames=3)
    profile_path = tmp_path / "phone.yaml"
    scale_path = tmp_path / "scale.yaml"
    save_profile(profile_path, _profile(valid_working_range_m=(0.5, 1.0)))
    save_scale_profile(scale_path, _fake_scale_profile())
    demo_dir = tmp_path / "demo"
    result, _, object_rows = phone.run_pipeline(
        video, _mini_config(), device="CPU", detector_device="CPU",
        profile_path=profile_path, scale_profile_path=scale_path, max_frames=2,
        device_id="iphone15pro-test", lens="wide-1x", transport="replay",
        demo_dir=demo_dir, demo_fps=5.0,
        depth_factory=lambda: _FakeDepth(value=1.5), detector_factory=_FakeDetector)
    # 1.5 * scale (>=1.2) is above the 0.5-1.0 usable range → ESTIMATED extrapolation
    assert object_rows[0]["status"] == "ESTIMATED"
    assert "extrapolation" in object_rows[0]["reason"]
    assert (demo_dir / "phone_rgb_only_demo.mp4").is_file()
    assert (demo_dir / "phone_rgb_only_screenshot.png").is_file()
    assert (demo_dir / "phone_rgb_only_preview.gif").is_file()
    cap = cv2.VideoCapture(str(demo_dir / "phone_rgb_only_demo.mp4"))
    decoded = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1
    cap.release()
    assert decoded == 2
    assert result["phone_recorded"] is False


def test_phone_reference_capture_workflow_writes_trials_and_scale_observations(tmp_path):
    video = tmp_path / "replay.mp4"
    _make_video(video, frames=4)
    out = tmp_path / "capture"
    session, trials, raw = capture.run_capture(
        video, _mini_config(), device="CPU", detector_device="none",
        profile_path=None, trials=[
            {"reference_m": 1.0, "split": "train"},
            {"reference_m": 1.5, "split": "validation"},
        ], frames_per_trial=2, session_id="replay-test", out_dir=out,
        non_interactive=True, device_id="iphone15pro-test", lens="wide-1x",
        transport="replay", depth_factory=lambda: _FakeDepth(value=1.5))
    assert session["replay_fixture"] is True
    assert session["reference_depth_used_in_runtime"] is False
    assert session["phone_physical_status"] == "UNVERIFIED"
    assert len(trials) == 2 and all(row["status"] == "ESTIMATED" for row in trials)
    assert all(row["measurement_type"] == "axial_z" for row in trials)
    assert all(float(row["estimated_z_median_m"]) == pytest.approx(1.5) for row in trials)
    assert all(row["frames_captured"] == 2 and row["valid_frames"] == 2 for row in trials)
    assert len(raw) == 4
    with (out / "scale_observations.csv").open(newline="", encoding="utf-8-sig") as stream:
        observations = list(csv.DictReader(stream))
    assert [row["split"] for row in observations] == ["train", "validation"]
    assert [float(row["reference_m"]) for row in observations] == [1.0, 1.5]
    assert (out / "session.json").is_file()
    assert (out / "trials_summary.csv").is_file()
    assert (out / "raw_frames.csv").is_file()


def test_rgb_only_contract_sources_and_config():
    config = yaml.safe_load((ROOT / "config/default_config.yaml").read_text(encoding="utf-8"))
    assert config["mode"] == "rgb_only"
    assert config["fusion"]["enabled"] is False
    assert config["serial"]["enabled"] is False
    forbidden = ("sceneDepth", "smoothedSceneDepth", "LiDARDepthProvider", "AVDepthData",
                 "AVCaptureDepthDataOutput", "confidenceMap", ".lidar", "LiDAR")
    for root in (ROOT / "OVM3DApp/Sources", ROOT / "Sources/OVM3DCore"):
        for path in root.rglob("*.swift"):
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, f"{path.relative_to(ROOT)} contains {token}"
    pipeline = (ROOT / "OVM3DApp/Sources/Camera/MeasurementPipeline.swift").read_text(
        encoding="utf-8")
    assert "depthSource = .monocular" in pipeline
    assert "CoreMLDepthProvider" in pipeline
    intrinsics_helper = (ROOT / "OVM3DApp/Sources/Camera/RGBIntrinsicDelivery.swift").read_text(
        encoding="utf-8")
    assert "isCameraIntrinsicMatrixDeliverySupported" in intrinsics_helper
    assert "isCameraIntrinsicMatrixDeliveryEnabled" in intrinsics_helper
    desktop_forbidden = ("src.sensor", "SerialReader", "ToFFusion", "esp32_tof",
                         "sceneDepth", "AVDepthData", "LiDAR")
    for folder in ("src/ui", "src/models", "src/media", "src/geometry", "src/calibration"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for token in desktop_forbidden:
                assert token not in text, f"{path.relative_to(ROOT)} contains {token}"
    app_head = "\n".join((ROOT / "src/app.py").read_text(encoding="utf-8").splitlines()[:40])
    assert "src.sensor" not in app_head
    assert "esp32_tof" not in app_head
