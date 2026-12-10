"""Жин татахгүйгээр кадр алгасалт, ангилал солилт ба төхөөрөмжийн шилжилтийг шалгана."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.models import depth_estimator, detector
from src.models.runtime import Runtime


def test_depth_cache_focal_and_frame_size(monkeypatch):
    runtime = Mock(shape=(1, 3, 28, 42))
    runtime.return_value = np.full((1, 28, 42), 3., dtype=np.float32)
    monkeypatch.setattr(depth_estimator, "Runtime", lambda config: runtime)
    model = depth_estimator.DepthEstimator({
        "backend": "openvino", "input_height": 28, "input_width": 42,
        "train_focal_px": 40, "focal_reference_width": 80, "depth_every_n_frames": 2,
    })
    frame = np.zeros((30, 80, 3), np.uint8)
    first = model.estimate(frame, 0, fx=60)
    assert first.shape == (30, 80)
    np.testing.assert_allclose(first, 4.5)
    assert model.estimate(frame, 1, 60) is first
    raw = model.estimate_raw(frame, 1)
    assert model.last_frame_index == 0
    np.testing.assert_allclose(raw, 3.0)
    np.testing.assert_allclose(model.estimate(frame, 1, fx=80), 6.0)
    assert model.estimate_raw(frame, 1) is raw
    assert runtime.call_count == 1
    second = model.estimate(frame, 2, 60)
    assert second is not first and model.last_frame_index == 2
    half_frame = frame[::2, ::2]
    third = model.estimate(half_frame, 3, 30)
    assert third.shape == (15, 40)
    np.testing.assert_allclose(third, 4.5)
    assert runtime.call_count == 3


def test_depth_scale_and_reset(monkeypatch):
    runtime = Mock(shape=(1, 3, 28, 42))
    runtime.return_value = np.full((1, 28, 42), 3., dtype=np.float32)
    monkeypatch.setattr(depth_estimator, "Runtime", lambda config: runtime)
    model = depth_estimator.DepthEstimator({
        "backend": "openvino", "input_height": 28, "input_width": 42,
        "depth_scale": 2.0, "depth_every_n_frames": 2,
    })
    frame = np.zeros((30, 80, 3), np.uint8)
    first = model.estimate(frame, 0, fx=60)
    np.testing.assert_allclose(first, 6.0)
    assert model.estimate(frame, 0, fx=60) is first
    model.reset()
    second = model.estimate(frame, 0, fx=60)
    assert second is not first
    np.testing.assert_allclose(second, 6.0)
    assert runtime.call_count == 2
    for scale in (0, -1, float("nan"), "x"):
        with pytest.raises(ValueError):
            depth_estimator.DepthEstimator({
                "backend": "openvino", "input_height": 28, "input_width": 42,
                "depth_scale": scale,
            })


def test_auto_device_reports_execution_device(monkeypatch, tmp_path):
    image = np.ones((1, 3, 28, 42), np.float32)
    compiled = Mock()
    request = compiled.create_infer_request.return_value
    request.get_output_tensor.return_value.data = image[:, 0]
    compiled.input.return_value.shape = image.shape
    compiled.get_property.return_value = ["GPU.0"]
    attempted = []

    def compile_model(model, device, options):
        attempted.append(device)
        return compiled

    core = Mock(compile_model=compile_model)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=lambda: core))
    path = tmp_path / "depth.xml"
    path.touch()
    runtime = Runtime({"backend": "openvino", "device": "AUTO", "ir_path": path})
    assert attempted == ["AUTO"]
    assert runtime.device == "GPU.0"
    np.testing.assert_array_equal(runtime(image), image[:, 0])


def test_auto_compile_failure_falls_back_to_cpu(monkeypatch, tmp_path):
    image = np.ones((1, 3, 28, 42), np.float32)
    compiled = Mock()
    request = compiled.create_infer_request.return_value
    request.get_output_tensor.return_value.data = image[:, 0]
    compiled.input.return_value.shape = image.shape
    attempted = []

    def compile_model(model, device, options):
        attempted.append(device)
        if device == "AUTO":
            raise RuntimeError("AUTO боломжгүй.")
        return compiled

    core = Mock(compile_model=compile_model)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=lambda: core))
    path = tmp_path / "depth.xml"
    path.touch()
    runtime = Runtime({"backend": "openvino", "device": "AUTO", "ir_path": path})
    assert attempted == ["AUTO", "CPU"]
    assert runtime.device == "CPU"
    np.testing.assert_array_equal(runtime(image), image[:, 0])


@pytest.mark.parametrize("failure", ["compile", "infer"])
def test_gpu_fallback(monkeypatch, tmp_path, caplog, failure):
    attempted = []
    image = np.ones((1, 3, 28, 42), np.float32)

    def compile_model(model, device, options):
        attempted.append(device)
        if device == "GPU" and failure == "compile":
            raise RuntimeError("График төхөөрөмжид эрх хүрэхгүй байна.")
        compiled = Mock()
        request = compiled.create_infer_request.return_value
        if device == "GPU":
            request.infer.side_effect = RuntimeError("График төхөөрөмж салсан.")
        request.get_output_tensor.return_value.data = image[:, 0]
        compiled.input.return_value.shape = image.shape
        return compiled

    core = Mock(compile_model=compile_model)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=lambda: core))
    path = tmp_path / "depth.xml"
    path.touch()
    changes = []
    runtime = Runtime({"backend": "openvino", "device": "GPU", "ir_path": path},
                      on_device_changed=changes.append)
    np.testing.assert_array_equal(runtime(image), image[:, 0])
    runtime(image)
    assert attempted == ["GPU", "CPU"]
    assert runtime.device == "CPU"
    assert changes == ["CPU"]
    assert runtime.fallback_reason
    assert ("эрх хүрэхгүй" if failure == "compile" else "төхөөрөмж салсан") in runtime.fallback_reason
    assert ("эрх хүрэхгүй" if failure == "compile" else "төхөөрөмж салсан") in caplog.text


def test_runtime_reuses_core_and_applies_cache_directory(monkeypatch, tmp_path):
    factory = Mock()
    compiled = factory.return_value.compile_model.return_value
    compiled.input.return_value.shape = (1, 3, 28, 42)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=factory))
    model = tmp_path / "model.xml"
    model.touch()
    options = {"backend": "openvino", "ir_path": model, "cache_dir": tmp_path / "cache"}
    depth = Runtime(options)
    detector = Runtime(options)
    assert depth.core is detector.core
    factory.assert_called_once_with()
    assert depth.core.compile_model.call_args.args[2]["CACHE_DIR"] == str(tmp_path / "cache")


@pytest.fixture
def detector_setup(monkeypatch, tmp_path):
    tracker = Mock()
    dynamic = Mock()
    world = Mock(return_value=dynamic)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLOWorld=world))
    monkeypatch.setattr(detector, "ByteTrack", lambda **_kwargs: tracker)

    path = tmp_path / "detector.xml"
    path.with_suffix(".labels.json").write_text('["cup", "phone"]', encoding="utf-8")
    runtime = Mock(shape=(1, 3, 64, 64))
    monkeypatch.setattr(detector, "Runtime", lambda config: runtime)
    config = {
        "backend": "openvino", "device": "CPU", "ir_path": path, "weights": "test.pt",
        "image_size": 64, "prompts": ["cup", "phone"],
    }
    return config, runtime, tracker, dynamic, world


def test_vocabulary_cache(detector_setup):
    config, _, tracker, dynamic, world = detector_setup
    model = detector.Detector(config)
    model.set_prompts(["phone", "phone", " "])
    assert model.prompts == ("phone",)
    world.assert_not_called()
    model.set_prompts(["pear"])
    model.set_prompts([" pear "])
    model.set_prompts(["cup"])
    model.set_prompts(["pear"])
    dynamic.set_classes.assert_called_once_with(["pear"])
    world.assert_called_once()
    assert tracker.reset.call_count == 5
    assert not model.use_fixed


def test_detector_shape_empty_and_subset(detector_setup):
    config, runtime, tracker, _, _ = detector_setup
    model = detector.Detector(config)
    frame = np.zeros((32, 64, 3), np.uint8)
    tracker.update.return_value = []
    runtime.return_value = np.zeros((1, 6, 20), dtype=np.float32)
    assert model.detect(frame) == []
    assert tracker.update.call_args.args[0].shape == (0, 6)

    model.set_prompts(["phone"])
    runtime.return_value[0, :, 5] = [32, 32, 16, 12, 0.95, 0.85]
    tracker.update.side_effect = lambda boxes: [[*boxes[0, :4], 7, *boxes[0, 4:]]]
    tracks = model.detect(frame)
    assert len(tracks) == 1
    assert tracks[0].box == (24, 10, 40, 22)
    assert tracks[0].label == "phone"
    assert tracks[0].confidence == pytest.approx(0.85)
    assert tracks[0].track_id == 7

    runtime.shape = (1, 3, 128, 128)
    resized = detector.Detector(config)
    assert resized.input_size == 128


def test_detector_device_label(detector_setup):
    config, _, _, _, _ = detector_setup
    model = detector.Detector(config)
    assert model.device_label == "CPU (OpenVINO)"
    model.backend = "onnx"
    assert model.device_label == "CPU (ONNX)"
    model.backend = "pytorch"
    assert model.device_label == "CPU (PyTorch)"


def test_untracked_detect_and_reset(detector_setup):
    config, runtime, tracker, _, _ = detector_setup
    model = detector.Detector(config)
    frame = np.zeros((32, 64, 3), np.uint8)
    runtime.return_value = np.zeros((1, 6, 20), dtype=np.float32)
    runtime.return_value[0, :, 5] = [32, 32, 16, 12, 0.95, 0.85]
    tracks = model.detect(frame, track=False)
    assert tracker.update.call_count == 0
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].label == "cup"
    assert tracks[0].box == (24, 10, 40, 22)
    assert tracks[0].confidence == pytest.approx(0.95)
    calls = tracker.reset.call_count
    model.reset()
    assert tracker.reset.call_count == calls + 1


def test_detector_downscale_preserves_original_box_and_validates(detector_setup):
    config, runtime, _tracker, _, _ = detector_setup
    model = detector.Detector(config)
    model.set_downscale(0.5)
    frame = np.zeros((32, 64, 3), np.uint8)
    runtime.return_value = np.zeros((1, 6, 20), dtype=np.float32)
    runtime.return_value[0, :, 5] = [32, 32, 16, 12, 0.95, 0.85]
    tracks = model.detect(frame, track=False)
    assert len(tracks) == 1
    assert tracks[0].box == (24, 10, 40, 22)
    for value in (0, 0.1, 1.1, "x"):
        with pytest.raises(ValueError):
            model.set_downscale(value)


def test_detector_downscale_maps_letterboxed_box_exactly(detector_setup):
    config, runtime, _tracker, _, _ = detector_setup
    model = detector.Detector(config)
    model.set_downscale(0.5)
    # Source 100x80 -> downscaled 50x40 -> letterboxed to 64x64 with top=6.
    # The fake network box is centred at (32, 32) in the 64x64 tensor.
    frame = np.zeros((80, 100, 3), np.uint8)
    runtime.return_value = np.zeros((1, 6, 20), dtype=np.float32)
    runtime.return_value[0, :, 5] = [32, 32, 16, 12, 0.95, 0.85]
    tracks = model.detect(frame, track=False)
    assert len(tracks) == 1
    assert tracks[0].box == pytest.approx((37.5, 31.372549, 62.5, 50.196078))


def test_depth_frame_interval_setter(monkeypatch):
    runtime = Mock(shape=(1, 3, 28, 42))
    runtime.return_value = np.full((1, 28, 42), 2., dtype=np.float32)
    monkeypatch.setattr(depth_estimator, "Runtime", lambda config: runtime)
    model = depth_estimator.DepthEstimator({
        "backend": "openvino", "input_height": 28, "input_width": 42,
        "depth_every_n_frames": 2,
    })
    frame = np.zeros((30, 80, 3), np.uint8)
    first = model.estimate_raw(frame, 0)
    model.set_frame_interval(6)
    assert model.every == 6
    second = model.estimate_raw(frame, 1)
    assert second is not first
    for value in (0, 11, True, "x"):
        with pytest.raises(ValueError):
            model.set_frame_interval(value)


def test_detector_interval_predicts_and_forces_after_reset(monkeypatch, tmp_path):
    path = tmp_path / "detector.xml"
    path.touch()
    path.with_suffix(".labels.json").write_text('["cup", "phone"]', encoding="utf-8")
    runtime = Mock(shape=(1, 3, 64, 64))
    runtime.return_value = np.array(
        [[[32.0], [32.0], [16.0], [12.0],  [0.95], [0.95]]], dtype=np.float32
    )
    monkeypatch.setattr(detector, "Runtime", lambda config: runtime)
    model = detector.Detector({
        "backend": "openvino", "ir_path": path, "prompts": ["cup"],
        "detector_every_n_frames": 2, "max_predict_frames": 6,
    })
    frame = np.zeros((32, 64, 3), np.uint8)
    first = model.detect(frame)
    skipped = model.detect(frame)
    second = model.detect(frame)
    assert runtime.call_count == 2
    assert first and not first[0].predicted
    assert skipped and skipped[0].predicted
    assert second and not second[0].predicted
    assert {item.track_id for item in (first[0], skipped[0], second[0])} == {1}
    assert model.last_ran_detection is True

    model.reset()
    forced = model.detect(frame)
    assert runtime.call_count == 3
    assert forced and not forced[0].predicted
    assert model.detect(frame)[0].predicted is True
    model.set_prompts(["phone"])
    after_prompt = model.detect(frame)
    assert runtime.call_count == 4
    assert after_prompt and not after_prompt[0].predicted


def test_detector_rejects_non_square_ir_input(monkeypatch, tmp_path):
    path = tmp_path / "detector.xml"
    path.touch()
    path.with_suffix(".labels.json").write_text('["cup"]', encoding="utf-8")
    runtime = Mock(shape=(1, 3, 64, 32))
    monkeypatch.setattr(detector, "Runtime", lambda config: runtime)
    with pytest.raises(ValueError, match="квадрат"):
        detector.Detector({
            "backend": "openvino", "ir_path": path, "prompts": ["cup"],
        })


def test_detector_falls_back_when_gpu_output_is_not_finite(monkeypatch, tmp_path):
    class NaNThenFinite:
        shape = (1, 3, 64, 64)
        device = "GPU"
        fallback_reason = ""

        def __init__(self):
            self.calls = 0

        def __call__(self, _tensor):
            self.calls += 1
            if self.calls == 1:
                return np.full((1, 6, 1), np.nan, dtype=np.float32)
            return np.array(
                [[[32.0], [32.0], [16.0], [12.0], [0.95], [0.85]]],
                dtype=np.float32,
            )

        def switch_to_cpu(self, reason):
            self.device = "CPU"
            self.fallback_reason = str(reason)

    runtime = NaNThenFinite()
    path = tmp_path / "detector.xml"
    path.touch()
    path.with_suffix(".labels.json").write_text('["cup", "phone"]', encoding="utf-8")
    monkeypatch.setattr(detector, "Runtime", lambda _config: runtime)
    model = detector.Detector({
        "backend": "openvino", "device": "GPU", "ir_path": path,
        "prompts": ["cup"],
    })
    detections = model.detect(np.zeros((32, 64, 3), np.uint8), track=False)
    assert detections and detections[0].label == "cup"
    assert runtime.calls == 2
    assert model.device_label == "CPU (OpenVINO)"
    assert "NaN" in model.fallback_reason


def test_runtime_precision_hint_is_applied_only_on_gpu(monkeypatch, tmp_path):
    factory = Mock()
    compiled = factory.return_value.compile_model.return_value
    compiled.input.return_value.shape = (1, 3, 28, 42)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=factory))
    model_path = tmp_path / "model.xml"
    model_path.touch()

    Runtime({
        "backend": "openvino", "device": "GPU", "ir_path": model_path,
        "precision": "f32",
    })
    options = factory.return_value.compile_model.call_args.args[2]
    assert options["INFERENCE_PRECISION_HINT"] == "f32"

    Runtime({
        "backend": "openvino", "device": "CPU", "ir_path": model_path,
        "precision": "f32",
    })
    options = factory.return_value.compile_model.call_args.args[2]
    assert "INFERENCE_PRECISION_HINT" not in options

    with pytest.raises(ValueError):
        Runtime({
            "backend": "openvino", "device": "GPU", "ir_path": model_path,
            "precision": "int8",
        })
