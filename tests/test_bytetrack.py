import sys
from unittest.mock import Mock

import numpy as np
import pytest

from src.models import detector
from src.models.bytetrack import ByteTrack, _assignment


def test_assignment_preserves_global_cost_with_unassigned_options():
    distances = np.array([[0.05, 0.4, 0.9], [0.15, 0.9, 0.9], [0.9, 0.9, 0.9]])
    assert _assignment(distances, 0.8) == ([(0, 1), (1, 0)], [2], [2])
    assert _assignment(distances[:, :2], 0.8) == ([(0, 1), (1, 0)], [2], [])


def test_bytetrack_recovers_low_score_and_lost_objects_with_same_id():
    tracker = ByteTrack()
    first = np.array([[10, 20, 30, 40, 0.9, 0]], dtype=np.float32)
    weak = first.copy()
    weak[0, 4] = 0.2
    empty = np.empty((0, 6), dtype=np.float32)

    assert tracker.update(first)[0][4] == 1
    assert tracker.update(weak)[0][4] == 1
    assert tracker.update(empty) == []
    assert tracker.update(first)[0][4] == 1

    for _ in range(31):
        assert tracker.update(empty) == []
    assert tracker.update(first) == []  # A new track needs a second observation.
    assert tracker.update(first)[0][4] == 2
    assert ByteTrack().update(first)[0][4] == 1
    tracker.reset()
    assert tracker.update(first)[0][4] == 1


def test_fixed_vocabulary_runs_tracking_without_export_modules(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    path = tmp_path / "detector.xml"
    path.with_suffix(".labels.json").write_text('["cup"]', encoding="utf-8")
    runtime = Mock(shape=(1, 3, 64, 64), return_value=np.array(
        [[[32], [32], [16], [12], [0.95]]], dtype=np.float32,
    ))
    monkeypatch.setattr(detector, "Runtime", lambda config: runtime)
    model = detector.Detector({
        "backend": "openvino", "ir_path": path, "image_size": 64, "prompts": ["cup"],
    })
    image = np.zeros((32, 64, 3), dtype=np.uint8)
    tracks = model.detect(image)
    assert len(tracks) == 1
    assert tracks[0].label == "cup"
    assert tracks[0].box == pytest.approx((24, 10, 40, 22))
    assert model.detect(image)[0].track_id == tracks[0].track_id
    with pytest.raises(RuntimeError, match=r"\[export\]"):
        model.set_prompts(["phone"])
    assert model.prompts == ("cup",)


def test_bytetrack_predicts_constant_velocity_and_respects_age():
    tracker = ByteTrack(max_predict_frames=4)
    for x in (10, 15, 20):
        rows = tracker.update(
            np.array([[x, 20, x + 20, 40, 0.9, 0]], dtype=np.float32)
        )
    assert rows and rows[0][4] == 1
    assert tracker.has_confirmed_tracks
    predicted = tracker.predict(200, 100)
    assert predicted
    assert predicted[0][4] == 1
    assert predicted[0][7] == 1
    first_x = predicted[0][0]
    second = tracker.predict(200, 100)
    assert second[0][7] == 2
    assert second[0][0] > first_x
    tracker.predict(200, 100)
    tracker.predict(200, 100)
    expired = tracker.predict(200, 100)
    assert expired == []
    assert not tracker.has_confirmed_tracks


def test_bytetrack_prediction_drops_out_of_frame_box():
    tracker = ByteTrack(max_predict_frames=6)
    tracker.update(np.array([[10, 10, 40, 40, 0.9, 0]], dtype=np.float32))
    assert tracker.predict(30, 30) == []
