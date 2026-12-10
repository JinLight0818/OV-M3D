"""Snapshot/JSON/CSV-ийн atomic байдал, schema, MP4, queue drop тестүүд."""

import csv
import json
import threading
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt

from src.media.exporter import (
    VideoRecorder,
    build_snapshot_record,
    even_size,
    fit_frame,
    measurement_rows,
    save_csv,
    save_snapshot,
)
from src.ui.worker import WriterWorker


def sample_record():
    return build_snapshot_record(
        source="data/sample.png", mode="mono", frame_index=7,
        objects=[{
            "track_id": 1, "label": "аяга", "confidence": 0.9,
            "box": [10, 10, 50, 50], "xyz_m": [0.1, 0.2, 1.5],
            "distance_m": 1.52, "width_cm": 10.0, "height_cm": 8.0,
        }],
        pairs=[{"ids": [1, 2], "distance_m": 0.6}],
        ruler_measurements=[{
            "frame_index": 7,
            "a": {"u": 50, "v": 60, "side": "rgb"},
            "b": {"u": 120, "v": 60, "side": "depth"},
            "distance_m": 0.8,
            "delta_x_m": 0.7, "delta_y_m": 0.0, "delta_z_m": 0.2,
        }],
        intrinsics={"fx": 600, "fy": 600, "cx": 160, "cy": 120},
        image_size=(320, 240), prompts=("cup", "phone"),
        depth_device="GPU", detector_device="CPU", depth_frame_index=6,
        calibrated=True, depth_every_n_frames=2,
        timestamp_utc="2026-12-04T00:00:00+00:00",
    )


def test_snapshot_record_is_backward_compatible():
    record = sample_record()
    assert record["schema_version"] == 1
    for key in ("objects", "pairs", "intrinsics", "mode", "image_size",
                "prompts", "depth_device", "detector_device", "frame_index",
                "calibrated", "sensor", "tof_seq", "tof_age_ms", "tof_status",
                "depth_every_n_frames", "scale", "shift_m"):
        assert key in record
    assert record["intrinsics"] == {"fx": 600.0, "fy": 600.0, "cx": 160.0, "cy": 120.0}
    assert record["image_size"] == [320, 240]
    assert record["ruler_measurements"][0]["a"]["side"] == "rgb"
    assert record["ruler_measurements"][0]["distance_m"] == 0.8


def test_snapshot_is_atomic_and_json_round_trips(tmp_path):
    image = np.full((48, 64, 3), 77, np.uint8)
    record = sample_record()
    png, payload = save_snapshot(tmp_path, image, record, stem="snap")
    assert png.is_file() and payload.is_file()
    assert not list(tmp_path.glob("*.tmp*"))
    assert cv2.imread(str(png)).shape == (48, 64, 3)
    loaded = json.loads(payload.read_text(encoding="utf-8"))
    assert loaded["objects"][0]["label"] == "аяга"
    assert loaded["schema_version"] == 1
    with pytest.raises(OSError):
        save_snapshot(tmp_path, None, record)


def test_csv_is_utf8_bom_and_contains_all_measurement_kinds(tmp_path):
    path = tmp_path / "metrics.csv"
    save_csv(path, sample_record())
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert not list(tmp_path.glob("*.tmp"))
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["kind"] for row in rows} == {"object", "pair", "ruler"}
    assert any(row["label"] == "аяга" for row in rows)
    assert any(row["a_side"] == "rgb" and row["b_side"] == "depth" for row in rows)
    assert measurement_rows(sample_record())[1]["pair_ids"] == "1-2"


def test_video_recorder_locks_even_size_and_letterboxes(tmp_path):
    path = tmp_path / "clip.mp4"
    recorder = VideoRecorder(path, 65, 47, fps=12)
    try:
        assert (recorder.width, recorder.height) == (64, 46)
        recorder.start()
        assert recorder.submit(np.zeros((70, 100, 3), np.uint8))
        assert recorder.submit(np.zeros((47, 65, 3), np.uint8))
        assert recorder.stop() is True
        assert recorder.written == 2
        assert recorder.dropped == 0
    finally:
        recorder.stop()
    assert path.is_file() and path.stat().st_size > 0
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 64
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 46
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    finally:
        capture.release()


def test_even_size_and_fit_frame():
    assert even_size(65, 47) == (64, 46)
    assert even_size(1, 1) == (2, 2)
    fitted = fit_frame(np.zeros((3, 7, 3), np.uint8), 10, 10)
    assert fitted.shape == (10, 10, 3)
    assert np.all(fitted[0, 0] == (18, 18, 18))


class BlockingWriter:
    def __init__(self):
        self.started = threading.Event()
        self.gate = threading.Event()
        self.released = False

    def write(self, frame):
        self.started.set()
        self.gate.wait(2)

    def release(self):
        self.released = True


def test_writer_queue_drops_when_bounded_queue_is_full():
    writer = BlockingWriter()
    worker = WriterWorker(writer, max_queue=1)
    worker.start()
    try:
        assert worker.submit("first") is True
        assert writer.started.wait(2)
        for index in range(8):
            worker.submit(f"extra-{index}")
        assert worker.dropped >= 1
        writer.gate.set()
        assert worker.stop() is True
    finally:
        writer.gate.set()
        worker.stop()
    assert writer.released is True


def test_export_worker_is_off_gui_thread_and_reports_result():
    from src.ui.worker import ExportWorker

    result = []
    started = threading.Event()

    def task():
        started.set()
        return "done"

    worker = ExportWorker(task)
    worker.completed.connect(lambda value: result.append(value),
                             Qt.ConnectionType.DirectConnection)
    worker.start()
    try:
        assert started.wait(2)
        deadline = time.monotonic() + 2
        while not result and time.monotonic() < deadline:
            time.sleep(0.005)
        assert result == ["done"]
    finally:
        assert worker.stop() is True


def test_snapshot_keeps_additive_predicted_flag():
    record = build_snapshot_record(
        objects=[{
            "track_id": 1, "label": "cup", "confidence": 0.9,
            "box": [1, 2, 3, 4], "xyz_m": [0, 0, 2],
            "distance_m": 2, "width_cm": 4, "height_cm": 5,
            "predicted": True,
        }],
        intrinsics={"fx": 1, "fy": 1, "cx": 0, "cy": 0},
        image_size=(10, 10),
    )
    assert record["objects"][0]["predicted"] is True
    assert record["schema_version"] == 1
