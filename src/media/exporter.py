"""Агшин, хэмжилт, CSV/JSON ба MP4 бичлэгийг атомикаар хадгална."""

import csv
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

SCHEMA_VERSION = 1
APP_VERSION = "0.1.0"

CSV_COLUMNS = (
    "kind", "timestamp_utc", "source", "frame_index", "mode",
    "track_id", "pair_ids", "label", "confidence",
    "x_m", "y_m", "z_m", "distance_m", "width_cm", "height_cm",
    "a_u", "a_v", "b_u", "b_v", "a_side", "b_side",
    "delta_x_m", "delta_y_m", "delta_z_m",
    "depth_device", "detector_device", "prompts",
    "unit", "status", "reason", "uncertainty_m", "valid", "predicted",
    "calibration_id", "profile_id", "detector_frame_index", "depth_age_frames",
    "sensor_age_ms", "source_id", "session_id",
)


def _sanitize(value):
    """NaN/Inf-ийг JSON-д null болгож, numpy төрлийг энгийн төрөл болгоно."""
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_sanitize(item) for item in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


class ExportError(OSError):
    """Хадгалах файл эсвэл видео бичигчийн алдаа."""


class VideoExportError(ExportError):
    """MP4 бичигч нээгдэхгүй эсвэл бичих боломжгүй."""


def _intrinsics_dict(intrinsics):
    if intrinsics is None:
        return None
    if isinstance(intrinsics, Mapping):
        return {key: float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")
                if key in intrinsics}
    return {
        "fx": float(intrinsics.fx), "fy": float(intrinsics.fy),
        "cx": float(intrinsics.cx), "cy": float(intrinsics.cy),
    }


def _ruler_dict(item):
    if isinstance(item, Mapping):
        return _sanitize(dict(item))
    pair = item.pair
    a, b = item.a, item.b
    return _sanitize({
        "frame_index": int(item.frame_index),
        "a": {"u": float(a.u), "v": float(a.v), "side": str(a.side)},
        "b": {"u": float(b.u), "v": float(b.v), "side": str(b.side)},
        "distance_m": float(pair.distance_m),
        "delta_x_m": float(pair.delta_x_m),
        "delta_y_m": float(pair.delta_y_m),
        "delta_z_m": float(pair.delta_z_m),
        "distance_uncertainty_m": getattr(pair, "distance_uncertainty_m", None),
        "status": getattr(pair, "status", ""),
        "reason": getattr(pair, "reason", ""),
    })


def build_snapshot_record(*, source="", mode="mono", frame_index=0,
                          objects=(), pairs=(), ruler_measurements=(),
                          intrinsics=None, image_size=(0, 0), prompts=(),
                          depth_device="CPU", detector_device="CPU",
                          depth_frame_index=None, calibrated=False,
                          sensor=None, tof_seq=None, tof_age_ms=None,
                          tof_status=None, depth_every_n_frames=2,
                          scale=1.0, shift_m=0.0, timestamp_utc=None,
                          source_id="", session_id="", detector_frame_index=None,
                          calibration_id="", profile_id="", model_hashes=None,
                          depth_age_frames=None, measurement_status="",
                          unit="m", app_version=APP_VERSION):
    """`experiments/collect_dataset.py`-той нийцэх snapshot JSON үүсгэнэ."""
    width, height = image_size
    return _sanitize({
        "schema_version": SCHEMA_VERSION,
        "app_version": str(app_version),
        "timestamp_utc": timestamp_utc or datetime.now(UTC).isoformat(),
        "source": str(source),
        "source_id": str(source_id),
        "session_id": str(session_id),
        "mode": str(mode),
        "frame_index": int(frame_index),
        "objects": list(objects or ()),
        "pairs": list(pairs or ()),
        "ruler_measurements": [_ruler_dict(item) for item in (ruler_measurements or ())],
        "calibrated": bool(calibrated),
        "calibration_id": str(calibration_id),
        "profile_id": str(profile_id),
        "intrinsics": _intrinsics_dict(intrinsics),
        "image_size": [int(width), int(height)],
        "prompts": [str(word) for word in (prompts or ())],
        "depth_device": str(depth_device),
        "detector_device": str(detector_device),
        "depth_frame_index": None if depth_frame_index is None else int(depth_frame_index),
        "detector_frame_index": (None if detector_frame_index is None
                                 else int(detector_frame_index)),
        "depth_age_frames": (None if depth_age_frames is None
                             else int(depth_age_frames)),
        "sensor": sensor,
        "tof_seq": tof_seq,
        "tof_age_ms": tof_age_ms,
        "tof_status": tof_status,
        "depth_every_n_frames": int(depth_every_n_frames),
        "scale": float(scale),
        "shift_m": float(shift_m),
        "unit": str(unit),
        "measurement_status": str(measurement_status),
        "model_hashes": dict(model_hashes or {}),
    })


def _json_text(data):
    return json.dumps(_sanitize(data), ensure_ascii=False, indent=2, allow_nan=False)


def save_snapshot(directory, image, record, stem=None):
    """PNG + JSON-г түр файлаар бичээд атомикаар солино."""
    if image is None:
        raise ExportError("Хадгалах кадр байхгүй байна.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = Path(stem).stem if stem else (
        datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:12])
    base = directory / name
    png_path = base.with_suffix(".png")
    json_path = base.with_suffix(".json")
    png_tmp = base.with_name(base.name + ".tmp.png")
    json_tmp = base.with_name(base.name + ".tmp.json")
    try:
        if not cv2.imwrite(str(png_tmp), image):
            raise ExportError("Агшны PNG файл бичигдсэнгүй.")
        json_tmp.write_text(_json_text(record), encoding="utf-8")
        png_tmp.replace(png_path)
        json_tmp.replace(json_path)
    except Exception:
        for path in (png_tmp, json_tmp, png_path, json_path):
            path.unlink(missing_ok=True)
        raise
    return png_path, json_path


def save_json(path, data):
    """JSON-г атомикаар хадгална."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    try:
        pending.write_text(_json_text(data), encoding="utf-8")
        pending.replace(path)
    except Exception:
        pending.unlink(missing_ok=True)
        raise
    return path


def _csv_value(value):
    """CSV-д invalid утгыг хоосон нүд болгож, тоог бүрэн нарийвчлалтай бичнэ."""
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return "" if not math.isfinite(number) else number
    return value


def _base_row(record):
    prompts = record.get("prompts") or ()
    return {
        "timestamp_utc": record.get("timestamp_utc", ""),
        "source": record.get("source", ""),
        "frame_index": record.get("frame_index", ""),
        "mode": record.get("mode", ""),
        "depth_device": record.get("depth_device", ""),
        "detector_device": record.get("detector_device", ""),
        "prompts": ", ".join(str(word) for word in prompts),
        "unit": record.get("unit", "m"),
        "calibration_id": record.get("calibration_id", ""),
        "profile_id": record.get("profile_id", ""),
        "detector_frame_index": record.get("detector_frame_index", ""),
        "depth_age_frames": record.get("depth_age_frames", ""),
        "sensor_age_ms": record.get("tof_age_ms", ""),
        "source_id": record.get("source_id", ""),
        "session_id": record.get("session_id", ""),
    }


def measurement_rows(record):
    """Snapshot-ийн object/pair/ruler хэмжилтийг CSV мөрүүд болгоно."""
    base = _base_row(record)
    rows = []
    for obj in record.get("objects") or ():
        xyz = obj.get("xyz_m") or [None, None, None]
        row = dict(base)
        row.update({
            "kind": "object", "track_id": obj.get("track_id"),
            "label": obj.get("label"), "confidence": obj.get("confidence"),
            "x_m": xyz[0] if len(xyz) > 0 else None,
            "y_m": xyz[1] if len(xyz) > 1 else None,
            "z_m": xyz[2] if len(xyz) > 2 else None,
            "distance_m": obj.get("distance_m"),
            "width_cm": obj.get("width_cm"), "height_cm": obj.get("height_cm"),
            "status": obj.get("status", ""), "reason": obj.get("reason", ""),
            "uncertainty_m": obj.get("uncertainty_m"),
            "valid": obj.get("valid", ""),
            "predicted": bool(obj.get("predicted", False)),
        })
        rows.append({key: _csv_value(value) for key, value in row.items()})
    for pair in record.get("pairs") or ():
        row = dict(base)
        row.update({
            "kind": "pair", "pair_ids": "-".join(str(i) for i in pair.get("ids", ())),
            "distance_m": pair.get("distance_m"),
            "status": pair.get("status", ""), "reason": pair.get("reason", ""),
            "uncertainty_m": pair.get("uncertainty_m"),
            "valid": pair.get("valid", ""),
        })
        rows.append({key: _csv_value(value) for key, value in row.items()})
    for item in record.get("ruler_measurements") or ():
        a = item.get("a", {})
        b = item.get("b", {})
        row = dict(base)
        row.update({
            "kind": "ruler", "frame_index": item.get("frame_index", base["frame_index"]),
            "distance_m": item.get("distance_m"),
            "a_u": a.get("u"), "a_v": a.get("v"), "b_u": b.get("u"), "b_v": b.get("v"),
            "a_side": a.get("side"), "b_side": b.get("side"),
            "delta_x_m": item.get("delta_x_m"), "delta_y_m": item.get("delta_y_m"),
            "delta_z_m": item.get("delta_z_m"),
            "status": item.get("status", ""), "reason": item.get("reason", ""),
            "uncertainty_m": item.get("distance_uncertainty_m"),
        })
        rows.append({key: _csv_value(value) for key, value in row.items()})
    return rows


def save_csv(path, record_or_rows):
    """CSV-г Excel-д ээлтэй utf-8-sig кодчилолоор атомикаар хадгална."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = (measurement_rows(record_or_rows)
            if isinstance(record_or_rows, Mapping) else list(record_or_rows))
    pending = path.with_name(path.name + ".tmp")
    try:
        with pending.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(path)
    except Exception:
        pending.unlink(missing_ok=True)
        raise
    return path


def even_size(width, height):
    """Видео бичигчид зориулж тэгш пикселийн хэмжээ буцаана."""
    width, height = int(width), int(height)
    return max(2, width - width % 2), max(2, height - height % 2)


def fit_frame(frame, width, height):
    """Frame-ийг харьцааг хадгалж, тогтмол тэгш хэмжээнд letterbox хийнэ."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ExportError("Видеоны кадр 3 сувагтай BGR байна.")
    height, width = int(height), int(width)
    if frame.shape[:2] == (height, width):
        return np.ascontiguousarray(frame)
    fh, fw = frame.shape[:2]
    scale = min(width / fw, height / fh)
    nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), (18, 18, 18), dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


class VideoRecorder:
    """Тогтмол тэгш хэмжээтэй MP4; WriterWorker-ээр non-blocking бичнэ."""

    def __init__(self, path, width, height, fps=30.0, *, max_queue=8,
                 writer_factory=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.width, self.height = even_size(width, height)
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            fps = 30.0
        self.fps = fps if np.isfinite(fps) and fps > 0 else 30.0
        factory = writer_factory or cv2.VideoWriter
        writer = factory(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                         self.fps, (self.width, self.height))
        if not writer.isOpened():
            writer.release()
            raise VideoExportError(f"MP4 бичигч нээгдсэнгүй. {path}")
        from src.ui.worker import WriterWorker

        self.worker = WriterWorker(writer, max_queue=max_queue)
        self._recording = False

    @property
    def dropped(self):
        return self.worker.dropped

    @property
    def written(self):
        return self.worker.written

    @property
    def recording(self):
        return self._recording

    def start(self):
        if not self._recording:
            self.worker.start()
            self._recording = True
        return self

    def submit(self, frame):
        if not self._recording:
            return False
        return self.worker.submit(fit_frame(frame, self.width, self.height))

    def stop(self, timeout_ms=1000):
        if not self._recording:
            return True
        self._recording = False
        return self.worker.stop(timeout_ms)
