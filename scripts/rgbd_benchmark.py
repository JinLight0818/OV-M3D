#!/usr/bin/env python3
"""TUM RGB-D real-video depth benchmark: baseline, calibration profile, final holdout.

The evaluator uses reference depth only for metrics/calibration fitting. Model
inference receives RGB frames only. See data/benchmark/protocol.json for the
locked split, masks and metric definitions.
"""

import csv
import json
import os
import platform
import sys
import time
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.scale_calibration import (
    ScaleObservation,
    build_profile,
    calibrate_scale,
    load_profile,
    relative_uncertainty,
    save_profile,
)
from src.geometry.spatial_3d import (
    Intrinsics,
    measure_object_detailed,
)
from src.media.media_source import read_image
from src.models.depth_estimator import DepthEstimator
from src.models.detector import Detector

DEPTH_SCALE = 5000.0
VALID_REF_RANGE = (0.3, 5.0)
DEPTH_BINS = ((0.3, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0))
DEFAULT_ASSOCIATION_MAX_DT = 0.02
DEFAULT_STRIDE = 5
TUM_INTRINSICS = {"width": 640, "height": 480, "fx": 517.3, "fy": 516.5,
                  "cx": 318.6, "cy": 255.3}


def _resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def file_sha256(path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_timestamp_file(path):
    """TUM rgb.txt/depth.txt: timestamp filename; comments ignored."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Буруу TUM timestamp мөр: {line}")
        entries.append((float(parts[0]), parts[1]))
    return entries


def associate_timestamps(rgb_entries, depth_entries, max_dt=0.02):
    """Nearest unique timestamp association (RGB timestamp → depth entry)."""
    if max_dt <= 0:
        raise ValueError("max_dt эерэг байна.")
    rgb = sorted(rgb_entries, key=lambda item: item[0])
    depth = sorted(depth_entries, key=lambda item: item[0])
    used = set()
    result = []
    j = 0
    for rgb_ts, rgb_file in rgb:
        while j + 1 < len(depth) and abs(depth[j + 1][0] - rgb_ts) <= abs(depth[j][0] - rgb_ts):
            j += 1
        best_index, best_dt = None, None
        for candidate in range(max(0, j - 2), min(len(depth), j + 3)):
            if candidate in used:
                continue
            dt = abs(depth[candidate][0] - rgb_ts)
            if best_dt is None or dt < best_dt:
                best_index, best_dt = candidate, dt
        if best_index is not None and best_dt <= max_dt:
            used.add(best_index)
            result.append({
                "rgb_timestamp": rgb_ts,
                "depth_timestamp": depth[best_index][0],
                "dt_s": best_dt,
                "rgb_path": rgb_file,
                "depth_path": depth[best_index][1],
            })
    return result


def load_tum_sequence(sequence_root, max_dt=DEFAULT_ASSOCIATION_MAX_DT):
    root = Path(sequence_root)
    rgb_entries = read_timestamp_file(root / "rgb.txt")
    depth_entries = read_timestamp_file(root / "depth.txt")
    pairs = associate_timestamps(rgb_entries, depth_entries, max_dt)
    for pair in pairs:
        if not (root / pair["rgb_path"]).is_file():
            raise ValueError(f"RGB файл байхгүй: {root / pair['rgb_path']}")
        if not (root / pair["depth_path"]).is_file():
            raise ValueError(f"Depth файл байхгүй: {root / pair['depth_path']}")
    return pairs


def select_split(pairs, split, stride=DEFAULT_STRIDE, calibration_fraction=0.7):
    """Contiguous split after every-Nth frame selection; unit-testable."""
    if stride < 1:
        raise ValueError("stride эерэг бүхэл тоо байна.")
    if not pairs:
        raise ValueError("Associated frame байхгүй.")
    selected = pairs[::stride]
    if split == "all":
        return selected
    if split == "holdout":
        return selected
    boundary = int(len(selected) * calibration_fraction)
    if split == "calibration":
        return selected[:boundary]
    if split == "validation":
        return selected[boundary:]
    raise ValueError("split нь calibration, validation, holdout эсвэл all байна.")


def load_reference_depth(path, size=None):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Reference depth уншигдсангүй: {path}")
    if raw.ndim != 2:
        raise ValueError(f"Reference depth нэг сувагтай байх ёстой: {path} {raw.shape}")
    if size is not None and tuple(raw.shape[:2]) != tuple(size):
        raise ValueError(f"Reference depth хэмжээ RGB-тэй таарахгүй: {raw.shape} vs {size}")
    depth = raw.astype(np.float32) / np.float32(DEPTH_SCALE)
    depth[~(np.isfinite(depth) & (depth > 0))] = np.nan
    return depth


def error_summary(errors):
    values = np.asarray(errors, dtype=np.float64)
    if values.size == 0:
        return {"count": 0, "bias_m": None, "mae_m": None, "rmse_m": None,
                "median_abs_m": None, "p95_abs_m": None, "emax_m": None}
    absolute = np.abs(values)
    return {
        "count": int(values.size),
        "bias_m": float(np.mean(values)),
        "mae_m": float(np.mean(absolute)),
        "rmse_m": float(np.sqrt(np.mean(values ** 2))),
        "median_abs_m": float(np.median(absolute)),
        "p95_abs_m": float(np.percentile(absolute, 95)),
        "emax_m": float(np.max(absolute)),
    }


def depth_metrics(predicted, reference, valid_range=VALID_REF_RANGE, bins=DEPTH_BINS):
    """Pixelwise axial-depth metrics with coverage; NaN/Inf/out-of-range masked."""
    pred = np.asarray(predicted, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    if pred.shape != ref.shape:
        raise ValueError(f"Predicted/reference хэлбэр таарахгүй: {pred.shape} vs {ref.shape}")
    if pred.ndim != 2:
        raise ValueError("Depth нь 2 хэмжээст байна.")
    low, high = valid_range
    valid_ref = np.isfinite(ref) & (ref >= low) & (ref <= high)
    valid_pred = np.isfinite(pred) & (pred > 0)
    evaluated = valid_ref & valid_pred
    ref_count = int(np.sum(valid_ref))
    eval_count = int(np.sum(evaluated))
    errors = pred[evaluated].astype(np.float64) - ref[evaluated].astype(np.float64)
    metrics = error_summary(errors)
    metrics.update({
        "reference_valid_pixels": ref_count,
        "evaluated_pixels": eval_count,
        "rejected_prediction_pixels": int(np.sum(valid_ref & ~valid_pred)),
        "coverage": float(eval_count / ref_count) if ref_count else 0.0,
    })
    if eval_count:
        ref_eval = ref[evaluated].astype(np.float64)
        metrics["relative_mae_pct"] = float(np.mean(np.abs(errors) / ref_eval) * 100.0)
    else:
        metrics["relative_mae_pct"] = None
    bins_out = {}
    for bin_low, bin_high in bins:
        bin_mask = evaluated & (ref >= bin_low) & (ref < bin_high)
        bin_ref = valid_ref & (ref >= bin_low) & (ref < bin_high)
        bin_errors = pred[bin_mask].astype(np.float64) - ref[bin_mask].astype(np.float64)
        summary = error_summary(bin_errors)
        summary["reference_valid_pixels"] = int(np.sum(bin_ref))
        summary["coverage"] = (float(bin_errors.size / np.sum(bin_ref))
                               if np.sum(bin_ref) else 0.0)
        summary["range_m"] = [bin_low, bin_high]
        bins_out[f"{bin_low:.1f}-{bin_high:.1f}"] = summary
    metrics["distance_bins"] = bins_out
    return metrics


def environment_report():
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    try:
        report["load_average"] = [float(value) for value in os.getloadavg()]
    except (AttributeError, OSError):
        report["load_average"] = None
    try:
        import openvino as ov

        report["openvino"] = {
            "version": getattr(ov, "__version__", "unknown"),
            "available_devices": list(ov.Core().available_devices),
        }
    except Exception as exc:
        report["openvino"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        import psutil  # optional

        report["ram"] = {"total_gb": round(psutil.virtual_memory().total / 1e9, 2),
                         "available_gb": round(psutil.virtual_memory().available / 1e9, 2)}
    except Exception:
        report["ram"] = None
    return report


def _model_configs(config, device, detector_device, detector_interval=1):
    depth_config = {**config["depth"], "backend": "openvino", "device": device,
                    "depth_scale": 1.0, "depth_every_n_frames": 1}
    depth_config["ir_path"] = str(_resolve(depth_config["ir_path"]))
    if depth_config.get("onnx_path"):
        depth_config["onnx_path"] = str(_resolve(depth_config["onnx_path"]))
    detector_config = None
    if detector_device and str(detector_device).lower() != "none":
        detector_config = {**config["detector"], "backend": "openvino",
                           "device": str(detector_device).upper(),
                           "dynamic_fallback": False,
                           "detector_every_n_frames": int(detector_interval)}
        for key in ("ir_path", "onnx_path", "weights"):
            if detector_config.get(key):
                detector_config[key] = str(_resolve(detector_config[key]))
    return depth_config, detector_config


def _roi_reference_depth(reference, box, fraction=0.38):
    height, width = reference.shape
    x1, y1, x2, y2 = box
    x1, x2 = max(float(x1), 0.0), min(float(x2), width)
    y1, y2 = max(float(y1), 0.0), min(float(y2), height)
    if x2 <= x1 or y2 <= y1:
        return None
    center_u, center_v = (x1 + x2) / 2, (y1 + y2) / 2
    half_u, half_v = (x2 - x1) * fraction / 2, (y2 - y1) * fraction / 2
    x0, x1i = max(0, int(np.floor(center_u - half_u))), min(width, int(np.ceil(center_u + half_u)))
    y0, y1i = max(0, int(np.floor(center_v - half_v))), min(height, int(np.ceil(center_v + half_v)))
    if x1i <= x0 or y1i <= y0:
        return None
    patch = reference[y0:y1i, x0:x1i]
    low, high = VALID_REF_RANGE
    valid = patch[np.isfinite(patch) & (patch >= low) & (patch <= high)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _object_rows(detections, depth_pred, depth_ref, intrinsics, timestamp, frame_index,
                 *, relative_uncertainty_m=0.0, calibrated=False, profile_validated=False):
    rows = []
    for det in detections:
        box = tuple(float(value) for value in det.box)
        detailed = measure_object_detailed(
            depth_pred, box, intrinsics, fraction=0.38, percentile=30,
            calibrated=calibrated, profile_validated=profile_validated,
            relative_uncertainty=relative_uncertainty_m)
        pred_distance = None
        status = "INVALID"
        reason = "ROI хүчингүй"
        uncertainty = None
        if detailed is not None:
            measurement, quality = detailed
            pred_distance = measurement.distance_m
            status = quality.status
            reason = quality.reason
            uncertainty = quality.uncertainty_m
        ref_surface = _roi_reference_depth(depth_ref, box)
        # ROI A/B: median (50th percentile) estimator vs production 30th percentile.
        median_detail = measure_object_detailed(
            depth_pred, box, intrinsics, fraction=0.38, percentile=50,
            relative_uncertainty=relative_uncertainty_m)
        median_distance = None if median_detail is None else median_detail[0].distance_m
        # Reference radial distance at the bbox centre using reference axial depth.
        ref_radial = None
        if ref_surface is not None:
            u = (box[0] + box[2]) / 2
            v = (box[1] + box[3]) / 2
            x = (u - intrinsics.cx) * ref_surface / intrinsics.fx
            y = (v - intrinsics.cy) * ref_surface / intrinsics.fy
            ref_radial = float((x * x + y * y + ref_surface * ref_surface) ** 0.5)
        rows.append({
            "timestamp_s": f"{timestamp:.6f}", "frame_index": frame_index,
            "track_id": int(det.track_id), "label": str(det.label),
            "confidence": f"{float(det.confidence):.6f}",
            "predicted": bool(getattr(det, "predicted", False)),
            "box_x1": box[0], "box_y1": box[1], "box_x2": box[2], "box_y2": box[3],
            "predicted_distance_m": "" if pred_distance is None else f"{pred_distance:.6f}",
            "predicted_p30_distance_m": "" if pred_distance is None else f"{pred_distance:.6f}",
            "predicted_p50_distance_m": ("" if median_distance is None
                                          else f"{median_distance:.6f}"),
            "reference_distance_m": "" if ref_radial is None else f"{ref_radial:.6f}",
            "error_m": ("" if pred_distance is None or ref_radial is None
                        else f"{pred_distance - ref_radial:.6f}"),
            "abs_error_m": ("" if pred_distance is None or ref_radial is None
                            else f"{abs(pred_distance - ref_radial):.6f}"),
            "median50_abs_error_m": ("" if median_distance is None or ref_radial is None
                                     else f"{abs(median_distance - ref_radial):.6f}"),
            "uncertainty_m": "" if uncertainty is None else f"{uncertainty:.6f}",
            "status": status, "reason": reason,
        })
    return rows


def _aggregate_object_rows(rows):
    valid = [row for row in rows if row["abs_error_m"] != ""]
    summary = {
        "detection_rows": len(rows),
        "valid_object_measurements": len(valid),
        "labels": {},
        "tracks": len({row["track_id"] for row in rows}) if rows else 0,
        "note": "TUM has no cup/phone/laptop annotations; this is ROI distance proxy vs Kinect depth, not detection accuracy.",
    }
    for row in rows:
        label = row["label"]
        summary["labels"][label] = summary["labels"].get(label, 0) + 1
    if valid:
        errors = np.asarray([float(row["error_m"]) for row in valid])
        absolute = np.abs(errors)
        summary["error"] = {
            "count": int(errors.size), "bias_m": float(np.mean(errors)),
            "mae_m": float(np.mean(absolute)), "rmse_m": float(np.sqrt(np.mean(errors ** 2))),
            "p95_abs_m": float(np.percentile(absolute, 95)),
            "emax_m": float(np.max(absolute)),
        }
        med50 = [float(row["median50_abs_error_m"]) for row in valid
                 if row["median50_abs_error_m"] != ""]
        if med50:
            summary["median50_estimator"] = {
                "count": len(med50), "mae_m": float(np.mean(med50)),
                "p95_abs_m": float(np.percentile(med50, 95)),
            }
    else:
        summary["error"] = {"count": 0}
    return summary


def _write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        path.write_text("", encoding="utf-8")
        return
    names = list(fieldnames or rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def _percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def run_benchmark(dataset_id, split, config, *, device="GPU", profile_path=None,
                  out_json=None, out_csv=None, out_objects=None, with_detector="none",
                  detector_interval=1, warmup=3, stride=DEFAULT_STRIDE, max_frames=None,
                  manifest_path=ROOT / "data/benchmark/video_manifest.json",
                  protocol_path=ROOT / "data/benchmark/protocol.json",
                  load_profile_override=None):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    entry = next((item for item in manifest["entries"] if item["id"] == dataset_id), None)
    if entry is None:
        raise ValueError(f"Manifest-д {dataset_id} олдсонгүй.")
    if not entry.get("extracted_local"):
        raise ValueError(f"{dataset_id} нь RGB-D sequence биш (NOT_APPLICABLE).")
    sequence_root = _resolve(entry["extracted_local"])
    if not sequence_root.is_dir():
        raise ValueError(f"Sequence байхгүй: {sequence_root}. Manifest-ийн download_instructions-ийг үзнэ үү.")
    pairs = load_tum_sequence(sequence_root)
    selected = select_split(pairs, split, stride=stride)
    if max_frames is not None:
        selected = selected[:max_frames]
    if not selected:
        raise ValueError("Сонгосон frame хоосон байна.")
    depth_config, detector_config = _model_configs(
        config, device, with_detector, detector_interval)
    estimator = DepthEstimator(depth_config)
    profile = load_profile(profile_path) if profile_path else None
    if profile is not None:
        if profile.model_hash and estimator.metadata.get("model_hash") \
                and profile.model_hash != estimator.metadata["model_hash"]:
            raise ValueError("Профайлын model_hash нь ачаалагдсан загвартай таарахгүй.")
        if f"{profile.resolution}" != "640x480":
            raise ValueError("Профайлын resolution нь TUM 640x480-тэй таарахгүй.")
    detector = Detector(detector_config) if detector_config is not None else None
    intrinsics = Intrinsics(TUM_INTRINSICS["fx"], TUM_INTRINSICS["fy"],
                            TUM_INTRINSICS["cx"], TUM_INTRINSICS["cy"])
    # Warmup (not counted in frame metrics)
    first_rgb = read_image(sequence_root / selected[0]["rgb_path"])
    for index in range(max(1, int(warmup))):
        estimator.reset()
        estimator.estimate_raw(first_rgb, index)
        if detector is not None:
            detector.detect(first_rgb, track=False)
    estimator.reset()
    if detector is not None:
        detector.reset()

    frame_rows = []
    object_rows = []
    all_errors = []
    all_ref = []
    latencies = []
    detector_latencies = []
    decode_latencies = []
    processed_start = time.perf_counter()
    for index, pair in enumerate(selected):
        rgb_path = sequence_root / pair["rgb_path"]
        depth_path = sequence_root / pair["depth_path"]
        started = time.perf_counter()
        rgb = read_image(rgb_path)
        decode_latencies.append((time.perf_counter() - started) * 1000.0)
        ref = load_reference_depth(depth_path, size=rgb.shape[:2])
        depth_started = time.perf_counter()
        raw_pred = estimator.estimate_raw(rgb, index)
        latency = (time.perf_counter() - depth_started) * 1000.0
        if estimator.last_frame_index != index:
            raise RuntimeError("Depth estimator frame cache буруу ажиллалаа.")
        latencies.append(latency)
        pred = profile.apply(raw_pred) if profile is not None else raw_pred
        metrics = depth_metrics(pred, ref)
        low, high = VALID_REF_RANGE
        valid_ref = np.isfinite(ref) & (ref >= low) & (ref <= high)
        valid_pred = np.isfinite(pred) & (pred > 0)
        evaluated = valid_ref & valid_pred
        if np.any(evaluated):
            all_errors.append(pred[evaluated].astype(np.float64)
                               - ref[evaluated].astype(np.float64))
            all_ref.append(ref[evaluated].astype(np.float64))
        frame_rows.append({
            "dataset": dataset_id, "split": split, "frame_index": index,
            "rgb_timestamp_s": f"{pair['rgb_timestamp']:.6f}",
            "depth_timestamp_s": f"{pair['depth_timestamp']:.6f}",
            "association_dt_ms": f"{pair['dt_s'] * 1000:.3f}",
            "rgb_file": pair["rgb_path"], "depth_file": pair["depth_path"],
            "reference_valid_pixels": metrics["reference_valid_pixels"],
            "evaluated_pixels": metrics["evaluated_pixels"],
            "coverage": f"{metrics['coverage']:.6f}",
            "bias_m": "" if metrics["bias_m"] is None else f"{metrics['bias_m']:.6f}",
            "mae_m": "" if metrics["mae_m"] is None else f"{metrics['mae_m']:.6f}",
            "rmse_m": "" if metrics["rmse_m"] is None else f"{metrics['rmse_m']:.6f}",
            "median_abs_m": "" if metrics["median_abs_m"] is None else f"{metrics['median_abs_m']:.6f}",
            "p95_abs_m": "" if metrics["p95_abs_m"] is None else f"{metrics['p95_abs_m']:.6f}",
            "emax_m": "" if metrics["emax_m"] is None else f"{metrics['emax_m']:.6f}",
            "depth_latency_ms": f"{latency:.3f}",
            "decode_ms": f"{decode_latencies[-1]:.3f}",
            "depth_device_actual": estimator.device,
            "failure": "no_evaluable_pixels" if metrics["evaluated_pixels"] == 0 else "",
        })
        if detector is not None:
            det_started = time.perf_counter()
            detections = detector.detect(rgb, track=True)
            det_latency = (time.perf_counter() - det_started) * 1000.0
            detector_latencies.append(det_latency)
            object_rows.extend(_object_rows(
                detections, pred, ref, intrinsics, pair["rgb_timestamp"], index,
                relative_uncertainty_m=(relative_uncertainty(profile)
                                        if profile is not None else 0.0)))
    processed_s = max(1e-9, time.perf_counter() - processed_start)
    errors = np.concatenate(all_errors) if all_errors else np.asarray([], dtype=np.float64)
    refs = np.concatenate(all_ref) if all_ref else np.asarray([], dtype=np.float64)
    overall = error_summary(errors)
    overall.update({
        "evaluated_pixels": int(errors.size),
        "coverage": float(errors.size / refs.size) if refs.size else 0.0,
        "relative_mae_pct": (float(np.mean(np.abs(errors) / refs) * 100.0)
                             if errors.size else None),
        "reference_valid_pixels": int(refs.size),
    })
    bins_out = {}
    for bin_low, bin_high in DEPTH_BINS:
        mask = (refs >= bin_low) & (refs < bin_high)
        summary = error_summary(errors[mask])
        summary["range_m"] = [bin_low, bin_high]
        summary["evaluated_pixels"] = int(np.sum(mask))
        bins_out[f"{bin_low:.1f}-{bin_high:.1f}"] = summary
    overall["distance_bins"] = bins_out
    report = {
        "run_id": f"{dataset_id}-{split}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": dataset_id,
        "split": split,
        "protocol_version": protocol["protocol_version"],
        "protocol_locked": protocol["locked"],
        "source": {
            "local_sequence": str(entry["extracted_local"]),
            "archive_sha256": entry["archive_sha256"],
            "url": entry["url"], "license": entry["license"],
        },
        "frame_selection": {
            "associated_pairs_total": len(pairs),
            "associated_rgb_entries": entry.get("rgb_txt_entries"),
            "associated_depth_entries": entry.get("depth_txt_entries"),
            "stride": stride, "selected_frames": len(selected),
            "max_frames": max_frames,
            "association_max_dt_s": DEFAULT_ASSOCIATION_MAX_DT,
            "max_association_dt_ms": max(pair["dt_s"] for pair in selected) * 1000.0,
            "mean_association_dt_ms": float(np.mean([pair["dt_s"] for pair in selected]) * 1000.0),
            "calibration_fraction": 0.7,
            "selected_rgb_timestamps_s": [selected[0]["rgb_timestamp"], selected[-1]["rgb_timestamp"]],
        },
        "preprocessing": {
            "reference_depth_scale": DEPTH_SCALE,
            "reference_valid_range_m": list(VALID_REF_RANGE),
            "depth_output": "DepthEstimator.estimate_raw (letterbox 392x518, resize back to RGB size)",
            "model_input": "RGB only",
            "intrinsics": TUM_INTRINSICS,
            "profile_applied": profile is not None,
        },
        "profile": None if profile is None else {
            "path": str(profile_path), "calibration_id": profile.calibration_id,
            "model": profile.model, "scale": profile.scale, "shift_m": profile.shift_m,
            "validated": profile.validated, "source": profile.source,
            "resolution": profile.resolution, "model_hash": profile.model_hash,
            "usable_range_m": list(profile.usable_range_m),
            "extrapolation": profile.extrapolation,
            "validation": profile.validation,
        },
        "model": estimator.metadata,
        "depth_device_requested": str(device),
        "depth_device_actual": estimator.device,
        "depth_fallback_reason": estimator.fallback_reason,
        "detector": None if detector is None else {
            "requested_device": str(with_detector),
            "actual_device": detector.device_label,
            "fallback_reason": detector.fallback_reason,
            "input_size": detector.input_size,
            "labels": list(detector.prompts),
            "interval": int(detector_interval),
        },
        "metrics": overall,
        "timing": {
            "depth_latency_mean_ms": float(np.mean(latencies)) if latencies else None,
            "depth_latency_p50_ms": _percentile(latencies, 50),
            "depth_latency_p95_ms": _percentile(latencies, 95),
            "detector_latency_mean_ms": (float(np.mean(detector_latencies))
                                         if detector_latencies else None),
            "detector_latency_p50_ms": _percentile(detector_latencies, 50),
            "detector_latency_p95_ms": _percentile(detector_latencies, 95),
            "decode_mean_ms": float(np.mean(decode_latencies)) if decode_latencies else None,
            "processed_seconds": processed_s,
            "processed_fps": len(selected) / processed_s,
            "warmup_frames": int(warmup),
            "repeats": 1,
        },
        "environment": environment_report(),
        "object_metrics": _aggregate_object_rows(object_rows) if detector is not None else None,
        "not_applicable": {
            "detection_precision_recall": "TUM has no cup/phone/laptop annotations",
            "3d_iou_ap": "no 3D box annotations",
            "physical_precision": "no ruler/reference target measurement in this run",
            "trajectory_gt": "not used; TUM groundtruth.txt is camera trajectory, not object distance",
        },
    }
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if out_csv is not None:
        _write_csv(out_csv, frame_rows)
    if out_objects is not None:
        if object_rows:
            _write_csv(out_objects, object_rows)
        else:
            Path(out_objects).parent.mkdir(parents=True, exist_ok=True)
            Path(out_objects).write_text("", encoding="utf-8")
    return report


def fit_profile(dataset_id, config, *, device="GPU", out_profile=None, out_json=None,
                seed=0, pixels_per_frame=400, stride=DEFAULT_STRIDE,
                manifest_path=ROOT / "data/benchmark/video_manifest.json",
                protocol_path=ROOT / "data/benchmark/protocol.json"):
    """Fit scale/affine on calibration split, select on validation split; no holdout."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entry = next(item for item in manifest["entries"] if item["id"] == dataset_id)
    sequence_root = _resolve(entry["extracted_local"])
    if not sequence_root.is_dir():
        raise ValueError(f"Sequence байхгүй: {sequence_root}")
    pairs = load_tum_sequence(sequence_root)
    calibration_frames = select_split(pairs, "calibration", stride=stride)
    validation_frames = select_split(pairs, "validation", stride=stride)
    depth_config, _ = _model_configs(config, device, "none")
    estimator = DepthEstimator(depth_config)
    rng = np.random.default_rng(int(seed))
    observations = []
    per_split = {"train": 0, "validation": 0}
    for split_name, frames in (("train", calibration_frames),
                               ("validation", validation_frames)):
        for index, pair in enumerate(frames):
            rgb = read_image(sequence_root / pair["rgb_path"])
            ref = load_reference_depth(sequence_root / pair["depth_path"], size=rgb.shape[:2])
            estimator.reset()
            raw = estimator.estimate_raw(rgb, index)
            low, high = VALID_REF_RANGE
            mask = (np.isfinite(raw) & (raw > 0) & np.isfinite(ref)
                    & (ref >= low) & (ref <= high))
            ys, xs = np.nonzero(mask)
            if not ys.size:
                continue
            take = min(int(pixels_per_frame), ys.size)
            choice = rng.choice(ys.size, size=take, replace=False)
            pred_values = raw[ys[choice], xs[choice]].astype(np.float64)
            ref_values = ref[ys[choice], xs[choice]].astype(np.float64)
            for pred_value, ref_value in zip(pred_values, ref_values):
                observations.append(ScaleObservation(
                    raw_m=float(pred_value), reference_m=float(ref_value),
                    split=split_name))
            per_split[split_name] += take
    result = calibrate_scale(observations, method="huber", include_affine=True)
    profile = build_profile(
        result, source=dataset_id, lens="tum_freiburg1_rgb", resolution="640x480",
        model_id=estimator.metadata.get("model_id", ""),
        model_hash=estimator.metadata.get("model_hash") or "",
        reference_uncertainty_m=0.0,
        metadata={"fit_script": "scripts/rgbd_benchmark.py",
                  "fit_split": "tum_freiburg1_desk calibration frames",
                  "selection_split": "tum_freiburg1_desk validation frames",
                  "seed": int(seed), "pixels_per_frame": int(pixels_per_frame),
                  "stride": int(stride)})
    summary = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": dataset_id,
        "seed": int(seed), "pixels_per_frame": int(pixels_per_frame), "stride": int(stride),
        "calibration_frames": len(calibration_frames),
        "validation_frames": len(validation_frames),
        "calibration_observations": per_split["train"],
        "validation_observations": per_split["validation"],
        "candidates": {
            name: {"fit": item["fit"].__dict__, "validation": item["validation"].to_dict()}
            for name, item in result.candidates.items()
        },
        "selected": result.fit.__dict__,
        "selected_validation": result.validation.to_dict(),
        "usable_range_m": list(result.usable_range_m),
        "extrapolation": result.extrapolation,
        "validated": result.validated,
        "reason": result.reason,
        "profile": profile.to_dict(),
        "holdout_used": False,
    }
    if out_profile is not None:
        save_profile(out_profile, profile)
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    return summary


def make_plots(benchmark_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(benchmark_dir)
    baseline = json.loads((directory / "baseline_metrics.json").read_text(encoding="utf-8"))
    final = json.loads((directory / "final_metrics.json").read_text(encoding="utf-8"))
    label_base = f"baseline raw ({baseline['dataset']} {baseline['split']}, n={baseline['frame_selection']['selected_frames']} frames)"
    label_final = f"final calibrated ({final['dataset']} {final['split']}, n={final['frame_selection']['selected_frames']} frames)"

    # 1. Accuracy vs distance
    bins = list(baseline["metrics"]["distance_bins"].keys())
    base_mae = [baseline["metrics"]["distance_bins"][key]["mae_m"] * 1000 if baseline["metrics"]["distance_bins"][key]["mae_m"] is not None else np.nan for key in bins]
    final_mae = [final["metrics"]["distance_bins"][key]["mae_m"] * 1000 if final["metrics"]["distance_bins"][key]["mae_m"] is not None else np.nan for key in bins]
    counts = [baseline["metrics"]["distance_bins"][key]["count"] for key in bins]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(bins))
    width = 0.38
    ax.bar(x - width / 2, base_mae, width, label=label_base, color="#6c757d")
    ax.bar(x + width / 2, final_mae, width, label=label_final, color="#1f628c")
    for i, count in enumerate(counts):
        ax.text(i, max(np.nanmax([base_mae[i], final_mae[i]]), 0) + 0.02,
                f"n={count}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{key} m" for key in bins])
    ax.set_xlabel("Reference Kinect depth bin (m)")
    ax.set_ylabel("Mean absolute error (mm)")
    ax.set_title("TUM RGB-D holdout depth error vs distance (RGB-only model)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, "Source: " + final["source"]["url"] + " | units: mm | "
             "reference: Kinect depth 0.3-5.0 m", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(directory / "accuracy_vs_distance.png", dpi=140)
    plt.close(fig)

    # 2. Latency distribution
    def read_csv(path):
        with Path(path).open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    base_rows = read_csv(directory / "baseline_per_frame.csv")
    final_rows = read_csv(directory / "final_per_frame.csv")
    base_lat = [float(row["depth_latency_ms"]) for row in base_rows if row["depth_latency_ms"]]
    final_lat = [float(row["depth_latency_ms"]) for row in final_rows if row["depth_latency_ms"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(base_lat, bins=25, alpha=0.6, label=f"baseline depth, p50={np.percentile(base_lat, 50):.1f} ms, p95={np.percentile(base_lat, 95):.1f} ms", color="#6c757d")
    ax.hist(final_lat, bins=25, alpha=0.6, label=f"final depth, p50={np.percentile(final_lat, 50):.1f} ms, p95={np.percentile(final_lat, 95):.1f} ms", color="#1f628c")
    ax.set_xlabel("Per-frame depth inference latency (ms)")
    ax.set_ylabel("Frame count")
    dev = final.get("depth_device_actual")
    ax.set_title(f"Depth latency distribution ({dev}, OpenVINO, {final['model']['input_size'][1]}x{final['model']['input_size'][0]} input)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, f"Source: TUM RGB-D {final['dataset']} | n={len(final_lat)} measured frames each | "
             f"condition load={final['environment'].get('load_average')}", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(directory / "latency_distribution.png", dpi=140)
    plt.close(fig)

    # 3. Temporal stability
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([float(row["rgb_timestamp_s"]) for row in base_rows],
            [float(row["mae_m"]) * 1000 for row in base_rows],
            label="baseline per-frame MAE", color="#6c757d", linewidth=1)
    ax.plot([float(row["rgb_timestamp_s"]) for row in final_rows],
            [float(row["mae_m"]) * 1000 for row in final_rows],
            label="final per-frame MAE", color="#1f628c", linewidth=1)
    ax.set_xlabel("RGB timestamp (s)")
    ax.set_ylabel("Per-frame MAE (mm)")
    ax.set_title("Temporal stability of depth error on held-out TUM sequence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, f"Source: TUM RGB-D {final['dataset']} | frames every {final['frame_selection']['stride']} | "
             "no temporal filtering in baseline/final", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(directory / "temporal_stability.png", dpi=140)
    plt.close(fig)

    # 4. Valid coverage
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([float(row["rgb_timestamp_s"]) for row in base_rows],
            [float(row["coverage"]) * 100 for row in base_rows],
            label="baseline coverage", color="#6c757d", linewidth=1)
    ax.plot([float(row["rgb_timestamp_s"]) for row in final_rows],
            [float(row["coverage"]) * 100 for row in final_rows],
            label="final coverage", color="#1f628c", linewidth=1)
    ax.set_ylim(0, 105)
    ax.set_xlabel("RGB timestamp (s)")
    ax.set_ylabel("Evaluated / reference-valid pixels (%)")
    ax.set_title("Valid coverage on held-out TUM sequence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, f"Source: TUM RGB-D {final['dataset']} | reference valid: Kinect 0.3-5.0 m | "
             f"overall baseline={baseline['metrics']['coverage'] * 100:.1f}%, final={final['metrics']['coverage'] * 100:.1f}%", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(directory / "valid_coverage.png", dpi=140)
    plt.close(fig)
    return sorted(str(path) for path in directory.glob("*.png"))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=ROOT / "config/default_config.yaml")
    common.add_argument("--device", default="GPU", choices=("CPU", "GPU", "AUTO"))
    common.add_argument("--stride", type=int, default=DEFAULT_STRIDE)

    run_parser = sub.add_parser("run", parents=[common])
    run_parser.add_argument("--dataset", required=True)
    run_parser.add_argument("--split", required=True,
                            choices=("calibration", "validation", "holdout", "all"))
    run_parser.add_argument("--profile", type=Path, default=None)
    run_parser.add_argument("--out-json", type=Path, default=None)
    run_parser.add_argument("--out-csv", type=Path, default=None)
    run_parser.add_argument("--out-objects", type=Path, default=None)
    run_parser.add_argument("--with-detector", default="none", choices=("none", "CPU", "GPU"))
    run_parser.add_argument("--detector-interval", type=int, default=1)
    run_parser.add_argument("--warmup", type=int, default=3)
    run_parser.add_argument("--max-frames", type=int, default=None)

    fit_parser = sub.add_parser("fit-profile", parents=[common])
    fit_parser.add_argument("--dataset", default="tum_freiburg1_desk")
    fit_parser.add_argument("--out-profile", type=Path, default=None)
    fit_parser.add_argument("--out-json", type=Path, default=None)
    fit_parser.add_argument("--seed", type=int, default=0)
    fit_parser.add_argument("--pixels-per-frame", type=int, default=400)

    plot_parser = sub.add_parser("plots")
    plot_parser.add_argument("--dir", type=Path, default=ROOT / "results/benchmark")

    args = parser.parse_args(argv)
    if args.command == "plots":
        for path in make_plots(args.dir):
            print(path)
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.command == "run":
        report = run_benchmark(
            args.dataset, args.split, config, device=args.device,
            profile_path=args.profile, out_json=args.out_json, out_csv=args.out_csv,
            out_objects=args.out_objects, with_detector=args.with_detector,
            detector_interval=args.detector_interval, warmup=args.warmup,
            stride=args.stride, max_frames=args.max_frames)
        metrics = report["metrics"]
        print(f"{report['dataset']} [{report['split']}] frames={report['frame_selection']['selected_frames']} "
              f"device={report['depth_device_actual']} profile={'yes' if report['profile'] else 'no'}")
        def mm(value):
            return "n/a" if value is None else f"{value * 1000:.1f}mm"

        print(f"coverage={metrics['coverage'] * 100:.2f}% pixels={metrics['evaluated_pixels']} "
              f"bias={mm(metrics['bias_m'])} MAE={mm(metrics['mae_m'])} "
              f"RMSE={mm(metrics['rmse_m'])} p95={mm(metrics['p95_abs_m'])} "
              f"Emax={mm(metrics['emax_m'])}")
        print(f"depth latency p50={report['timing']['depth_latency_p50_ms']:.1f}ms "
              f"p95={report['timing']['depth_latency_p95_ms']:.1f}ms "
              f"processed_fps={report['timing']['processed_fps']:.2f}")
        if report.get("object_metrics"):
            obj = report["object_metrics"]
            print(f"object rows={obj['detection_rows']} valid={obj['valid_object_measurements']} "
                  f"labels={obj['labels']} error={obj.get('error')}")
    elif args.command == "fit-profile":
        summary = fit_profile(
            args.dataset, config, device=args.device,
            out_profile=args.out_profile, out_json=args.out_json,
            seed=args.seed, pixels_per_frame=args.pixels_per_frame, stride=args.stride)
        print(json.dumps({key: summary[key] for key in (
            "calibration_frames", "validation_frames", "calibration_observations",
            "validation_observations", "selected", "selected_validation",
            "usable_range_m", "extrapolation", "validated", "reason")},
            ensure_ascii=False, indent=2))
    else:
        for path in make_plots(args.dir):
            print(path)


if __name__ == "__main__":
    main()
