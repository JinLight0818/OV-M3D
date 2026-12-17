#!/usr/bin/env python3
"""RGB-only phone camera/replay pipeline: OpenVINO monocular depth + detector + measurement.

Production inference uses only RGB frames and camera RGB metadata (intrinsics/profile).
No ToF, LiDAR, Kinect, depth sensor or reference depth is read by this pipeline.
"""

import csv
import json
import os
import platform
import sys
import time
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.phone_profile import (
    calibration_dict,
    compatible,
)
from src.calibration.phone_profile import (
    load_profile as load_phone_profile,
)
from src.calibration.scale_calibration import (
    load_profile as load_scale_profile,
)
from src.calibration.scale_calibration import (
    relative_uncertainty,
)
from src.geometry.spatial_3d import (
    STATUS_INVALID,
    STATUS_VALIDATED,
    Intrinsics,
    TrackSmoother,
    measure_object_detailed,
)
from src.media.media_source import (
    MediaError,
    resolve_intrinsics,
)
from src.models.depth_estimator import DepthEstimator
from src.models.detector import Detector

FRAME_COLUMNS = (
    "frame_index", "source_timestamp_s", "monotonic_receive_s", "source_kind",
    "replay", "width", "height", "profile_id", "profile_compatible", "profile_reason",
    "intrinsics_origin", "intrinsics_calibrated", "fx", "fy", "cx", "cy",
    "scale_profile_id", "scale", "shift_m", "depth_model_hash", "detector_device",
    "depth_device", "detector_ms", "depth_ms", "measure_ms", "receive_ms", "e2e_ms",
    "objects", "valid_objects", "validated_objects", "estimated_objects",
    "stale_objects", "invalid_objects", "stream_state", "discontinuity", "error",
)
OBJECT_COLUMNS = (
    "frame_index", "source_timestamp_s", "track_id", "label", "confidence", "box_x1",
    "box_y1", "box_x2", "box_y2", "predicted", "x_m", "y_m", "raw_z_m", "z_m",
    "distance_m", "width_cm", "height_cm", "uncertainty_m", "status", "reason",
    "valid", "valid_ratio", "sample_count", "source", "profile_id", "model_hash",
    "unit",
)


def _source_metadata(args, width, height):
    replay = not (str(args.source).lower().startswith(("http://", "https://", "rtsp://"))
                  or str(args.source).isdecimal())
    return {
        "device_id": args.device_id or ("replay-fixture" if replay else "phone-camera"),
        "lens": args.lens,
        "zoom": float(args.zoom),
        "resolution": (int(width), int(height)),
        "orientation": args.orientation,
        "mirror": bool(args.mirror),
        "transport": args.transport or ("replay" if replay else "wifi_mjpeg"),
        "replay": replay,
    }


def resolve_phone_intrinsics(profile_path, width, height, source_meta, model_hash=None):
    """Profile-той бол шалгаж хэрэглэнэ; mismatch үед чимээгүй үргэлжлүүлэхгүй."""
    if profile_path is None:
        intrinsics = resolve_intrinsics(None, width, height, hfov_deg=60.0)
        return intrinsics, None, False, "profile байхгүй (60° HFOV fallback)"
    profile = load_phone_profile(profile_path)
    ok, reason = compatible(
        profile, device_id=source_meta["device_id"], lens=source_meta["lens"],
        zoom=source_meta["zoom"], resolution=(width, height),
        orientation=source_meta["orientation"], mirror=source_meta["mirror"],
        model_hash=model_hash)
    if not ok:
        fallback = resolve_intrinsics(None, width, height, hfov_deg=60.0)
        return fallback, profile, False, f"profile mismatch: {reason}"
    resolved = resolve_intrinsics(
        calibration_dict(profile), width, height, allow_fallback=False,
        source_id=source_meta["device_id"], lens=source_meta["lens"],
        zoom=source_meta["zoom"], orientation=source_meta["orientation"],
        mirror=source_meta["mirror"])
    return resolved, profile, True, "profile тохирно"


def _resolve_scale_profile(path, model_hash, width, height):
    if path is None:
        return None, "scale profile байхгүй"
    profile = load_scale_profile(path)
    if profile.model_hash and model_hash and profile.model_hash != model_hash:
        return None, f"scale profile model_hash таарахгүй ({model_hash} != {profile.model_hash})"
    if str(profile.resolution) != f"{width}x{height}":
        return None, f"scale profile resolution таарахгүй ({width}x{height} != {profile.resolution})"
    return profile, "scale profile тохирно"


def _default_depth_factory(config, device):
    depth_config = {**config["depth"], "backend": "openvino", "device": device,
                    "depth_every_n_frames": 1, "depth_scale": 1.0}
    for key in ("ir_path", "onnx_path"):
        if depth_config.get(key):
            path = Path(depth_config[key])
            depth_config[key] = str(path if path.is_absolute() else ROOT / path)
    return DepthEstimator(depth_config)


def _default_detector_factory(config, device):
    detector_config = {**config["detector"], "backend": "openvino", "device": device,
                       "detector_every_n_frames": 1, "dynamic_fallback": False}
    for key in ("ir_path", "onnx_path", "weights"):
        if detector_config.get(key):
            path = Path(detector_config[key])
            detector_config[key] = str(path if path.is_absolute() else ROOT / path)
    return Detector(detector_config)


def _percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def _write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def run_pipeline(source, config, *, device="GPU", detector_device="GPU",
                 profile_path=None, scale_profile_path=None, max_frames=None,
                 duration_s=None, stream_timeout_s=12.0, device_id=None, lens="",
                 zoom=1.0, orientation="landscape_right", mirror=False, transport=None,
                 out_dir=None, demo_dir=None, demo_fps=10.0, smoothing_config=None,
                 depth_factory=None, detector_factory=None, source_factory=None,
                 progress=None):
    """RGB-only pipeline execution; returns summary dict and writes CSV/JSON/demo."""
    replay = not (str(source).lower().startswith(("http://", "https://", "rtsp://"))
                  or str(source).isdecimal())
    if source_factory is not None:
        media = source_factory(source)
    else:
        from src.media.media_source import open_media_source

        if replay:
            media = open_media_source(str(source))
        else:
            media = open_media_source(source, width=config.get("camera_width", 640),
                                      height=config.get("camera_height", 480))
    media.open()
    depth_builder = depth_factory or (lambda: _default_depth_factory(config, device))
    detector_builder = detector_factory or (
        lambda: _default_detector_factory(config, detector_device))
    estimator = depth_builder()
    detector = detector_builder()
    metadata = getattr(estimator, "metadata", {}) or {}
    model_hash = metadata.get("model_hash") or getattr(estimator, "model_hash", None)
    smoother = TrackSmoother(**(smoothing_config or config.get("smoothing", {}))
                             if smoothing_config is not False else {"method": "ema", "alpha": 1.0})
    use_smoother = smoothing_config is not False
    frame_rows, object_rows = [], []
    latencies = {"detector": [], "depth": [], "measure": [], "receive": [], "e2e": []}
    status_counter = Counter()
    label_counter = Counter()
    profile = None
    profile_ok = False
    profile_reason = "profile шалгагдаагүй"
    intrinsics = None
    scale_profile = None
    scale_reason = "scale profile шалгагдаагүй"
    source_meta = None
    demo_frames = []
    screenshot = None
    screenshot_frame = None
    first_result_at = None
    started = time.monotonic()
    frame_count = 0
    empty_reads = 0
    previous_index = None
    demo_source = None
    demo_writer = None
    try:
        while True:
            if max_frames is not None and frame_count >= max_frames:
                break
            elapsed = time.monotonic() - started
            if duration_s is not None and elapsed >= duration_s:
                break
            receive_started = time.perf_counter()
            frame = media.read()
            receive_ms = (time.perf_counter() - receive_started) * 1000.0
            if frame is None:
                if elapsed < stream_timeout_s:
                    if replay:
                        break
                    time.sleep(0.005)
                    continue
                break
            latencies["receive"].append(receive_ms)
            rgb = frame.bgr
            height, width = rgb.shape[:2]
            if source_meta is None:
                source_meta = _source_metadata(
                    type("Args", (), {
                        "source": source, "device_id": device_id, "lens": lens,
                        "zoom": zoom, "orientation": orientation, "mirror": mirror,
                        "transport": transport})(), width, height)
                intrinsics, profile, profile_ok, profile_reason = resolve_phone_intrinsics(
                    profile_path, width, height, source_meta, model_hash=model_hash)
                scale_profile, scale_reason = _resolve_scale_profile(
                    scale_profile_path, model_hash, width, height)
                if demo_dir is not None:
                    demo_path = Path(demo_dir) / "phone_rgb_only_demo.mp4"
                    demo_path.parent.mkdir(parents=True, exist_ok=True)
                    demo_writer = cv2.VideoWriter(
                        str(demo_path), cv2.VideoWriter_fourcc(*"mp4v"), float(demo_fps),
                        (width * 2, height + 56))
                    if not demo_writer.isOpened():
                        demo_writer = None
                        raise RuntimeError(f"Demo MP4 бичигч нээгдсэнгүй: {demo_path}")
                    demo_source = demo_path
            if previous_index is not None and frame.index <= previous_index:
                # Discontinuity / reconnect: reset tracker and smoother.
                detector.reset()
                smoother.reset()
            previous_index = frame.index
            frame_started = time.perf_counter()
            try:
                det_started = time.perf_counter()
                detections = detector.detect(rgb, track=True)
                detector_ms = (time.perf_counter() - det_started) * 1000.0
                dep_started = time.perf_counter()
                if hasattr(estimator, "estimate_raw"):
                    try:
                        estimator.reset()
                    except AttributeError:
                        pass
                    raw_depth = estimator.estimate_raw(rgb, frame.index)
                else:
                    raw_depth = estimator.estimate(rgb, frame.index, intrinsics.fx)
                depth_ms = (time.perf_counter() - dep_started) * 1000.0
                if raw_depth.shape[:2] != (height, width):
                    raw_depth = cv2.resize(raw_depth, (width, height),
                                           interpolation=cv2.INTER_LINEAR)
                depth = scale_profile.apply(raw_depth) if scale_profile is not None else raw_depth
                measure_started = time.perf_counter()
                k = Intrinsics(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy)
                rel_unc = relative_uncertainty(scale_profile) if scale_profile is not None else 0.0
                model_unc = 0.0
                if scale_profile is not None:
                    try:
                        value = float(scale_profile.validation.get("rmse_m", 0.0) or 0.0)
                        model_unc = value if np.isfinite(value) and value > 0 else 0.0
                    except (TypeError, ValueError):
                        model_unc = 0.0
                calibrated = bool(profile_ok and profile is not None and profile.validated
                                  and intrinsics.calibrated)
                profile_validated = bool(scale_profile is not None
                                         and scale_profile.validated)
                usable_ranges = []
                if (profile is not None and profile.valid_working_range_m is not None
                        and profile.validated):
                    usable_ranges.append(profile.valid_working_range_m)
                if scale_profile is not None and scale_profile.validated:
                    usable_ranges.append(scale_profile.usable_range_m)
                usable = None
                if usable_ranges:
                    low = max(float(item[0]) for item in usable_ranges)
                    high = min(float(item[1]) for item in usable_ranges)
                    usable = (low, high) if low <= high else (1.0, 0.0)
                measurements = {}
                frame_objects = []
                for det in detections:
                    box = tuple(float(value) for value in det.box)
                    detailed = measure_object_detailed(
                        depth, box, k, **config.get("sampling", {"fraction": 0.38, "percentile": 30}),
                        calibrated=calibrated, profile_validated=profile_validated,
                        relative_uncertainty=rel_unc, model_uncertainty_m=model_unc,
                        usable_range_m=usable)
                    base_row = {
                        "frame_index": frame.index,
                        "source_timestamp_s": f"{float(frame.timestamp_s):.6f}",
                        "track_id": int(det.track_id), "label": str(det.label),
                        "confidence": f"{float(det.confidence):.6f}",
                        "box_x1": f"{box[0]:.3f}", "box_y1": f"{box[1]:.3f}",
                        "box_x2": f"{box[2]:.3f}", "box_y2": f"{box[3]:.3f}",
                        "predicted": bool(getattr(det, "predicted", False)),
                        "source": "rgb_monocular_depth", "profile_id": profile.profile_id if profile else "",
                        "model_hash": model_hash or "", "unit": "m",
                    }
                    if detailed is None:
                        row = {**base_row, "status": STATUS_INVALID,
                               "reason": "Хүчинтэй гүний түүвэр хүрэлцэхгүй эсвэл ROI хүчингүй",
                               "valid": False, "x_m": "", "y_m": "", "raw_z_m": "",
                               "z_m": "", "distance_m": "", "width_cm": "", "height_cm": "",
                               "uncertainty_m": "", "valid_ratio": "0", "sample_count": 0}
                        object_rows.append(row)
                        frame_objects.append({"track_id": int(det.track_id), "label": str(det.label),
                                              "distance_m": None, "status": STATUS_INVALID,
                                              "reason": row["reason"], "box": box,
                                              "uncertainty_m": None})
                        continue
                    value, quality = detailed
                    raw_z = value.z
                    rx1 = int(max(0, min(width, box[0])))
                    rx2 = int(max(0, min(width, box[2])))
                    ry1 = int(max(0, min(height, box[1])))
                    ry2 = int(max(0, min(height, box[3])))
                    if rx2 > rx1 and ry2 > ry1:
                        patch = depth[ry1:ry2, rx1:rx2]
                        valid_patch = patch[np.isfinite(patch) & (patch > 0)]
                        if valid_patch.size:
                            raw_z = float(np.median(valid_patch))
                    m = smoother.update(int(det.track_id), value) if use_smoother else value
                    measurements[int(det.track_id)] = m
                    row = {**base_row,
                           "x_m": f"{m.x:.6f}", "y_m": f"{m.y:.6f}",
                           "raw_z_m": f"{raw_z:.6f}", "z_m": f"{m.z:.6f}",
                           "distance_m": f"{m.distance_m:.6f}",
                           "width_cm": f"{m.width_cm:.4f}", "height_cm": f"{m.height_cm:.4f}",
                           "uncertainty_m": f"{quality.uncertainty_m:.6f}",
                           "status": quality.status, "reason": quality.reason, "valid": True,
                           "valid_ratio": f"{quality.valid_ratio:.6f}",
                           "sample_count": int(quality.sample_count)}
                    object_rows.append(row)
                    frame_objects.append({"track_id": int(det.track_id), "label": str(det.label),
                                          "distance_m": m.distance_m, "status": quality.status,
                                          "reason": quality.reason, "box": box,
                                          "uncertainty_m": quality.uncertainty_m})
                measure_ms = (time.perf_counter() - measure_started) * 1000.0
                latencies["detector"].append(detector_ms)
                latencies["depth"].append(depth_ms)
                latencies["measure"].append(measure_ms)
                if first_result_at is None:
                    first_result_at = time.monotonic() - started
                statuses = Counter(obj["status"] for obj in frame_objects)
                status_counter.update(statuses)
                label_counter.update(obj["label"] for obj in frame_objects)
                e2e_ms = (time.perf_counter() - frame_started) * 1000.0
                latencies["e2e"].append(e2e_ms)
                frame_rows.append({
                    "frame_index": frame.index,
                    "source_timestamp_s": f"{float(frame.timestamp_s):.6f}",
                    "monotonic_receive_s": f"{float(frame.captured_at):.6f}",
                    "source_kind": getattr(media, "kind", "unknown"),
                    "replay": replay, "width": width, "height": height,
                    "profile_id": profile.profile_id if profile else "",
                    "profile_compatible": profile_ok, "profile_reason": profile_reason,
                    "intrinsics_origin": intrinsics.origin,
                    "intrinsics_calibrated": intrinsics.calibrated,
                    "fx": f"{intrinsics.fx:.6f}", "fy": f"{intrinsics.fy:.6f}",
                    "cx": f"{intrinsics.cx:.6f}", "cy": f"{intrinsics.cy:.6f}",
                    "scale_profile_id": scale_profile.calibration_id if scale_profile else "",
                    "scale": scale_profile.scale if scale_profile else 1.0,
                    "shift_m": scale_profile.shift_m if scale_profile else 0.0,
                    "depth_model_hash": model_hash or "",
                    "detector_device": getattr(detector, "device_label", "?"),
                    "depth_device": getattr(estimator, "device", "?"),
                    "detector_ms": f"{detector_ms:.3f}", "depth_ms": f"{depth_ms:.3f}",
                    "measure_ms": f"{measure_ms:.3f}", "receive_ms": f"{receive_ms:.3f}",
                    "e2e_ms": f"{e2e_ms:.3f}",
                    "objects": len(frame_objects), "valid_objects": len(measurements),
                    "validated_objects": statuses.get(STATUS_VALIDATED, 0),
                    "estimated_objects": statuses.get("ESTIMATED", 0),
                    "stale_objects": 0,
                    "invalid_objects": statuses.get(STATUS_INVALID, 0),
                    "stream_state": getattr(media, "stream_state", "") or "",
                    "discontinuity": bool(frame.discontinuity), "error": "",
                })
                if demo_dir is not None and demo_writer is not None:
                    overlay = rgb.copy()
                    for obj in frame_objects:
                        if obj["box"] is None:
                            continue
                        x1, y1, x2, y2 = (int(obj["box"][0]), int(obj["box"][1]),
                                          int(obj["box"][2]), int(obj["box"][3]))
                        color = (0, 220, 80) if obj["status"] != STATUS_INVALID else (0, 0, 255)
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                        label = (f"#{obj['track_id']} {obj['label']} "
                                 + (f"{obj['distance_m']:.2f}m" if obj["distance_m"] else "--")
                                 + f" {obj['status']}")
                        cv2.putText(overlay, label, (max(2, x1), max(16, y1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                    depth_vis = np.clip(np.nan_to_num(depth, nan=0.0) / 5.0, 0, 1)
                    depth_img = cv2.applyColorMap((depth_vis * 255).astype(np.uint8),
                                                  cv2.COLORMAP_TURBO)
                    depth_img[~np.isfinite(depth) | (depth <= 0)] = 0
                    canvas = np.zeros((height + 56, width * 2, 3), np.uint8)
                    canvas[28:28 + height, :width] = overlay
                    canvas[28:28 + height, width:] = depth_img
                    title = (f"OV-M3D phone RGB-only pipeline | {source_meta['transport']} | "
                             f"{getattr(media, 'kind', 'video')} | profile="
                             f"{profile.profile_id if profile else 'fallback'} | frame {frame.index}")
                    profile_label = ("profile compatible" if profile_ok
                                     else "profile mismatch/fallback")
                    scale_label = ("scale profile applied" if scale_profile is not None
                                   else "no scale profile")
                    footer = ("RGB input only; no reference depth or depth sensor | "
                              f"live phone UNVERIFIED | {profile_label} | {scale_label}")
                    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (240, 240, 240), 1, cv2.LINE_AA)
                    cv2.putText(canvas, footer, (8, height + 50), cv2.FONT_HERSHEY_SIMPLEX,
                                0.42, (200, 200, 200), 1, cv2.LINE_AA)
                    demo_writer.write(canvas)
                    if frame_count % 5 == 0 and len(demo_frames) < 80:
                        demo_frames.append(cv2.resize(canvas, (600, int((height + 56) * 600 / (width * 2)))))
                    if frame_objects and screenshot is None:
                        screenshot = canvas.copy()
                        screenshot_frame = frame.index
                frame_count += 1
                if progress is not None:
                    progress(frame_count, frame_rows[-1], frame_objects)
            except Exception as exc:
                frame_rows.append({col: "" for col in FRAME_COLUMNS} | {
                    "frame_index": frame.index, "source_timestamp_s": f"{float(frame.timestamp_s):.6f}",
                    "error": f"{type(exc).__name__}: {exc}", "replay": replay,
                })
                empty_reads += 1
            if replay and getattr(media, "kind", "") == "image":
                break
    finally:
        if demo_writer is not None:
            demo_writer.release()
        from contextlib import suppress

        with suppress(Exception):
            media.release()
    duration_actual = max(1e-9, time.monotonic() - started)
    result = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "pipeline": "phone_rgb_only",
        "source": str(source),
        "source_kind": getattr(media, "kind", "unknown"),
        "source_metadata": source_meta,
        "replay_fixture": replay,
        "phone_recorded": bool(not replay and source_meta and source_meta["transport"] in ("wifi_mjpeg", "usb_tunnel")),
        "live_phone_verified": False,
        "reference_depth_used_in_runtime": False,
        "external_depth_sensor_used": False,
        "profile": None if profile is None else {
            "profile_id": profile.profile_id, "device_id": profile.device_id,
            "lens": profile.lens, "zoom": profile.zoom,
            "resolution": list(profile.resolution), "orientation": profile.orientation,
            "mirror": profile.mirror, "transport": profile.transport,
            "validated": profile.validated, "calibration_id": profile.calibration_id,
            "provenance": profile.provenance,
        },
        "profile_compatible": profile_ok,
        "profile_reason": profile_reason,
        "intrinsics": None if intrinsics is None else {
            "fx": intrinsics.fx, "fy": intrinsics.fy, "cx": intrinsics.cx, "cy": intrinsics.cy,
            "width": intrinsics.width, "height": intrinsics.height,
            "calibrated": intrinsics.calibrated, "origin": intrinsics.origin,
        },
        "scale_profile": None if scale_profile is None else {
            "calibration_id": scale_profile.calibration_id, "model": scale_profile.model,
            "scale": scale_profile.scale, "shift_m": scale_profile.shift_m,
            "validated": scale_profile.validated,
            "usable_range_m": list(scale_profile.usable_range_m),
            "reason": scale_reason,
        },
        "model": {
            "id": metadata.get("model_id", ""), "hash": model_hash,
            "units": metadata.get("units", "m"),
            "output_convention": metadata.get("output_convention", "axial_depth_estimated"),
            "input_size": metadata.get("input_size"),
            "preprocessing_id": metadata.get("preprocessing_id", ""),
            "depth_device": getattr(estimator, "device", "?"),
            "detector_device": getattr(detector, "device_label", "?"),
        },
        "frames": {
            "processed": frame_count, "errors": empty_reads,
            "duration_s": duration_actual, "processed_fps": frame_count / duration_actual,
            "first_result_s": first_result_at,
        },
        "latency_ms": {
            name: {"mean": (float(np.mean(values)) if values else None),
                   "p50": _percentile(values, 50), "p95": _percentile(values, 95)}
            for name, values in latencies.items()
        },
        "status_counts": dict(status_counter),
        "label_counts": dict(label_counter),
        "outputs": {},
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "load_average": (list(os.getloadavg()) if hasattr(os, "getloadavg") else None),
        },
    }
    if demo_dir is not None:
        demo_path = Path(demo_dir)
        demo_path.mkdir(parents=True, exist_ok=True)
        if screenshot is not None:
            cv2.imwrite(str(demo_path / "phone_rgb_only_screenshot.png"), screenshot)
        if demo_frames:
            from PIL import Image

            pil_frames = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                          for frame in demo_frames]
            pil_frames[0].save(demo_path / "phone_rgb_only_preview.gif", save_all=True,
                               append_images=pil_frames[1:],
                               duration=int(5000 / max(1.0, demo_fps)),
                               loop=0, optimize=True)
        result["outputs"].update({
            "demo_video": str(demo_source),
            "screenshot": str(demo_path / "phone_rgb_only_screenshot.png"),
            "preview_gif": str(demo_path / "phone_rgb_only_preview.gif"),
            "screenshot_frame": screenshot_frame,
        })
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / "per_frame.csv", frame_rows, FRAME_COLUMNS)
        _write_csv(out / "per_object.csv", object_rows, OBJECT_COLUMNS)
        result["outputs"].update({"per_frame": str(out / "per_frame.csv"),
                                  "per_object": str(out / "per_object.csv")})
        (out / "pipeline_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result["outputs"]["summary"] = str(out / "pipeline_summary.json")
    return result, frame_rows, object_rows


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="video path, camera index эсвэл http/rtsp URL")
    parser.add_argument("--config", type=Path, default=ROOT / "config/default_config.yaml")
    parser.add_argument("--device", default="GPU", choices=("CPU", "GPU", "AUTO"))
    parser.add_argument("--detector-device", default="GPU", choices=("CPU", "GPU", "AUTO"))
    parser.add_argument("--profile", type=Path, default=None, help="phone camera profile YAML")
    parser.add_argument("--scale-profile", type=Path, default=None, help="goni scale profile YAML")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--stream-timeout", type=float, default=12.0)
    parser.add_argument("--device-id", default=None)
    parser.add_argument("--lens", default="")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--orientation", default="landscape_right",
                        choices=("portrait", "portrait_upside_down", "landscape_left", "landscape_right"))
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--transport", default=None,
                        choices=("wifi_mjpeg", "usb_tunnel", "replay", "local_camera"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--demo-dir", type=Path, default=None)
    parser.add_argument("--demo-fps", type=float, default=10.0)
    parser.add_argument("--no-smoothing", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("mode", "rgb_only") != "rgb_only":
        parser.error("Энэ pipeline зөвхөн rgb_only горимд зориулагдсан.")
    if args.out_dir is None and args.demo_dir is None:
        args.out_dir = ROOT / "results/phone_benchmark/replay"
    try:
        result, _, _ = run_pipeline(
            args.source, config, device=args.device, detector_device=args.detector_device,
            profile_path=args.profile, scale_profile_path=args.scale_profile,
            max_frames=args.max_frames, duration_s=args.duration,
            stream_timeout_s=args.stream_timeout, device_id=args.device_id, lens=args.lens,
            zoom=args.zoom, orientation=args.orientation, mirror=args.mirror,
            transport=args.transport, out_dir=args.out_dir, demo_dir=args.demo_dir,
            demo_fps=args.demo_fps,
            smoothing_config=False if args.no_smoothing else None)
    except (MediaError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Phone RGB pipeline алдаа: {exc}\n")
    latency = result["latency_ms"]
    print(json.dumps({
        "source": result["source"], "replay_fixture": result["replay_fixture"],
        "frames": result["frames"], "profile_compatible": result["profile_compatible"],
        "profile_reason": result["profile_reason"],
        "depth_ms_p50_p95": [latency["depth"]["p50"], latency["depth"]["p95"]],
        "detector_ms_p50_p95": [latency["detector"]["p50"], latency["detector"]["p95"]],
        "e2e_ms_p50_p95": [latency["e2e"]["p50"], latency["e2e"]["p95"]],
        "status_counts": result["status_counts"], "label_counts": result["label_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
