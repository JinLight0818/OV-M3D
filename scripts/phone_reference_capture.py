#!/usr/bin/env python3
"""Утасны RGB камераар бодит reference зайгаар хэмжилтийн trial цуглуулах workflow.

Reference зайг хэрэглэгч туузаар хэмжиж оруулна; production inference зөвхөн RGB
хэрэглэнэ. Энэ скрипт нь calibration/validation/final trial-уудыг тусад нь
бичиж, scale calibration-д бэлэн CSV гаргана.
"""

import csv
import json
import os
import platform
import sys
import time
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import phone_rgb_pipeline as phone
from src.geometry.spatial_3d import (
    STATUS_ESTIMATED,
    Intrinsics,
    measure_object_detailed,
)
from src.media.media_source import open_media_source

TRIAL_COLUMNS = (
    "trial_id", "session_id", "split", "reference_distance_m", "reference_uncertainty_m",
    "reference_instrument", "reference_resolution_m", "measurement_type", "object_label",
    "device_id", "lens", "zoom", "resolution", "orientation", "transport", "profile_id",
    "model_hash", "frames_requested", "frames_captured", "valid_frames", "coverage",
    "estimated_z_median_m", "estimated_z_mad_m", "estimated_z_p05_m", "estimated_z_p95_m",
    "status", "reason",
)
RAW_COLUMNS = (
    "trial_id", "frame_index", "source_timestamp_s", "monotonic_s", "raw_z_m", "z_m",
    "radial_m", "valid_ratio", "sample_count", "status", "reason", "depth_ms", "detector_ms",
    "model_hash", "profile_id", "replay_fixture",
)


def _write_csv(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def run_capture(source, config, *, device="GPU", detector_device="none", profile_path=None,
                scale_profile_path=None, trials=(), frames_per_trial=30, session_id="phone-session",
                out_dir="data/phone_benchmark/raw", non_interactive=False, device_id=None,
                lens="", zoom=1.0, orientation="landscape_right", mirror=False, transport=None,
                measurement_type="axial_z", object_label="center_roi",
                reference_uncertainty_m=0.002, reference_instrument="ruler",
                reference_resolution_m=0.001, split="train", depth_factory=None,
                detector_factory=None, source_factory=None, between_trials=None):
    """Утасны RGB эх сурвалжаас trial бүрд fresh frame цуглуулна."""
    replay = not (str(source).lower().startswith(("http://", "https://", "rtsp://"))
                  or str(source).isdecimal())
    if source_factory is not None:
        media = source_factory(source)
    elif replay:
        media = open_media_source(str(source))
    else:
        media = open_media_source(source, width=config.get("camera_width", 640),
                                  height=config.get("camera_height", 480))
    media.open()
    depth_builder = depth_factory or (lambda: phone._default_depth_factory(config, device))
    detector_builder = detector_factory or (
        (lambda: phone._default_detector_factory(config, detector_device))
        if str(detector_device).lower() != "none" else None)
    estimator = depth_builder()
    detector = detector_builder() if detector_builder is not None else None
    metadata = getattr(estimator, "metadata", {}) or {}
    model_hash = metadata.get("model_hash") or getattr(estimator, "model_hash", None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_rows, trial_rows, observation_rows = [], [], []
    source_meta = None
    profile = None
    scale_profile = None
    intrinsics = None
    profile_ok = False
    profile_reason = ""
    scale_reason = ""
    session_started = time.monotonic()
    try:
        for order, trial in enumerate(trials):
            reference = float(trial["reference_m"])
            if not np.isfinite(reference) or reference <= 0:
                raise ValueError("Reference зай эерэг тоо байна.")
            if not non_interactive:
                input(f"[{order + 1}/{len(trials)}] Object-ийг {reference:.3f} м зайд "
                      "байрлуулаад Enter дарна уу… ")
            if between_trials is not None:
                between_trials(order, trial)
            trial_id = str(trial.get("trial_id") or f"{session_id}-t{order + 1:02d}")
            trial_split = str(trial.get("split") or split)
            if trial_split not in ("train", "validation"):
                raise ValueError("trial split нь train эсвэл validation байна.")
            z_values = []
            captured = 0
            for _ in range(int(frames_per_trial)):
                frame = media.read()
                if frame is None:
                    if replay:
                        break
                    time.sleep(0.01)
                    continue
                rgb = frame.bgr
                height, width = rgb.shape[:2]
                if source_meta is None:
                    source_meta = phone._source_metadata(type("Args", (), {
                        "source": source, "device_id": device_id, "lens": lens,
                        "zoom": zoom, "orientation": orientation, "mirror": mirror,
                        "transport": transport})(), width, height)
                    intrinsics, profile, profile_ok, profile_reason = phone.resolve_phone_intrinsics(
                        profile_path, width, height, source_meta, model_hash=model_hash)
                    scale_profile, scale_reason = phone._resolve_scale_profile(
                        scale_profile_path, model_hash, width, height)
                det_started = time.perf_counter()
                detections = detector.detect(rgb, track=True) if detector is not None else []
                detector_ms = (time.perf_counter() - det_started) * 1000.0
                dep_started = time.perf_counter()
                if hasattr(estimator, "reset"):
                    estimator.reset()
                if hasattr(estimator, "estimate_raw"):
                    raw_depth = estimator.estimate_raw(rgb, frame.index)
                else:
                    raw_depth = estimator.estimate(rgb, frame.index, intrinsics.fx)
                depth_ms = (time.perf_counter() - dep_started) * 1000.0
                if raw_depth.shape[:2] != (height, width):
                    import cv2

                    raw_depth = cv2.resize(raw_depth, (width, height),
                                           interpolation=cv2.INTER_LINEAR)
                depth = scale_profile.apply(raw_depth) if scale_profile is not None else raw_depth
                k = Intrinsics(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy)
                calibrated = bool(profile_ok and profile is not None and profile.validated
                                  and intrinsics.calibrated)
                profile_validated = bool(scale_profile is not None and scale_profile.validated)
                rel_unc = (phone.relative_uncertainty(scale_profile)
                           if scale_profile is not None else 0.0)
                model_unc = 0.0
                if scale_profile is not None:
                    try:
                        value = float(scale_profile.validation.get("rmse_m", 0.0) or 0.0)
                        model_unc = value if np.isfinite(value) and value > 0 else 0.0
                    except (TypeError, ValueError):
                        model_unc = 0.0
                usable = (scale_profile.usable_range_m
                          if scale_profile is not None and scale_profile.validated else None)
                if object_label == "center_roi":
                    box = [width * 0.35, height * 0.35, width * 0.65, height * 0.65]
                elif detections:
                    best = max(detections, key=lambda item: float(item.confidence))
                    box = [float(value) for value in best.box]
                else:
                    box = [width * 0.35, height * 0.35, width * 0.65, height * 0.65]
                detailed = measure_object_detailed(
                    depth, box, k, fraction=0.38, percentile=30,
                    calibrated=calibrated, profile_validated=profile_validated,
                    relative_uncertainty=rel_unc, model_uncertainty_m=model_unc,
                    usable_range_m=usable)
                raw_center = measure_object_detailed(
                    raw_depth, box, k, fraction=0.38, percentile=30)
                raw_z = raw_center[0].z if raw_center is not None else None
                captured += 1
                if detailed is None:
                    raw_rows.append({
                        "trial_id": trial_id, "frame_index": frame.index,
                        "source_timestamp_s": f"{float(frame.timestamp_s):.6f}",
                        "monotonic_s": f"{float(frame.captured_at):.6f}",
                        "raw_z_m": "" if raw_z is None else f"{raw_z:.6f}",
                        "z_m": "", "radial_m": "", "valid_ratio": "0", "sample_count": 0,
                        "status": "INVALID", "reason": "ROI хүчинтэй биш",
                        "depth_ms": f"{depth_ms:.3f}", "detector_ms": f"{detector_ms:.3f}",
                        "model_hash": model_hash or "", "profile_id": profile.profile_id if profile else "",
                        "replay_fixture": replay,
                    })
                    continue
                measurement, quality = detailed
                source_profile_reason = quality.reason
                if profile_ok and profile is not None and profile.validated:
                    source_profile_reason = (
                        f"RGB-only; {quality.reason}; physical phone precision UNVERIFIED")
                raw_rows.append({
                    "trial_id": trial_id, "frame_index": frame.index,
                    "source_timestamp_s": f"{float(frame.timestamp_s):.6f}",
                    "monotonic_s": f"{float(frame.captured_at):.6f}",
                    "raw_z_m": "" if raw_z is None else f"{raw_z:.6f}",
                    "z_m": f"{measurement.z:.6f}", "radial_m": f"{measurement.distance_m:.6f}",
                    "valid_ratio": f"{quality.valid_ratio:.6f}",
                    "sample_count": int(quality.sample_count), "status": STATUS_ESTIMATED,
                    "reason": source_profile_reason,
                    "depth_ms": f"{depth_ms:.3f}", "detector_ms": f"{detector_ms:.3f}",
                    "model_hash": model_hash or "", "profile_id": profile.profile_id if profile else "",
                    "replay_fixture": replay,
                })
                z_values.append(measurement.z)
            values = np.asarray(z_values, dtype=np.float64)
            coverage = float(values.size / captured) if captured else 0.0
            if values.size:
                median = float(np.median(values))
                mad = float(np.median(np.abs(values - median))) * 1.4826
                p05, p95 = (float(np.percentile(values, 5)), float(np.percentile(values, 95)))
                status = STATUS_ESTIMATED
                reason = (f"{values.size}/{captured} valid; RGB-only; "
                          f"physical phone holdout UNVERIFIED")
                observation_rows.append({
                    "raw_m": f"{median:.6f}", "reference_m": f"{reference:.4f}",
                    "weight": int(values.size),
                    "reference_uncertainty_m": f"{reference_uncertainty_m:.6f}",
                    "label": trial_id, "split": trial_split,
                })
            else:
                median = mad = p05 = p95 = None
                status = "INVALID"
                reason = "Хүчинтэй хэмжилт алга"
            trial_rows.append({
                "trial_id": trial_id, "session_id": session_id, "split": trial_split,
                "reference_distance_m": f"{reference:.4f}",
                "reference_uncertainty_m": f"{reference_uncertainty_m:.4f}",
                "reference_instrument": reference_instrument,
                "reference_resolution_m": f"{reference_resolution_m:.4f}",
                "measurement_type": measurement_type, "object_label": object_label,
                "device_id": source_meta["device_id"] if source_meta else "",
                "lens": source_meta["lens"] if source_meta else "",
                "zoom": source_meta["zoom"] if source_meta else "",
                "resolution": (f"{source_meta['resolution'][0]}x{source_meta['resolution'][1]}"
                               if source_meta else ""),
                "orientation": source_meta["orientation"] if source_meta else "",
                "transport": source_meta["transport"] if source_meta else "",
                "profile_id": profile.profile_id if profile else "",
                "model_hash": model_hash or "",
                "frames_requested": int(frames_per_trial), "frames_captured": captured,
                "valid_frames": int(values.size), "coverage": f"{coverage:.4f}",
                "estimated_z_median_m": "" if median is None else f"{median:.6f}",
                "estimated_z_mad_m": "" if mad is None else f"{mad:.6f}",
                "estimated_z_p05_m": "" if p05 is None else f"{p05:.6f}",
                "estimated_z_p95_m": "" if p95 is None else f"{p95:.6f}",
                "status": status, "reason": reason,
            })
    finally:
        from contextlib import suppress

        with suppress(Exception):
            media.release()
    _write_csv(out / "raw_frames.csv", raw_rows, RAW_COLUMNS)
    _write_csv(out / "trials_summary.csv", trial_rows, TRIAL_COLUMNS)
    _write_csv(out / "scale_observations.csv", observation_rows,
               ("raw_m", "reference_m", "weight", "reference_uncertainty_m", "label", "split"))
    session = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        "source": str(source), "replay_fixture": replay,
        "phone_recorded": bool(not replay and source_meta
                               and source_meta["transport"] in ("wifi_mjpeg", "usb_tunnel")),
        "phone_physical_status": "UNVERIFIED",
        "reference_depth_used_in_runtime": False,
        "external_depth_sensor_used": False,
        "profile": None if profile is None else {
            "profile_id": profile.profile_id, "device_id": profile.device_id,
            "lens": profile.lens, "zoom": profile.zoom,
            "resolution": list(profile.resolution), "orientation": profile.orientation,
            "transport": profile.transport, "validated": profile.validated,
            "calibration_id": profile.calibration_id, "provenance": profile.provenance},
        "profile_compatible": profile_ok, "profile_reason": profile_reason,
        "scale_profile": None if scale_profile is None else {
            "calibration_id": scale_profile.calibration_id, "scale": scale_profile.scale,
            "shift_m": scale_profile.shift_m, "validated": scale_profile.validated,
            "reason": scale_reason},
        "intrinsics": None if intrinsics is None else {
            "fx": intrinsics.fx, "fy": intrinsics.fy, "cx": intrinsics.cx, "cy": intrinsics.cy,
            "width": intrinsics.width, "height": intrinsics.height,
            "calibrated": intrinsics.calibrated, "origin": intrinsics.origin},
        "model": {"id": metadata.get("model_id", ""), "hash": model_hash,
                  "units": metadata.get("units", "m"),
                  "output_convention": metadata.get("output_convention", "axial_depth_estimated")},
        "trials": len(trial_rows), "frames": len(raw_rows),
        "duration_s": round(time.monotonic() - session_started, 3),
        "measurement_type": measurement_type,
        "reference_instrument": reference_instrument,
        "reference_uncertainty_m": reference_uncertainty_m,
        "reference_resolution_m": reference_resolution_m,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "load_average": (list(os.getloadavg()) if hasattr(os, "getloadavg") else None)},
    }
    (out / "session.json").write_text(json.dumps(session, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    return session, trial_rows, raw_rows


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/default_config.yaml")
    parser.add_argument("--device", default="GPU", choices=("CPU", "GPU", "AUTO"))
    parser.add_argument("--detector-device", default="none", choices=("none", "CPU", "GPU"))
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--scale-profile", type=Path, default=None)
    parser.add_argument("--trials", type=Path, default=None,
                        help="JSON: [{'reference_m': 0.5, 'split': 'train', 'trial_id': ...}]")
    parser.add_argument("--reference-distances", default=None,
                        help="таслалаар: 0.5,1.0,1.5")
    parser.add_argument("--split", default="train", choices=("train", "validation"))
    parser.add_argument("--validation-every", type=int, default=0)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--session-id", default="phone-session")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/phone_benchmark/raw")
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--device-id", default=None)
    parser.add_argument("--lens", default="")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--orientation", default="landscape_right",
                        choices=("portrait", "portrait_upside_down", "landscape_left", "landscape_right"))
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--transport", default=None,
                        choices=("wifi_mjpeg", "usb_tunnel", "replay", "local_camera"))
    parser.add_argument("--measurement-type", default="axial_z",
                        choices=("axial_z", "radial_range"))
    parser.add_argument("--object-label", default="center_roi")
    parser.add_argument("--reference-uncertainty-m", type=float, default=0.002)
    parser.add_argument("--reference-instrument", default="ruler")
    parser.add_argument("--reference-resolution-m", type=float, default=0.001)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.trials is not None:
        trials = json.loads(args.trials.read_text(encoding="utf-8"))
    elif args.reference_distances:
        trials = []
        for order, part in enumerate(args.reference_distances.split(","), start=1):
            if not part.strip():
                continue
            split = ("validation" if args.validation_every > 0
                     and order % args.validation_every == 0 else args.split)
            trials.append({"reference_m": float(part), "split": split})
    else:
        parser.error("--trials эсвэл --reference-distances өгнө үү.")
    try:
        session, _trials_rows, _ = run_capture(
            args.source, config, device=args.device, detector_device=args.detector_device,
            profile_path=args.profile, scale_profile_path=args.scale_profile, trials=trials,
            frames_per_trial=args.frames, session_id=args.session_id, out_dir=args.out_dir,
            non_interactive=args.non_interactive, device_id=args.device_id, lens=args.lens,
            zoom=args.zoom, orientation=args.orientation, mirror=args.mirror,
            transport=args.transport, measurement_type=args.measurement_type,
            object_label=args.object_label,
            reference_uncertainty_m=args.reference_uncertainty_m,
            reference_instrument=args.reference_instrument,
            reference_resolution_m=args.reference_resolution_m)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Reference capture алдаа: {exc}\n")
    print(json.dumps({"session_id": session["session_id"], "trials": session["trials"],
                      "frames": session["frames"], "replay_fixture": session["replay_fixture"],
                      "phone_physical_status": session["phone_physical_status"],
                      "outputs": str(args.out_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
