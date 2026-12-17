#!/usr/bin/env python3
"""Камер/видеоноос зай тус бүрд fresh гүний кадр цуглуулж, scale CSV үүсгэнэ.

Хэрэглэгч target-ийг бодит зайд (туузаар хэмжсэн) байрлуулж, Enter дарна.
Заавал бодит reference зай оруулна; скрипт prediction-ийг reference болгож
авахгүй. Нэг зайны бүх кадрын медианыг нэг бие даасан ажиглалт болгоно.
"""

import csv
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geometry.spatial_3d import Intrinsics, measure_object_detailed
from src.models.depth_estimator import DepthEstimator, relative_focal_scale


def center_roi_raw(depth, k, focal_config, fraction=0.3, percentile=50):
    """Төв ROI-ийн focal-зассан, профайлаас өмнөх raw гүн (метр)."""
    height, width = depth.shape
    focal = relative_focal_scale(focal_config, k.fx, width)
    base = np.asarray(depth, dtype=np.float64) * focal
    box = [width * (0.5 - fraction / 2), height * (0.5 - fraction / 2),
           width * (0.5 + fraction / 2), height * (0.5 + fraction / 2)]
    result = measure_object_detailed(
        base, box, k, fraction=1.0, percentile=percentile, min_valid_ratio=0.5)
    if result is None:
        return None, 0.0, 0
    measurement, quality = result
    return measurement.z, quality.valid_ratio, quality.sample_count


def summarize(samples):
    values = np.asarray([item for item in samples if item is not None and np.isfinite(item)])
    if not values.size:
        return None
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) * 1.4826
    return {"median": median, "mad": mad, "count": int(values.size)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/default_config.yaml")
    parser.add_argument("--depth-device", default="CPU", choices=("CPU", "GPU", "AUTO"))
    parser.add_argument("--source", default="0", help="камерын дугаар эсвэл видеоны зам")
    parser.add_argument("--distances", default="0.5,1.0,1.5,2.0,2.5,3.0",
                        help="бодит reference зайнууд метрээр, таслалаар")
    parser.add_argument("--frames", type=int, default=30, help="зай тус бүрийн fresh кадр")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--validation-every", type=int, default=4,
                        help="хэдэн зай тутамд нэгийг validation болгох (0 = бүгд train)")
    parser.add_argument("--output", type=Path, required=True, help="нэгтгэсэн CSV")
    parser.add_argument("--raw-output", type=Path, default=None,
                        help="бүх кадрын түүхий CSV (заавал бус)")
    parser.add_argument("--non-interactive", action="store_true",
                        help="Enter хүлээхгүй (видео туршилтад)")
    args = parser.parse_args()
    try:
        distances = [float(part) for part in args.distances.split(",") if part.strip()]
    except ValueError:
        parser.exit(1, "reference зайнууд тоо байна.")
    if not distances or any(not np.isfinite(d) or d <= 0 for d in distances):
        parser.exit(1, "reference зайнууд эерэг байна.")
    if args.frames < 1:
        parser.exit(1, "--frames эерэг байна.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    depth_config = {**config["depth"], "backend": "openvino",
                    "device": args.depth_device}
    if config["depth"].get("ir_path"):
        ir_path = Path(config["depth"]["ir_path"])
        depth_config["ir_path"] = str(ir_path if ir_path.is_absolute() else ROOT / ir_path)
    depth_config["depth_every_n_frames"] = 1
    depth_config["depth_scale"] = 1.0
    source = int(args.source) if str(args.source).isdecimal() else str(args.source)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        parser.exit(1, f"Эх сурвалж нээгдсэнгүй: {args.source}")
    estimator = DepthEstimator(depth_config)
    focal_config = config["depth"]
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    intrinsics = yaml.safe_load((ROOT / config["intrinsics"]).read_text(encoding="utf-8")) \
        if config.get("intrinsics") else None
    if intrinsics and intrinsics.get("calibrated"):
        sx = width / intrinsics["width"]
        k = Intrinsics(intrinsics["fx"] * sx, intrinsics["fy"] * sx,
                       (intrinsics["cx"] + 0.5) * sx - 0.5,
                       (intrinsics["cy"] + 0.5) * sx - 0.5)
    else:
        hfov = 60.0
        fx = width / (2 * np.tan(np.radians(hfov) / 2))
        k = Intrinsics(fx, fx, width / 2, height / 2)
    summary_rows, raw_rows = [], []
    frame_index = 0
    try:
        for warmup in range(args.warmup):
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Warmup кадр уншигдсангүй.")
            estimator.estimate_raw(frame, frame_index)
            frame_index += 1
        for order, reference in enumerate(distances, start=1):
            if not args.non_interactive:
                print(f"Target-ийг {reference:.3f} м зайд байрлуулаад Enter дарна уу…")
                input()
            split = ("validation" if args.validation_every > 0
                     and order % args.validation_every == 0 else "train")
            samples, valid_ratios, counts = [], [], []
            for _ in range(args.frames):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("Кадр уншигдсангүй (эх сурвалж дууссан).")
                raw = estimator.estimate_raw(frame, frame_index)
                focal = relative_focal_scale(focal_config, k.fx, raw.shape[1])
                z, valid_ratio, count = center_roi_raw(raw, k, focal_config)
                stamp = time.time()
                raw_rows.append({
                    "distance_label": f"{order}-{reference:.3f}m", "frame_index": frame_index,
                    "timestamp_s": f"{stamp:.3f}", "reference_m": f"{reference:.4f}",
                    "split": split, "raw_m": "" if z is None else f"{z:.6f}",
                    "valid_ratio": f"{valid_ratio:.4f}", "sample_count": count,
                    "focal_factor": f"{focal:.6f}",
                })
                if z is not None:
                    samples.append(z)
                    valid_ratios.append(valid_ratio)
                    counts.append(count)
                frame_index += 1
            stats = summarize(samples)
            if stats is None:
                print(f"{reference:.3f} м: хүчинтэй гүн алга, алгаслаа.")
                continue
            summary_rows.append({
                "raw_m": f"{stats['median']:.6f}", "reference_m": f"{reference:.4f}",
                "weight": stats["count"], "reference_uncertainty_m": "0.002",
                "label": f"{reference:.3f} m", "split": split,
                "mad_m": f"{stats['mad']:.6f}",
                "valid_ratio": f"{float(np.mean(valid_ratios)):.4f}",
                "sample_count": stats["count"],
            })
            print(f"{reference:.3f} м: raw median {stats['median']:.4f} м, "
                  f"MAD {stats['mad'] * 1000:.1f} мм, n={stats['count']}, split={split}")
    except (ValueError, OSError, KeyboardInterrupt) as exc:
        print(f"Зогслоо: {exc}")
    finally:
        capture.release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "raw_m", "reference_m", "weight", "reference_uncertainty_m", "label",
            "split", "mad_m", "valid_ratio", "sample_count"))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Нэгтгэсэн CSV: {args.output} ({len(summary_rows)} бие даасан зай)")
    if args.raw_output is not None:
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)
        with args.raw_output.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=(
                "distance_label", "frame_index", "timestamp_s", "reference_m", "split",
                "raw_m", "valid_ratio", "sample_count", "focal_factor"))
            writer.writeheader()
            writer.writerows(raw_rows)
        print(f"Түүхий кадрын CSV: {args.raw_output} ({len(raw_rows)} кадр)")


if __name__ == "__main__":
    main()
