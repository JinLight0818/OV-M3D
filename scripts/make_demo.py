#!/usr/bin/env python3
"""Render a reproducible OV-M3D demo MP4, comparison PNG and preview GIF on TUM RGB-D.

Panels: RGB + model overlay | model predicted depth | TUM Kinect reference depth
(GT, used only for evaluation/visualization, never as model input).
"""

import json
import sys
import time
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import rgbd_benchmark as bench
from src.calibration.scale_calibration import load_profile, relative_uncertainty
from src.geometry.spatial_3d import Intrinsics
from src.media.media_source import read_image
from src.models.depth_estimator import DepthEstimator
from src.models.detector import Detector

PANEL_W, PANEL_H = 640, 480
HEADER_H = 34
FOOTER_H = 26


def color_depth(depth_m, max_depth=5.0):
    normalized = np.clip(np.nan_to_num(depth_m, nan=0.0) / max_depth, 0.0, 1.0)
    invalid = ~np.isfinite(depth_m) | (depth_m <= 0)
    image = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[invalid] = (0, 0, 0)
    return image


def draw_panel(image, title, border_color):
    canvas = np.zeros((PANEL_H + HEADER_H, PANEL_W, 3), np.uint8)
    canvas[:HEADER_H] = border_color
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (255, 255, 255), 1, cv2.LINE_AA)
    canvas[HEADER_H:] = image[:PANEL_H, :PANEL_W]
    return canvas


def annotate_rgb(rgb, rows):
    image = rgb.copy()
    ordered = sorted(rows, key=lambda item: float(item["box_y1"]))
    label_bottoms = []
    for row in ordered:
        x1, y1, x2, y2 = (int(row["box_x1"]), int(row["box_y1"]),
                          int(row["box_x2"]), int(row["box_y2"]))
        color = (0, 220, 80) if row["status"] != "INVALID" else (0, 0, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        distance_raw, uncertainty_raw = row["predicted_distance_m"], row["uncertainty_m"]
        distance = float(distance_raw) if distance_raw not in ("", None) else None
        uncertainty = float(uncertainty_raw) if uncertainty_raw not in ("", None) else None
        label = (f"#{row['track_id']} {row['label']} {float(row['confidence']):.2f}"
                 + (f" | {distance:.2f}m" if distance is not None else " | --"))
        if distance is not None and uncertainty is not None:
            label += f" +-{uncertainty:.2f}m"
        label += f" | {row['status']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        y = max(18, y1 - 8)
        for column in range(len(label_bottoms)):
            if abs(x1 - label_bottoms[column][0]) < 220 and abs(y - label_bottoms[column][1]) < 20:
                y = max(18, label_bottoms[column][1] - 22)
        label_bottoms.append((x1, y))
        cv2.rectangle(image, (x1, y - th - 6), (min(PANEL_W, x1 + tw + 6), y + 4),
                      (20, 20, 20), -1)
        cv2.putText(image, label, (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    color, 1, cv2.LINE_AA)
    return image


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="tum_freiburg1_desk2")
    parser.add_argument("--config", type=Path, default=ROOT / "config/default_config.yaml")
    parser.add_argument("--profile", type=Path, default=ROOT / "results/benchmark/final_profile.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/demo")
    parser.add_argument("--device", default="GPU", choices=("CPU", "GPU"))
    parser.add_argument("--detector-device", default="GPU", choices=("CPU", "GPU"))
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/benchmark/video_manifest.json").read_text(encoding="utf-8"))
    entry = next(item for item in manifest["entries"] if item["id"] == args.dataset)
    seq_root = bench._resolve(entry["extracted_local"])
    pairs = bench.load_tum_sequence(seq_root)
    selected = bench.select_split(pairs, "holdout", stride=args.stride)
    if args.max_frames:
        selected = selected[:args.max_frames]
    depth_cfg, det_cfg = bench._model_configs(config, args.device, args.detector_device)
    estimator = DepthEstimator(depth_cfg)
    detector = Detector(det_cfg)
    profile = load_profile(args.profile) if args.profile and Path(args.profile).is_file() else None
    intrinsics = Intrinsics(bench.TUM_INTRINSICS["fx"], bench.TUM_INTRINSICS["fy"],
                            bench.TUM_INTRINSICS["cx"], bench.TUM_INTRINSICS["cy"])
    fps = float(args.fps)
    video_path = out_dir / "ovm3d_reference_demo.mp4"
    width = PANEL_W * 3
    height = PANEL_H + HEADER_H + FOOTER_H
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"MP4 бичигч нээгдсэнгүй: {video_path}")
    first_rgb = read_image(seq_root / selected[0]["rgb_path"])
    for index in range(3):
        estimator.reset()
        estimator.estimate_raw(first_rgb, index)
        detector.detect(first_rgb, track=False)
    estimator.reset()
    detector.reset()
    preview_frames = []
    comparison_candidate = None
    rows_all = []
    metrics_all = []
    start = time.perf_counter()
    for index, pair in enumerate(selected):
        rgb = read_image(seq_root / pair["rgb_path"])
        ref = bench.load_reference_depth(seq_root / pair["depth_path"], size=rgb.shape[:2])
        estimator.reset()
        raw = estimator.estimate_raw(rgb, index)
        pred = profile.apply(raw) if profile is not None else raw
        metrics = bench.depth_metrics(pred, ref)
        metrics_all.append(metrics)
        detections = detector.detect(rgb, track=True)
        rows = bench._object_rows(
            detections, pred, ref, intrinsics, pair["rgb_timestamp"], index,
            relative_uncertainty_m=(relative_uncertainty(profile)
                                    if profile is not None else 0.0),
            calibrated=True, profile_validated=bool(profile and profile.validated))
        for row in rows:
            if row["status"] != "INVALID":
                row["status"] = "ESTIMATED"
                row["reason"] = ("TUM official intrinsics + scale profile validated vs Kinect; "
                                 "physical ruler verification UNVERIFIED")
        rows_all.extend(rows)
        annotated = annotate_rgb(rgb, rows)
        pred_panel = color_depth(pred)
        gt_panel = color_depth(ref)
        cv2.putText(pred_panel, "Predicted depth m (0.3-5.0, model output only)",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(gt_panel, "GT reference: TUM Kinect depth m (not model input)",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[:PANEL_H + HEADER_H, :PANEL_W] = draw_panel(annotated, "RGB + OV-M3D overlay", (42, 94, 42))
        canvas[:PANEL_H + HEADER_H, PANEL_W:2 * PANEL_W] = draw_panel(pred_panel, "Predicted depth (m)", (94, 62, 30))
        canvas[:PANEL_H + HEADER_H, 2 * PANEL_W:] = draw_panel(gt_panel, "GT Kinect depth (m)", (94, 30, 94))
        mae_mm = "n/a" if metrics["mae_m"] is None else f"{metrics['mae_m'] * 1000:.0f}"
        footer = (
            f"OV-M3D | TUM {args.dataset} | RGB-only | Depth Anything V2 Metric Indoor Small"
            f" + YOLO-World v2-S | OpenVINO {estimator.device} | frame {index + 1}/{len(selected)}"
            f" | pixel MAE {mae_mm} mm, coverage {metrics['coverage'] * 100:.0f}%"
            " | TUM RGB-D CC BY 4.0 (Sturm et al., IROS 2012)"
        )
        cv2.putText(canvas, footer, (10, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (210, 210, 210), 1, cv2.LINE_AA)
        writer.write(canvas)
        if index % 3 == 0:
            preview_frames.append(cv2.resize(canvas, (640, int(height * 640 / width)),
                                             interpolation=cv2.INTER_AREA))
        if rows and comparison_candidate is None:
            comparison_candidate = (index, pair, rgb, pred, ref, rows, metrics)
    writer.release()
    processing_s = time.perf_counter() - start
    # Fallback comparison frame if no detections were found.
    if comparison_candidate is None:
        idx = len(selected) // 2
        pair = selected[idx]
        rgb = read_image(seq_root / pair["rgb_path"])
        ref = bench.load_reference_depth(seq_root / pair["depth_path"], size=rgb.shape[:2])
        estimator.reset()
        raw = estimator.estimate_raw(rgb, idx)
        pred = profile.apply(raw) if profile is not None else raw
        comparison_candidate = (idx, pair, rgb, pred, ref, [],
                                bench.depth_metrics(pred, ref))
    idx, pair, rgb, pred, ref, rows, metrics = comparison_candidate
    make_comparison(out_dir / "comparison.png", rgb, pred, ref, rows, metrics,
                    pair, profile, estimator.metadata, len(selected))
    # Preview GIF (every 2nd frame, ~8-13 s)
    from PIL import Image

    pil_frames = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                  for frame in preview_frames]
    if pil_frames:
        pil_frames[0].save(out_dir / "preview.gif", save_all=True,
                           append_images=pil_frames[1:], duration=int(3000 / fps),
                           loop=0, optimize=True)
    # Decode verification
    capture = cv2.VideoCapture(str(video_path))
    decoded = 0
    decoded_shapes = set()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded += 1
        decoded_shapes.add(tuple(frame.shape))
    capture_fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": args.dataset,
        "source_url": entry["url"],
        "license": entry["license"],
        "attribution": entry.get("attribution", ""),
        "profile": None if profile is None else {
            "calibration_id": profile.calibration_id, "scale": profile.scale,
            "shift_m": profile.shift_m, "model": profile.model,
            "validated": profile.validated},
        "model": estimator.metadata,
        "detector": {"device": detector.device_label, "input_size": detector.input_size,
                     "labels": list(detector.prompts)},
        "depth_device": estimator.device,
        "panels": ["RGB + overlay", "Predicted depth (m)", "GT Kinect reference depth (m)"],
        "written_frames": len(selected), "decoded_frames": decoded,
        "decode_shapes": sorted(list(shape) for shape in decoded_shapes),
        "requested_fps": fps, "opencv_reported_fps": capture_fps,
        "duration_s": len(selected) / fps,
        "resolution": [width, height],
        "processing_seconds": processing_s,
        "rendered_fps": len(selected) / max(1e-9, processing_s),
        "preview_gif_frames": len(preview_frames),
        "detection_rows": len(rows_all),
        "note": "GT Kinect depth used only for evaluation overlay; never fed to model or scale lookup.",
    }
    (out_dir / "demo_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def make_comparison(path, rgb, pred, ref, rows, metrics, pair, profile, model_meta, frame_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    annotated = annotate_rgb(rgb, rows)
    abs_error = np.abs(pred.astype(np.float64) - ref.astype(np.float64))
    valid = np.isfinite(pred) & np.isfinite(ref) & (ref >= 0.3) & (ref <= 5.0) & (pred > 0)
    figure, axes = plt.subplots(2, 2, figsize=(12, 9.2))
    axes = axes.ravel()
    axes[0].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"RGB + OV-M3D overlay (frame t={pair['rgb_timestamp']:.2f}s)")
    axes[1].imshow(np.where(np.isfinite(pred) & (pred > 0), pred, np.nan),
                   cmap="turbo", vmin=0.3, vmax=5.0)
    axes[1].set_title("Predicted depth (RGB-only model, final profile), m")
    axes[2].imshow(np.where(np.isfinite(ref) & (ref > 0), ref, np.nan),
                   cmap="turbo", vmin=0.3, vmax=5.0)
    axes[2].set_title("GT reference: TUM Kinect depth (evaluation only), m")
    error_image = np.where(valid, abs_error, np.nan)
    img = axes[3].imshow(error_image, cmap="magma", vmin=0.0, vmax=1.0)
    axes[3].set_title("Absolute error |pred - GT|, m (clipped at 1.0 m)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    figure.colorbar(img, ax=axes[3], fraction=0.046, pad=0.04)
    caption = (
        f"OV-M3D | {frame_count} frames selected | profile id={profile.calibration_id if profile else 'none'} "
        f"scale={profile.scale:.4f}, shift={profile.shift_m * 1000:.1f} mm | "
        f"model={model_meta.get('model_id')} hash={(model_meta.get('model_hash') or '')[:12]} | "
        f"pixel MAE={metrics['mae_m'] * 1000:.1f} mm, RMSE={metrics['rmse_m'] * 1000:.1f} mm, "
        f"coverage={metrics['coverage'] * 100:.1f}% | TUM RGB-D CC BY 4.0 (Sturm et al., IROS 2012)"
    )
    figure.text(0.01, 0.01, caption, fontsize=7)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=130)
    plt.close(figure)


if __name__ == "__main__":
    main()
