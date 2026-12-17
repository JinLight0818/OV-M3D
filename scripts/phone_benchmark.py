#!/usr/bin/env python3
"""Phone RGB-only benchmark artifact builder (offline replay fixture + honest UNVERIFIED status)."""

import csv
import json
import os
import platform
import sys
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import rgbd_benchmark as bench
from scripts.phone_reference_capture import TRIAL_COLUMNS
from src.calibration.scale_calibration import (
    load_profile as load_scale_profile,
)
from src.calibration.scale_calibration import (
    relative_uncertainty,
)
from src.models.depth_estimator import DepthEstimator


def compute_pixel_stats(config, profile_path, *, device="GPU", stride=4, max_frames=None):
    """Re-run RGB-only depth on TUM desk2 replay for error distribution + interval coverage."""
    manifest = json.loads((ROOT / "data/benchmark/video_manifest.json").read_text(encoding="utf-8"))
    entry = next(item for item in manifest["entries"] if item["id"] == "tum_freiburg1_desk2")
    seq_root = bench._resolve(entry["extracted_local"])
    if not seq_root.is_dir():
        raise ValueError(f"TUM desk2 sequence байхгүй: {seq_root}")
    pairs = bench.select_split(bench.load_tum_sequence(seq_root), "holdout", stride=5)
    if max_frames:
        pairs = pairs[:max_frames]
    profile = load_scale_profile(profile_path)
    depth_cfg, _ = bench._model_configs(config, device, "none")
    estimator = DepthEstimator(depth_cfg)
    first = bench.read_image(seq_root / pairs[0]["rgb_path"])
    for index in range(3):
        estimator.reset()
        estimator.estimate_raw(first, index)
    estimator.reset()
    errors = []
    preds = []
    total_pixels = 0
    for index, pair in enumerate(pairs):
        rgb = bench.read_image(seq_root / pair["rgb_path"])
        ref = bench.load_reference_depth(seq_root / pair["depth_path"], size=rgb.shape[:2])
        estimator.reset()
        raw = estimator.estimate_raw(rgb, index)
        pred = profile.apply(raw)
        valid = (np.isfinite(pred) & (pred > 0) & np.isfinite(ref)
                 & (ref >= 0.3) & (ref <= 5.0))
        total_pixels += int(np.sum(valid))
        sample_mask = np.zeros_like(valid)
        sample_mask[::int(stride), ::int(stride)] = True
        mask = valid & sample_mask
        p = pred[mask].astype(np.float64)
        r = ref[mask].astype(np.float64)
        errors.append(p - r)
        preds.append(p)
    error = np.concatenate(errors) if errors else np.asarray([])
    pred_all = np.concatenate(preds) if preds else np.asarray([])
    absolute = np.abs(error)
    rmse = float(np.sqrt(np.mean(error ** 2))) if error.size else 0.0
    global_sigma = float(profile.validation.get("rmse_m", rmse))
    rel_sigma = relative_uncertainty(profile)
    histogram_counts, histogram_edges = np.histogram(
        np.clip(absolute, 0, 2.0), bins=40, range=(0.0, 2.0)) if error.size else ([], [])
    stats = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": "tum_freiburg1_desk2",
        "evaluation_kind": "offline_replay_fixture_not_phone",
        "phone_recorded": False,
        "note": "RGB-only model replay; reference depth used only by offline evaluator; not physical phone accuracy.",
        "frames": len(pairs),
        "sampled_pixels": int(error.size),
        "valid_pixels_total": total_pixels,
        "stride": int(stride),
        "sampled_metrics": {
            "bias_m": float(np.mean(error)) if error.size else None,
            "mae_m": float(np.mean(absolute)) if error.size else None,
            "rmse_m": rmse if error.size else None,
            "median_abs_m": float(np.median(absolute)) if error.size else None,
            "p95_abs_m": float(np.percentile(absolute, 95)) if error.size else None,
            "emax_m": float(np.max(absolute)) if error.size else None,
        },
        "uncertainty_calibration": {
            "global_sigma_m": global_sigma,
            "relative_sigma": rel_sigma,
            "global_1sigma_coverage": float(np.mean(absolute <= global_sigma)) if error.size else None,
            "global_2sigma_coverage": float(np.mean(absolute <= 2 * global_sigma)) if error.size else None,
            "relative_1sigma_coverage": float(np.mean(absolute <= rel_sigma * pred_all)) if error.size else None,
            "relative_2sigma_coverage": float(np.mean(absolute <= 2 * rel_sigma * pred_all)) if error.size else None,
            "production_1sigma_coverage": (float(np.mean(
                absolute <= np.sqrt((rel_sigma * pred_all) ** 2 + global_sigma ** 2)))
                if error.size else None),
            "production_2sigma_coverage": (float(np.mean(
                absolute <= 2 * np.sqrt((rel_sigma * pred_all) ** 2 + global_sigma ** 2)))
                if error.size else None),
            "production_interval": "sqrt((relative_sigma*pred)^2 + validation_rmse^2)",
            "nominal_1sigma": 0.6827, "nominal_2sigma": 0.9545,
        },
        "absolute_error_histogram": {
            "edges_m": [float(v) for v in histogram_edges],
            "counts": [int(v) for v in histogram_counts],
            "clip_max_m": 2.0,
        },
        "model": estimator.metadata,
        "profile_id": profile.calibration_id,
    }
    return stats


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return list(reader), reader.fieldnames or []


def _write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _make_plots(out_dir, baseline, final, pixel_stats, pipeline_summary,
                latency_bench, frame_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    title_suffix = "offline RGB replay fixture (NOT phone-recorded)"
    # error vs distance
    bins = list(final["metrics"]["distance_bins"].keys())
    base_mae = [(baseline["metrics"]["distance_bins"][key]["mae_m"] * 1000
                 if baseline["metrics"]["distance_bins"][key]["mae_m"] is not None else np.nan)
                for key in bins]
    final_mae = [(final["metrics"]["distance_bins"][key]["mae_m"] * 1000
                  if final["metrics"]["distance_bins"][key]["mae_m"] is not None else np.nan)
                 for key in bins]
    counts = [final["metrics"]["distance_bins"][key]["count"] for key in bins]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(bins)); width = 0.38
    ax.bar(x - width / 2, base_mae, width, label="baseline raw", color="#6c757d")
    ax.bar(x + width / 2, final_mae, width, label="final calibrated", color="#1f628c")
    for i, count in enumerate(counts):
        ax.text(i, max(np.nanmax([base_mae[i], final_mae[i]]), 0) + 15, f"n={count}",
                ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{key} m" for key in bins])
    ax.set_ylabel("Mean absolute error (mm)"); ax.set_xlabel("Reference depth bin (m)")
    ax.set_title(f"RGB-only replay depth error vs distance — {title_suffix}")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, "Source: TUM RGB-D freiburg1_desk2 holdout (CC BY 4.0) | 127 frames | "
             "reference: Kinect depth 0.3-5.0 m | physical phone UNVERIFIED", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / "error_vs_distance.png", dpi=140)
    plt.close(fig)
    # error distribution
    hist = pixel_stats["absolute_error_histogram"]
    centers = [(float(a) + float(b)) / 2 * 1000 for a, b in zip(hist["edges_m"][:-1], hist["edges_m"][1:])]
    widths = [(float(b) - float(a)) * 1000 for a, b in zip(hist["edges_m"][:-1], hist["edges_m"][1:])]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(centers, hist["counts"], width=widths, color="#1f628c", alpha=0.85)
    ax.set_yscale("log"); ax.set_xlabel("Absolute depth error (mm, clipped at 2000 mm)")
    ax.set_ylabel("Sampled pixel count (log)")
    ax.set_title(f"Absolute error distribution — {title_suffix}")
    m = pixel_stats["sampled_metrics"]
    ax.axvline(m["mae_m"] * 1000, color="#c97932", linestyle="--",
               label=f"MAE {m['mae_m'] * 1000:.1f} mm")
    ax.axvline(m["p95_abs_m"] * 1000, color="#b02a37", linestyle="--",
               label=f"p95 {m['p95_abs_m'] * 1000:.1f} mm")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, f"Source: TUM desk2 RGB-only replay, {pixel_stats['frames']} frames, "
             f"{pixel_stats['sampled_pixels']} sampled pixels (stride {pixel_stats['stride']}) | "
             "reference depth evaluator-only", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / "error_distribution.png", dpi=140)
    plt.close(fig)
    # uncertainty calibration
    uq = pixel_stats["uncertainty_calibration"]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["production ±1σ", "production ±2σ", "global ±1σ", "global ±2σ",
              "relative ±1σ", "relative ±2σ"]
    empirical = [uq["production_1sigma_coverage"], uq["production_2sigma_coverage"],
                 uq["global_1sigma_coverage"], uq["global_2sigma_coverage"],
                 uq["relative_1sigma_coverage"], uq["relative_2sigma_coverage"]]
    nominal = [0.6827, 0.9545, 0.6827, 0.9545, 0.6827, 0.9545]
    x = np.arange(len(labels)); width = 0.38
    ax.bar(x - width / 2, nominal, width, label="nominal", color="#6c757d")
    ax.bar(x + width / 2, empirical, width, label="empirical (replay)", color="#1f628c")
    for i, value in enumerate(empirical):
        ax.text(i + width / 2, value + 0.02, f"{value * 100:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.1)
    ax.set_ylabel("Fraction of sampled pixels within interval")
    ax.set_title(f"Uncertainty interval coverage — {title_suffix}")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, f"production σ=sqrt((relative {uq['relative_sigma']:.3f}*z)^2 + "
             f"validation RMSE {uq['global_sigma_m'] * 1000:.1f} mm^2) | TUM desk2 replay | "
             "physical phone UNVERIFIED", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "uncertainty_calibration.png", dpi=140); plt.close(fig)
    # latency / FPS
    stages = ["detector", "depth", "e2e"]
    p50 = [pipeline_summary["latency_ms"][name]["p50"] for name in stages]
    p95 = [pipeline_summary["latency_ms"][name]["p95"] for name in stages]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(stages)); width = 0.36
    ax.bar(x - width / 2, p50, width, label="p50 (ms)", color="#1f628c")
    ax.bar(x + width / 2, p95, width, label="p95 (ms)", color="#c97932")
    for i in range(len(stages)):
        ax.text(i - width / 2, p50[i] + 2, f"{p50[i]:.1f}", ha="center", fontsize=8)
        ax.text(i + width / 2, p95[i] + 2, f"{p95[i]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["detector", "depth", "end-to-end/frame"])
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Phone RGB-only replay stage latency — {title_suffix}")
    groups = latency_bench.get("groups", {})
    note = "; ".join(f"{key}: {value['median_combined_fps']:.2f} FPS"
                     for key, value in groups.items())
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, f"Replay processing {pipeline_summary['frames']['processed_fps']:.2f} FPS | "
             f"concurrent TUM video: {note} | NOT live phone FPS", fontsize=7)
    fig.tight_layout(rect=(0, 0.035, 1, 1)); fig.savefig(out / "latency_fps.png", dpi=140)
    plt.close(fig)
    # temporal stability
    base = [row for row in frame_rows if row.get("run") == "baseline" and row.get("mae_m")]
    final_rows = [row for row in frame_rows if row.get("run") == "final" and row.get("mae_m")]
    fig, ax = plt.subplots(figsize=(10, 5))
    for rows, label, color in ((base, "baseline raw", "#6c757d"),
                               (final_rows, "final calibrated", "#1f628c")):
        ax.plot([float(row["rgb_timestamp_s"]) for row in rows],
                [float(row["mae_m"]) * 1000 for row in rows], label=label, color=color, linewidth=1)
    ax.set_xlabel("RGB timestamp (s)"); ax.set_ylabel("Per-frame MAE (mm)")
    ax.set_title(f"Temporal stability — {title_suffix}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.text(0.01, 0.01, "Source: TUM desk2 replay holdout, every 5th frame | "
             "NOT live phone stability | no temporal filtering", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "temporal_stability.png", dpi=140); plt.close(fig)
    return sorted(str(path) for path in out.glob("*.png"))


def build_artifacts(*, compute_stats=True, device="GPU"):
    phone_dir = ROOT / "results/phone_benchmark"
    bench_dir = ROOT / "results/benchmark"
    phone_dir.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((bench_dir / "baseline_metrics.json").read_text(encoding="utf-8"))
    final = json.loads((bench_dir / "final_metrics.json").read_text(encoding="utf-8"))
    replay_summary = json.loads(
        (phone_dir / "replay/pipeline_summary.json").read_text(encoding="utf-8"))
    latency_bench = json.loads(
        (bench_dir / "video_latency_bench.json").read_text(encoding="utf-8"))
    main_manifest = json.loads((ROOT / "data/phone_benchmark/manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "data/phone_benchmark/protocol.json").read_text(encoding="utf-8"))
    provenance = {
        "evaluation_kind": "offline_replay_fixture_not_phone",
        "phone_recorded": False,
        "physical_phone_holdout": "UNVERIFIED",
        "reference_depth_used_in_runtime": False,
        "external_depth_sensor_used": False,
        "source": "TUM RGB-D freiburg1_desk2 RGB replay through RGB-only pipeline (historical holdout; not phone-recorded)",
        "phone_manifest": "data/phone_benchmark/manifest.json",
        "protocol": "data/phone_benchmark/protocol.json",
        "phone_replay_summary": "results/phone_benchmark/replay/pipeline_summary.json",
    }
    baseline_out = dict(baseline)
    final_out = dict(final)
    baseline_out.update({"provenance": provenance,
                         "phone_replay_pipeline": {
                             "profile_compatible": replay_summary["profile_compatible"],
                             "frames": replay_summary["frames"],
                             "latency_ms": replay_summary["latency_ms"],
                             "status_counts": replay_summary["status_counts"],
                             "label_counts": replay_summary["label_counts"]}})
    final_out.update({"provenance": provenance,
                      "phone_replay_pipeline": baseline_out["phone_replay_pipeline"]})
    (phone_dir / "baseline_metrics.json").write_text(
        json.dumps(baseline_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (phone_dir / "final_metrics.json").write_text(
        json.dumps(final_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    frame_rows, frame_fields = _read_csv(bench_dir / "per_frame.csv")
    extra = {"source_kind": "replay_fixture_not_phone", "phone_recorded": False,
             "reference_depth_used_in_runtime": False, "units": "m"}
    for row in frame_rows:
        row.update(extra)
    _write_csv(phone_dir / "per_frame.csv", frame_rows, frame_fields + list(extra))
    object_rows, object_fields = _read_csv(bench_dir / "per_object.csv")
    for row in object_rows:
        row.update(extra)
    _write_csv(phone_dir / "per_object.csv", object_rows, object_fields + list(extra))
    trial_row = {key: "" for key in TRIAL_COLUMNS}
    trial_row.update({
        "trial_id": "physical-phone-holdout-001", "session_id": "unverified",
        "split": "holdout", "status": "UNVERIFIED",
        "reason": ("No physical iPhone attached (lsusb has no Apple device, usbmuxd inactive, "
                   "no iproxy/idevice_id, no reachable DroidCam) — physical reference trial not collected."),
        "measurement_type": "axial_z", "reference_instrument": "ruler",
    })
    _write_csv(phone_dir / "per_trial.csv", [trial_row], TRIAL_COLUMNS)
    if compute_stats:
        config = yaml.safe_load((ROOT / "config/default_config.yaml").read_text(encoding="utf-8"))
        pixel_stats = compute_pixel_stats(
            config, ROOT / "results/benchmark/final_profile.yaml", device=device)
    else:
        pixel_stats = json.loads(
            (phone_dir / "pixel_error_stats.json").read_text(encoding="utf-8"))
    (phone_dir / "pixel_error_stats.json").write_text(
        json.dumps(pixel_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    environment = json.loads((bench_dir / "benchmark_environment.json").read_text(encoding="utf-8"))
    environment.update({
        "created_at_utc": datetime.now(UTC).isoformat(),
        "phone_benchmark_provenance": provenance,
        "phone_connection_probe": main_manifest["phone_connection_probe_2026_12_17"],
        "phone_replay_pipeline": {
            "source": replay_summary["source"],
            "profile_compatible": replay_summary["profile_compatible"],
            "profile_reason": replay_summary["profile_reason"],
            "frames": replay_summary["frames"],
            "latency_ms": replay_summary["latency_ms"],
            "status_counts": replay_summary["status_counts"],
            "label_counts": replay_summary["label_counts"],
            "model": replay_summary["model"],
            "intrinsics": replay_summary["intrinsics"],
        },
        "phone_protocol_status": protocol["physical_reference_protocol"]["current_status"],
        "host": {"platform": platform.platform(), "load_average":
                 (list(os.getloadavg()) if hasattr(os, "getloadavg") else None)},
    })
    (phone_dir / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plots = _make_plots(phone_dir, baseline, final, pixel_stats, replay_summary,
                        latency_bench, frame_rows)
    return {
        "artifacts": [str(path.relative_to(ROOT)) for path in sorted(phone_dir.glob("*"))
                      if path.is_file()],
        "plots": [str(Path(path).relative_to(ROOT)) for path in plots],
        "provenance": provenance,
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="GPU", choices=("CPU", "GPU", "AUTO"))
    parser.add_argument("--no-pixel-stats", action="store_true")
    args = parser.parse_args(argv)
    result = build_artifacts(compute_stats=not args.no_pixel_stats, device=args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
