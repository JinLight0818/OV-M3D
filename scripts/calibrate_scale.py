#!/usr/bin/env python3
"""Олон зайн CSV ажиглалтаас scale/affine профайл фит хийж, holdout-оор шалгана.

CSV багана: raw_m, reference_m, заавал бус weight, reference_uncertainty_m,
label, split (train эсвэл validation).
"""

import csv
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.scale_calibration import (
    ScaleObservation,
    build_profile,
    calibrate_scale,
    save_profile,
)


def load_observations(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            rows.append(ScaleObservation(
                raw_m=float(row["raw_m"]),
                reference_m=float(row["reference_m"]),
                weight=float(row.get("weight") or 1.0),
                reference_uncertainty_m=float(row.get("reference_uncertainty_m") or 0.0),
                label=str(row.get("label") or ""),
                split=str(row.get("split") or "train").strip().lower(),
            ))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True, help="ажиглалтын CSV")
    parser.add_argument("--output", type=Path, required=True, help="профайл YAML")
    parser.add_argument("--method", default="huber",
                        choices=("huber", "weighted_ls", "median_ratio"))
    parser.add_argument("--no-affine", action="store_true",
                        help="зөвхөн scale загвар тохируулна")
    parser.add_argument("--source", default="")
    parser.add_argument("--lens", default="")
    parser.add_argument("--resolution", default="")
    parser.add_argument("--model-id", default="")
    parser.add_argument("--model-hash", default="")
    parser.add_argument("--reference-uncertainty-m", type=float, default=0.0)
    parser.add_argument("--metadata", default="{}", help="нэмэлт JSON metadata")
    args = parser.parse_args()
    try:
        observations = load_observations(args.observations)
        result = calibrate_scale(
            observations, method=args.method, include_affine=not args.no_affine)
        metadata = json.loads(args.metadata)
        if not isinstance(metadata, dict):
            raise ValueError("--metadata JSON object байна.")
        profile = build_profile(
            result, source=args.source, lens=args.lens, resolution=args.resolution,
            model_id=args.model_id, model_hash=args.model_hash,
            reference_uncertainty_m=args.reference_uncertainty_m, metadata=metadata)
        save_profile(args.output, profile)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Алдаа: {exc}\n")
    validation = result.validation
    print(
        f"{result.fit.model} ({result.fit.method}): a={result.fit.a:.6f}, "
        f"b={result.fit.b * 1000:.2f} мм, train n={result.fit.train_count}, "
        f"train RMSE={result.fit.residual_rms_m * 1000:.1f} мм")
    print(
        f"holdout n={validation.count}, bias={validation.bias_m * 1000:.1f} мм, "
        f"MAE={validation.mae_m * 1000:.1f} мм, RMSE={validation.rmse_m * 1000:.1f} мм, "
        f"p95={validation.p95_abs_m * 1000:.1f} мм, Emax={validation.max_abs_m * 1000:.1f} мм, "
        f"coverage={validation.coverage * 100:.0f}%")
    print(f"usable={profile.usable_range_m}, extrapolation={profile.extrapolation}, "
          f"validated={profile.validated}, id={profile.calibration_id}")
    print(f"Профайл хадгалагдлаа: {args.output}")


if __name__ == "__main__":
    main()
