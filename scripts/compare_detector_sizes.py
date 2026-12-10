#!/usr/bin/env python3
"""Compare available detector IR sizes on a folder of images.

For each IR, reports detection count per class, mean confidence and average
latency. Missing model/image folders or broken models are skipped cleanly.
This script never opens a camera or a GUI and needs no torch/ultralytics.
"""

import json
import sys
import time
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.media.media_source import IMAGE_SUFFIXES, read_image
from src.models.detector import Detector


def _resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _model_paths(models: Path):
    paths = []
    default = models / "detector.xml"
    if default.is_file():
        paths.append(default)
    paths.extend(sorted(models.glob("detector_*.xml")))
    return list(dict.fromkeys(paths))


def _precision(model):
    try:
        value = model.runtime.compiled.get_property("INFERENCE_PRECISION_HINT")
        return str(getattr(value, "get_type_name", lambda: value)())
    except Exception:
        return "?"


def _images(directory: Path, limit: int):
    if not directory.is_dir():
        return []
    paths = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    return paths[:max(1, limit)]


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "assets" / "docs",
                        help="Зургийн хавтас (default: assets/docs)")
    parser.add_argument("--models", type=Path, default=ROOT / "models",
                        help="detector*.xml хавтас (default: models)")
    parser.add_argument("--limit", type=int, default=50,
                        help="Хамгийн ихдээ хэдэн зураг (default: 50)")
    parser.add_argument("--config", type=Path,
                        default=ROOT / "config" / "default_config.yaml")
    args = parser.parse_args(argv)
    if not args.config.is_file():
        parser.error(f"Тохиргоо олдсонгүй: {args.config}")
    if args.limit < 1:
        parser.error("--limit эерэг бүхэл тоо байна.")
    models = _model_paths(args.models)
    images = _images(args.images, args.limit)
    if not models:
        print(f"Detector IR олдсонгүй: {args.models}. Алгаслаа.", file=sys.stderr)
        return 0
    if not images:
        print(f"Зураг олдсонгүй: {args.images}. Алгаслаа.", file=sys.stderr)
        return 0

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = dict(config.get("detector", {}))
    loaded = []
    for path in images:
        try:
            loaded.append(read_image(path))
        except Exception as exc:
            print(f"Зураг алгаслаа {path.name}: {exc}", file=sys.stderr)
    if not loaded:
        print("Уншигдах зураг байхгүй. Алгаслаа.", file=sys.stderr)
        return 0

    print(f"Images: {len(loaded)} · models: {len(models)}")
    for model_path in models:
        labels = model_path.with_suffix(".labels.json")
        if not labels.is_file():
            print(f"SKIP {model_path.name}: labels sidecar байхгүй")
            continue
        try:
            labels_list = json.loads(labels.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"SKIP {model_path.name}: labels sidecar уншигдсангүй")
            continue
        prompts = [name for name in base.get("prompts", ()) if name in labels_list]
        if not prompts:
            prompts = labels_list[:3]
        detector_config = dict(base)
        detector_config.update({
            "backend": "openvino",
            "device": "CPU",
            "ir_path": str(model_path),
            "dynamic_fallback": False,
            "detector_every_n_frames": 1,
            "prompts": prompts,
        })
        try:
            detector = Detector(detector_config)
        except Exception as exc:
            print(f"SKIP {model_path.name}: {type(exc).__name__}: {exc}")
            continue
        counts = Counter()
        confidences = []
        elapsed = 0.0
        for image in loaded:
            started = time.perf_counter()
            detections = detector.detect(image, track=False)
            elapsed += time.perf_counter() - started
            for detection in detections:
                counts[detection.label] += 1
                confidences.append(float(detection.confidence))
        mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
        mean_ms = elapsed * 1000.0 / len(loaded)
        per_class = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
        print(
            f"{model_path.name} input={detector.input_size} "
            f"precision={_precision(detector)} "
            f"detections={sum(counts.values())} [{per_class or 'none'}] "
            f"mean_conf={mean_conf:.3f} latency={mean_ms:.1f} ms/image"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
