#!/usr/bin/env python3
"""Benchmark the real OV-M3D detector and depth model without the GUI.

Examples:
  .venv-export/bin/python scripts/bench_pipeline.py --image assets/docs/indoor_cup_desk.png
  .venv-desktop/bin/python scripts/bench_pipeline.py --video clip.mp4 --depth-device CPU

This script never opens a camera or a Qt window. If an IR model is missing it
prints the export command and exits 1.
"""

import sys
import time
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics.timing import TimingSeries
from src.media.media_source import read_image
from src.models.depth_estimator import DepthEstimator
from src.models.detector import Detector


def _resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _load_frames(image: Path | None, video: Path | None, limit: int):
    frames = []
    if image is not None:
        frames.append(read_image(image))
    elif video is not None:
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Видеог нээж чадсангүй. {video}")
        try:
            while len(frames) < limit:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                frames.append(np.ascontiguousarray(frame))
        finally:
            capture.release()
    if not frames:
        raise ValueError("Шалгах кадр олдсонгүй.")
    return frames


def _print_missing(missing):
    print("Загвар олдсонгүй:", file=sys.stderr)
    for path in missing:
        print(f"  {path}", file=sys.stderr)
    print("\nЭкспортлох команд:", file=sys.stderr)
    print("  .venv-export/bin/python -m src.models.export_openvino", file=sys.stderr)
    print("  # эсвэл: python -m src.models.export_openvino", file=sys.stderr)
    print("Загварын замыг config/default_config.yaml-аас шалгана уу.", file=sys.stderr)


def _summary_line(name, summary):
    return (
        f"{name:9s} mean={summary.mean_ms:7.2f} ms  "
        f"p95={summary.p95_ms:7.2f} ms  {summary.fps:6.2f} FPS"
    )


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Давтан ашиглах зураг")
    source.add_argument("--video", type=Path, help="Видеоноос кадр авч хэмжих")
    parser.add_argument("--frames", type=int, default=30,
                        help="Хэмжих давталтын тоо (default: 30)")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Эхлэхээс өмнөх warmup давталт (default: 3)")
    parser.add_argument("--detector-device", default="CPU",
                        choices=("AUTO", "CPU", "GPU"),
                        help="Detector-ийн OpenVINO төхөөрөмж")
    parser.add_argument("--depth-device", default="CPU",
                        choices=("AUTO", "CPU", "GPU"),
                        help="Гүний OpenVINO төхөөрөмж")
    parser.add_argument("--detector-downscale", type=float, default=1.0,
                        help="Detector-ийн өмнөх 0.25–1.0 жижигрүүлэлт")
    parser.add_argument("--detector-interval", type=int, default=1,
                        help="Detector бүрэн ажиллах кадрын алхам (1–10)")
    parser.add_argument("--config", type=Path,
                        default=ROOT / "config" / "default_config.yaml")
    args = parser.parse_args(argv)
    if not args.image and not args.video:
        parser.error("--image эсвэл --video өгнө үү.")
    if args.frames < 1 or args.warmup < 0:
        parser.error("--frames >= 1, --warmup >= 0 байна.")
    if not 0.25 <= args.detector_downscale <= 1.0:
        parser.error("--detector-downscale 0.25–1.0 байна.")
    if not 1 <= args.detector_interval <= 10:
        parser.error("--detector-interval 1–10 байна.")
    if not args.config.is_file():
        parser.error(f"Тохиргоо олдсонгүй: {args.config}")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    detector_config = dict(config.get("detector", {}))
    depth_config = dict(config.get("depth", {}))
    missing = [
        _resolve_path(detector_config.get("ir_path", ""))
        if detector_config.get("ir_path") else None,
        _resolve_path(depth_config.get("ir_path", ""))
        if depth_config.get("ir_path") else None,
    ]
    missing = [path for path in missing if path is not None and not path.is_file()]
    if missing:
        _print_missing(missing)
        return 1

    detector_config.update({
        "ir_path": str(_resolve_path(detector_config["ir_path"])),
        "backend": "openvino",
        "device": args.detector_device,
        "dynamic_fallback": False,
        "downscale": args.detector_downscale,
        "detector_every_n_frames": args.detector_interval,
    })
    depth_config.update({
        "ir_path": str(_resolve_path(depth_config["ir_path"])),
        "backend": "openvino",
        "device": args.depth_device,
        "depth_scale": 1.0,
        "depth_every_n_frames": 1,
    })

    try:
        frames = _load_frames(args.image, args.video, max(args.frames, 1))
        detector = Detector(detector_config)
        depth = DepthEstimator(depth_config)
    except Exception as exc:
        print(f"Benchmark эхлүүлж чадсангүй: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    detector_stats = TimingSeries(1000)
    depth_stats = TimingSeries(1000)
    detector.reset()
    for index in range(args.warmup):
        frame = frames[index % len(frames)]
        detector.detect(frame, track=True)
        depth.estimate_raw(frame, index + 1)
    for index in range(args.frames):
        frame = frames[index % len(frames)]
        started = time.perf_counter()
        detector.detect(frame, track=True)
        detector_stats.add((time.perf_counter() - started) * 1000.0)
        started = time.perf_counter()
        depth.estimate_raw(frame, args.warmup + index + 1)
        depth_stats.add((time.perf_counter() - started) * 1000.0)

    combined_fps = 0.0
    try:
        detector.reset()
        depth.reset()
        barrier = Barrier(2)
        errors = []

        def run_detector():
            try:
                barrier.wait(timeout=10)
                for index in range(args.frames):
                    detector.detect(frames[index % len(frames)], track=True)
            except Exception as exc:  # benchmark boundary: report and fail clearly
                errors.append(f"detector: {type(exc).__name__}: {exc}")

        def run_depth():
            try:
                barrier.wait(timeout=10)
                for index in range(args.frames):
                    depth.estimate_raw(
                        frames[index % len(frames)],
                        args.warmup + args.frames + index + 1,
                    )
            except Exception as exc:  # benchmark boundary
                errors.append(f"depth: {type(exc).__name__}: {exc}")

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_detector), pool.submit(run_depth)]
            for future in futures:
                future.result()
        elapsed = max(1e-6, time.perf_counter() - started)
        if errors:
            print("Concurrent benchmark failed: " + "; ".join(errors), file=sys.stderr)
        else:
            combined_fps = args.frames / elapsed
    except Exception as exc:
        print(f"Concurrent benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    detector_actual = detector.device_label
    depth_actual = depth.device
    print(f"Detector requested: {args.detector_device} · actual: {detector_actual}")
    print(f"Depth requested: {args.depth_device} · actual: {depth_actual}")
    if detector.fallback_reason:
        print(f"Detector fallback: {detector.fallback_reason}")
    if depth.fallback_reason:
        print(f"Depth fallback: {depth.fallback_reason}")
    print(_summary_line("Detector", detector_stats.summary()))
    print(_summary_line("Depth", depth_stats.summary()))
    print(f"Combined pipeline: {combined_fps:6.2f} FPS (concurrent, {args.frames} frames)")
    print(
        f"Frames: {len(frames)} source, {args.frames} measured, "
        f"{args.warmup} warmup; detector interval {args.detector_interval}, "
        f"downscale {args.detector_downscale:.2f}×"
    )
    print("Энэ нь зөвхөн inference-ийн хурд; кабель/Wi-Fi хоцролтыг HUD-ийн "
          "frame age болон MANUAL_CHECKS-аар харьцуулна уу.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
