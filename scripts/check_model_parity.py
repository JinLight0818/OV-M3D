#!/usr/bin/env python3
"""CPU/GPU model parity, IO shape болон latency-г нэг sample дээр хэмжинэ.

GPU detector нь config дахь f32 precision-оор ажиллана. Гаралт нь зөвхөн энэ
машин дээрх OpenVINO runtime-ийн бодит хэмжилт; бусад төхөөрөмжид давтах шаардлагатай.
"""

import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.media.media_source import read_image
from src.models.depth_estimator import DepthEstimator, model_metadata
from src.models.detector import Detector


def _resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def model_io(path):
    import openvino as ov

    core = ov.Core()
    model = core.read_model(str(path))
    inputs = [{"name": item.get_any_name(), "shape": list(item.shape),
               "type": str(item.element_type)} for item in model.inputs]
    outputs = [{"name": item.get_any_name(), "shape": list(item.shape),
                "type": str(item.element_type)} for item in model.outputs]
    return {"inputs": inputs, "outputs": outputs}


def timed(fn, runs):
    values = []
    result = None
    for _ in range(runs):
        started = time.perf_counter()
        result = fn()
        values.append((time.perf_counter() - started) * 1000)
    return result, {
        "runs": runs,
        "mean_ms": float(np.mean(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(np.min(values)),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "assets/docs/indoor_cup_desk.png")
    parser.add_argument("--config", type=Path, default=ROOT / "config/default_config.yaml")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    image = read_image(args.image)
    report = {"image": str(args.image), "image_shape": list(image.shape)}

    depth_cfg = {**config["depth"], "backend": "openvino"}
    depth_cfg["ir_path"] = str(_resolve(depth_cfg["ir_path"]))
    depth_cfg["onnx_path"] = str(_resolve(depth_cfg["onnx_path"]))
    report["depth_metadata"] = model_metadata(depth_cfg)
    report["depth_io"] = model_io(depth_cfg["ir_path"])
    outputs = {}
    for device in ("CPU", "GPU"):
        model = DepthEstimator({**depth_cfg, "device": device})
        raw = model.estimate_raw(image, 0)
        outputs[device] = raw

        def infer_fresh(m=model):
            m.reset()
            return m.estimate_raw(image, 0)

        _, timing = timed(infer_fresh, args.runs)
        outputs[f"{device}_timing"] = timing
        finite = np.isfinite(raw)
        report[f"depth_{device}"] = {
            "actual_device": model.device,
            "fallback_reason": model.fallback_reason,
            "shape": list(raw.shape),
            "finite_ratio": float(np.mean(finite)),
            "min_m": float(np.nanmin(raw)),
            "max_m": float(np.nanmax(raw)),
            "median_m": float(np.nanmedian(raw)),
            **timing,
        }
    if "CPU" in outputs and "GPU" in outputs:
        a, b = outputs["CPU"], outputs["GPU"]
        both = np.isfinite(a) & np.isfinite(b)
        diff = np.abs(a[both].astype(np.float64) - b[both].astype(np.float64))
        report["depth_cpu_gpu_parity"] = {
            "compared_pixels": int(np.sum(both)),
            "max_abs_diff_m": float(np.max(diff)) if diff.size else None,
            "mean_abs_diff_m": float(np.mean(diff)) if diff.size else None,
            "p95_abs_diff_m": float(np.percentile(diff, 95)) if diff.size else None,
            "finite_mask_equal": bool(np.array_equal(np.isfinite(a), np.isfinite(b))),
        }

    det_cfg = {**config["detector"], "backend": "openvino", "dynamic_fallback": False}
    det_cfg["ir_path"] = str(_resolve(det_cfg["ir_path"]))
    det_cfg["onnx_path"] = str(_resolve(det_cfg["onnx_path"]))
    det_cfg["weights"] = str(_resolve(det_cfg["weights"]))
    report["detector_io"] = model_io(det_cfg["ir_path"])
    labels = _resolve(det_cfg["ir_path"]).with_suffix(".labels.json")
    report["detector_labels"] = json.loads(labels.read_text(encoding="utf-8"))
    detections = {}
    for device in ("CPU", "GPU"):
        model = Detector({**det_cfg, "device": device})
        first = model.detect(image, track=False)
        detections[device] = [
            {"label": item.label, "confidence": round(float(item.confidence), 6),
             "box": [round(float(value), 4) for value in item.box]}
            for item in first
        ]
        _, timing = timed(lambda m=model: m.detect(image, track=False), args.runs)
        report[f"detector_{device}"] = {
            "actual_device": model.device_label,
            "fallback_reason": model.fallback_reason,
            "input_size": model.input_size,
            "detections": detections[device],
            **timing,
        }
    if "CPU" in detections and "GPU" in detections:
        report["detector_cpu_gpu_parity"] = {
            "labels_equal": [d["label"] for d in detections["CPU"]]
            == [d["label"] for d in detections["GPU"]],
            "max_confidence_diff": max(
                (abs(a["confidence"] - b["confidence"])
                 for a, b in zip(detections["CPU"], detections["GPU"])),
                default=0.0,
            ) if len(detections["CPU"]) == len(detections["GPU"]) else None,
        }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
