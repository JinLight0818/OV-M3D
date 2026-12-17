#!/usr/bin/env python3
"""Export the fixed-vocabulary YOLO-World and metric depth Core ML models.

Run this on a Mac, never from the Linux CI:

    python3 -m venv .venv-ios
    .venv-ios/bin/pip install ultralytics coremltools torch transformers
    .venv-ios/bin/python scripts/export_coreml.py --all

The output is intentionally git-ignored because each package is larger than
50 MB. The detector vocabulary is fixed at export time; changing the in-app
selection does not add new classes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "OVM3DApp" / "Resources" / "Models"
DEFAULT_CLASSES = ("cup", "phone", "laptop")
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
DETECTOR_WEIGHTS = "yolov8s-worldv2.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="export both models")
    parser.add_argument("--detector", action="store_true", help="export YOLO-World")
    parser.add_argument("--depth", action="store_true", help="export metric depth")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="fixed YOLO-World vocabulary",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def export_detector(output: Path, classes: list[str], skip_existing: bool) -> Path:
    from ultralytics import YOLOWorld

    destination = output / "OVM3DDetector.mlpackage"
    if skip_existing and destination.exists():
        print(f"Using existing {destination}")
        return destination

    names = list(dict.fromkeys(word.strip() for word in classes if word.strip()))
    if not names:
        raise SystemExit("At least one detector class is required.")
    output.mkdir(parents=True, exist_ok=True)
    model = YOLOWorld(DETECTOR_WEIGHTS)
    model.set_classes(names)
    exported = Path(
        model.export(
            format="coreml",
            imgsz=640,
            nms=False,
            half=False,
            dynamic=False,
            batch=1,
        )
    )
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(exported, destination)
    labels = destination.parent / "OVM3DDetector.labels.json"
    labels.write_text(
        json.dumps(names, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Detector exported: {destination}")
    print(f"Labels: {labels}")
    print("The model outputs may be confidence/coordinates arrays or a raw tensor.")
    print("The app supports both layouts; verify box alignment on a Mac.")
    return destination


def _metric_wrapper_class():
    import torch

    class MetricDepthModule(torch.nn.Module):
        def __init__(self, model, mean, std):
            super().__init__()
            self.model = model
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        def forward(self, image):
            x = image / 255.0
            x = (x - self.mean) / self.std
            depth = self.model(pixel_values=x).predicted_depth
            return depth.unsqueeze(1)

    return MetricDepthModule


def export_depth(
    output: Path,
    height: int,
    width: int,
    skip_existing: bool,
) -> Path:
    import coremltools as ct
    import torch
    from transformers import AutoModelForDepthEstimation

    destination = output / "DepthAnythingV2MetricIndoorSmall.mlpackage"
    if skip_existing and destination.exists():
        print(f"Using existing {destination}")
        return destination
    if height % 14 or width % 14:
        raise SystemExit("Depth input dimensions must be divisible by 14.")

    output.mkdir(parents=True, exist_ok=True)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).eval()
    if getattr(model.config, "depth_estimation_type", None) != "metric":
        raise SystemExit(
            "The chosen depth checkpoint is not metric. Use "
            "Depth-Anything-V2-Metric-Indoor-Small-hf."
        )
    wrapper = _metric_wrapper_class()(
        model,
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    ).eval()
    example = torch.zeros(1, 3, height, width, dtype=torch.float32)
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, example, strict=False)
    coreml_model = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, height, width),
                color_layout=ct.colorlayout.RGB,
                scale=1.0,
            )
        ],
        outputs=[ct.TensorType(name="depth_m")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    coreml_model.author = "OV-M3D contributors"
    coreml_model.license = "See THIRD_PARTY_NOTICES.md; verify exact checkpoint license"
    coreml_model.short_description = "Metric indoor monocular depth in metres"
    coreml_model.user_defined_metadata.update(
        {
            "units": "meters",
            "input_size": f"{width}x{height}",
            "source": DEPTH_MODEL,
        }
    )
    if destination.exists():
        shutil.rmtree(destination)
    coreml_model.save(str(destination))
    print(f"Metric depth exported: {destination}")
    return destination


def main() -> int:
    args = parse_args()
    if not (args.all or args.detector or args.depth):
        print("Choose --all, --detector or --depth.", file=sys.stderr)
        return 2
    if sys.platform != "darwin":
        print(
            "This export needs Xcode's Core ML tooling and must run on macOS.",
            file=sys.stderr,
        )
        return 2
    try:
        import coremltools  # noqa: F401
        import torch  # noqa: F401
    except ModuleNotFoundError as error:
        print(
            f"Missing {error.name}. Install ultralytics, coremltools, torch and "
            "transformers in a separate Python 3.12 environment.",
            file=sys.stderr,
        )
        return 2
    if args.all or args.detector:
        export_detector(args.output, args.classes, args.skip_existing)
    if args.all or args.depth:
        export_depth(args.output, 392, 518, args.skip_existing)
    print("Model export complete. Run: xcodegen generate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
