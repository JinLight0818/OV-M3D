"""Sample медиагаар OV-M3D-ийн README demo зураг/GIF ба attribution үүсгэнэ."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fetch_samples import ManifestError, load_manifest  # noqa: E402
from src.geometry.spatial_3d import Intrinsics, TrackSmoother  # noqa: E402
from src.viz.hud_and_bev import label, render_frame  # noqa: E402

BEGIN = "<!-- BEGIN_SAMPLE_ATTRIBUTION -->"
END = "<!-- END_SAMPLE_ATTRIBUTION -->"
MAX_GIF_BYTES = 5 * 1024 * 1024


class DemoError(RuntimeError):
    pass


def attribution_table(manifest):
    lines = [
        "| ID | Төрөл | Лиценз | Зохиогч | Эх сурвалж |",
        "|---|---|---|---|---|",
    ]
    for item in manifest["items"]:
        link = item.get("source_page") or item.get("instructions_url") or ""
        author = str(item.get("author", "")).replace("|", "/")
        lines.append(
            f"| `{item['id']}` | {item.get('type', '')} | {item.get('license', '')} "
            f"| {author} | [эх сурвалж]({link}) |"
        )
    return "\n".join(lines)


def update_readme(readme_path, manifest):
    readme_path = Path(readme_path)
    text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    table = attribution_table(manifest)
    if BEGIN in text and END in text:
        before, rest = text.split(BEGIN, 1)
        _, after = rest.split(END, 1)
        text = f"{before}{BEGIN}\n{table}\n{END}{after}"
    else:
        text = (text.rstrip() + "\n\n## Sample media attribution\n\n"
                f"{BEGIN}\n{table}\n{END}\n")
    readme_path.parent.mkdir(parents=True, exist_ok=True)
    readme_path.write_text(text, encoding="utf-8")
    return readme_path


def _models_ready(config_path):
    import yaml

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    paths = []
    for key in ("detector", "depth"):
        path = Path(config[key]["ir_path"])
        paths.append(path if path.is_absolute() else ROOT / path)
    return all(path.is_file() for path in paths), config


def _mock_frame(index, width=640, height=360):
    frame = np.zeros((height, width, 3), np.uint8)
    frame[:, :, 0] = np.linspace(20, 80, width, dtype=np.uint8)[None, :]
    frame[:, :, 1] = np.linspace(30, 110, height, dtype=np.uint8)[:, None]
    frame[:, :, 2] = 45
    cv2.rectangle(frame, (40, 40), (300, 320), (90, 100, 110), -1)
    x = 360 + int(35 * np.sin(index / 3))
    cv2.rectangle(frame, (x, 160), (x + 120, 300), (120, 150, 160), -1)
    cv2.circle(frame, (x + 60, 190), 24, (170, 190, 200), -1)
    return frame


def _mock_annotated(index):
    k = Intrinsics(500.0, 500.0, 320.0, 180.0)
    objects = [
        {"track_id": 1, "label": "cup", "box": [365, 160, 485, 300],
         "xyz_m": [0.10, 0.02, 1.4], "distance_m": 1.41,
         "width_cm": 34.0, "height_cm": 39.0},
        {"track_id": 2, "label": "laptop", "box": [40, 40, 300, 320],
         "xyz_m": [-0.25, 0.00, 2.1], "distance_m": 2.12,
         "width_cm": 108.0, "height_cm": 116.0},
    ]
    pairs = [{"ids": [1, 2], "distance_m": 1.25}]
    return render_frame(_mock_frame(index), k, objects, pairs, 0.3)


def _save_gif(path, frames, fps=10):
    images = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
              for frame in frames]
    if not images:
        raise DemoError("GIF-д кадр байхгүй.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    delay = max(30, int(1000 / max(1, fps)))
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=delay, loop=0, optimize=True)
    if path.stat().st_size > MAX_GIF_BYTES:
        for scale in (0.75, 0.5, 0.35):
            resized = [image.resize((max(1, int(image.width * scale)),
                                     max(1, int(image.height * scale))),
                                    Image.Resampling.LANCZOS)
                       for image in images]
            resized[0].save(path, save_all=True, append_images=resized[1:],
                            duration=delay, loop=0, optimize=True)
            if path.stat().st_size <= MAX_GIF_BYTES:
                break
    if path.stat().st_size > MAX_GIF_BYTES:
        raise DemoError("GIF 5 MB хязгаараас хэтэрлээ.")
    return path


def _mock_outputs(manifest, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, item in enumerate(manifest["items"]):
        if item["type"] == "external_dataset":
            continue
        annotated = _mock_annotated(index)
        name = f"{item['id']}.png"
        cv2.imwrite(str(out_dir / name), annotated)
        outputs.append({"file": name, "sample_id": item["id"],
                        "license": item["license"], "author": item["author"]})
    frames = [_mock_annotated(i) for i in range(12)]
    gif = _save_gif(out_dir / "ov-m3d-demo.gif", frames, fps=10)
    outputs.append({"file": gif.name, "sample_id": "mock-sequence",
                    "license": "synthetic", "author": "OV-M3D"})
    return outputs


def _real_outputs(manifest, samples_dir, out_dir, config, max_width):
    from src.app import measure
    from src.models.depth_estimator import DepthEstimator
    from src.models.detector import Detector

    samples_dir = Path(samples_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in ("detector", "depth"):
        path = Path(config[key]["ir_path"])
        if not path.is_absolute():
            config[key]["ir_path"] = str(ROOT / path)
    calibration_path = Path(config["intrinsics"])
    if not calibration_path.is_absolute():
        config["intrinsics"] = str(ROOT / calibration_path)
    detector = Detector(config["detector"])
    depth = DepthEstimator(config["depth"])
    calibration_path = Path(config["intrinsics"])
    if calibration_path.is_file():
        import yaml
        cal = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
        k = Intrinsics(cal["fx"], cal["fy"], cal["cx"], cal["cy"])
    else:
        k = Intrinsics(600.0, 600.0, 320.0, 240.0)
    smoother = TrackSmoother(**config["smoothing"])
    outputs = []

    def annotate(frame, index, *, tracking, visualization_only):
        detections = detector.detect(frame, track=tracking)
        if visualization_only:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(image)
            for detection in detections:
                draw.rectangle(detection.box, outline="#70ffe4", width=2)
                label(draw, detection.box[:2], detection.label)
            label(draw, (14, 14), "Зөвхөн дүрслэл", size=24)
            annotated = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        else:
            depth_map = depth.estimate(frame, index, k.fx)
            objects, pairs = measure(detections, depth_map, k, smoother, config["sampling"])
            annotated = render_frame(frame, k, objects, pairs, config["proximity_warning_m"])
        if annotated.shape[1] > max_width:
            scale = max_width / annotated.shape[1]
            annotated = cv2.resize(annotated, None, fx=scale, fy=scale)
        return annotated

    for item in manifest["items"]:
        if item["type"] == "external_dataset":
            continue
        path = samples_dir / item["filename"]
        if not path.is_file():
            continue
        detector.reset()
        depth.reset()
        smoother.reset()
        visual = item.get("visualization_only", False)
        if item["type"] == "image":
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            annotated = annotate(frame, 0, tracking=False, visualization_only=visual)
            name = f"{item['id']}.png"
            cv2.imwrite(str(out_dir / name), annotated)
            outputs.append({"file": name, "sample_id": item["id"],
                            "license": item["license"], "author": item["author"],
                            "visualization_only": visual})
        elif item["type"] == "video":
            capture = cv2.VideoCapture(str(path))
            try:
                frames = []
                index = 0
                while len(frames) < 24:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    annotated = annotate(frame, index, tracking=True, visualization_only=visual)
                    frames.append(annotated)
                    index += 1
            finally:
                capture.release()
            if frames:
                gif = _save_gif(out_dir / f"{item['id']}.gif", frames,
                                fps=config.get("demo_gif_fps", 10))
                outputs.append({"file": gif.name, "sample_id": item["id"],
                                "license": item["license"], "author": item["author"],
                                "visualization_only": visual})
    return outputs


def generate(manifest_path, samples_dir, out_dir, readme_path, *,
             mock=False, max_width=1280, config_path=None):
    manifest = load_manifest(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(config_path or ROOT / "config" / "default_config.yaml")
    if mock:
        outputs = _mock_outputs(manifest, out_dir)
        model_status = "mock"
    else:
        ready, config = _models_ready(config_path)
        if not ready:
            raise DemoError("Загвар олдсонгүй. `python -m src.models.export_openvino` ажиллуулна уу.")
        outputs = _real_outputs(manifest, samples_dir, out_dir, config, max_width)
        model_status = "real"
    manifest_ref = Path(manifest_path)
    try:
        manifest_ref = manifest_ref.resolve().relative_to(ROOT)
    except ValueError:
        pass
    demo = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "mode": model_status,
        "manifest": str(manifest_ref),
        "outputs": outputs,
    }
    (out_dir / "demo_manifest.json").write_text(
        json.dumps(demo, ensure_ascii=False, indent=2), encoding="utf-8")
    update_readme(readme_path, manifest)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "assets" / "samples_manifest.json")
    parser.add_argument("--samples", type=Path,
                        default=ROOT / "assets" / "samples")
    parser.add_argument("--out", type=Path, default=ROOT / "assets" / "docs")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--config", type=Path,
                        default=ROOT / "config" / "default_config.yaml")
    parser.add_argument("--mock", action="store_true",
                        help="Загваргүй synthetic demo (CI/test)")
    parser.add_argument("--max-width", type=int, default=1280)
    args = parser.parse_args(argv)
    try:
        outputs = generate(args.manifest, args.samples, args.out, args.readme,
                           mock=args.mock, max_width=args.max_width,
                           config_path=args.config)
    except (DemoError, ManifestError, OSError, ValueError) as exc:
        print(f"Алдаа: {exc}", file=sys.stderr)
        if "export_openvino" in str(exc):
            print("python -m src.models.export_openvino", file=sys.stderr)
        return 1
    print(f"{len(outputs)} demo output үүслээ: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
