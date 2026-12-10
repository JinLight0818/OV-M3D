"""PyInstaller one-dir desktop build with fixed vocabulary by default."""

import argparse
from importlib.metadata import packages_distributions
from importlib.util import find_spec
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "src" / "ui" / "desktop.py"
FIXED_VOCAB_EXCLUDES = (
    "torch", "torchvision", "torchaudio", "ultralytics", "transformers", "clip", "onnx", "matplotlib",
)


def build_command(name, out_dir, work_dir, full):
    command = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--console",
        "--name", name,
        "--distpath", str(out_dir),
        "--workpath", str(work_dir),
        "--specpath", str(work_dir),
        "--paths", str(ROOT),
        "--additional-hooks-dir", str(ROOT / "hooks"),
        "--add-data", f"{ROOT / 'src' / 'viz' / 'fonts'}{os.pathsep}src/viz/fonts",
        "--copy-metadata", "opencv-python-headless",
    ]
    if full:
        command.extend(["--collect-all", "ultralytics"])
    else:
        for module in FIXED_VOCAB_EXCLUDES:
            command.extend(["--exclude-module", module])
    command.append(str(ENTRY))
    return command


def _copy_runtime_resources(name, out_dir):
    exe_dir = Path(out_dir) / name
    for relative in ("config", "assets/docs"):
        source = ROOT / relative
        if source.is_dir():
            shutil.copytree(source, exe_dir / relative, dirs_exist_ok=True)
    models = ROOT / "models"
    if models.is_dir():
        shutil.copytree(models, exe_dir / "models", dirs_exist_ok=True)
        print(f"Models copied next to executable: {exe_dir / 'models'}")
    else:
        print("WARNING: models/ олдсонгүй. `python -m src.models.export_openvino` "
              "ажиллуулж, дараа нь build-ийг давтана уу.", file=sys.stderr)
    return exe_dir


def _binary(name, out_dir):
    exe_dir = Path(out_dir) / name
    binary = exe_dir / (name + (".exe" if os.name == "nt" else ""))
    return binary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="OV-M3D")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--work", type=Path, default=ROOT / "build")
    parser.add_argument("--full", action="store_true",
                        help="torch-ийг оруулж dynamic prompt fallback-тай build")
    parser.add_argument("--dry-run", action="store_true",
                        help="PyInstaller командыг хэвлээд зогсоно")
    parser.add_argument("--self-test", action="store_true",
                        help="build-ийн дараа binary --self-test ажиллуулна")
    args = parser.parse_args(argv)
    out_dir = args.out.resolve()
    work_dir = args.work.resolve()
    command = build_command(args.name, out_dir, work_dir, args.full)
    if args.dry_run:
        print(shlex.join(command))
        print(f"# resources: {ROOT / 'config'}, {ROOT / 'assets' / 'docs'}")
        print(f"# models: {ROOT / 'models'} -> {out_dir / args.name / 'models'}")
        return 0
    if not ENTRY.is_file():
        print(f"Entry point олдсонгүй: {ENTRY}", file=sys.stderr)
        return 1
    if find_spec("PyInstaller") is None:
        print("PyInstaller олдсонгүй. `pip install -e \".[packaging]\"` ажиллуулна уу.",
              file=sys.stderr)
        return 1
    opencv_packages = packages_distributions().get("cv2", [])
    if opencv_packages != ["opencv-python-headless"]:
        print(f"Багцлах орчинд зөвхөн opencv-python-headless суулгаарай. Олдсон сан: {opencv_packages}",
              file=sys.stderr)
        return 1
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        print(f"PyInstaller exit {completed.returncode}", file=sys.stderr)
        return completed.returncode
    exe_dir = _copy_runtime_resources(args.name, out_dir)
    binary = _binary(args.name, out_dir)
    print(f"Build: {exe_dir}")
    if not binary.is_file():
        print(f"WARNING: executable олдсонгүй: {binary}", file=sys.stderr)
        return 1
    if not args.full and (exe_dir / "_internal" / "torch").exists():
        print("Тогтмол ангиллын багцад torch сан оржээ.", file=sys.stderr)
        return 1
    if args.self_test:
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        result = subprocess.run([str(binary), "--self-test"], cwd=exe_dir,
                                env=env, check=False)
        print(f"Self-test exit: {result.returncode}")
        return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
