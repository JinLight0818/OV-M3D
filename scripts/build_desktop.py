"""PyInstaller one-dir desktop build; fixed-vocab default, optional torch."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "src" / "ui" / "main_window.py"


def build_command(name, out_dir, work_dir, full):
    command = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", name,
        "--distpath", str(out_dir),
        "--workpath", str(work_dir),
        "--specpath", str(work_dir),
        "--paths", str(ROOT),
        "--add-data", f"{ROOT / 'config'}{os.pathsep}config",
        "--add-data", f"{ROOT / 'assets' / 'docs'}{os.pathsep}assets/docs",
        "--collect-all", "openvino",
        "--collect-all", "ultralytics",
    ]
    if not full:
        for module in ("torch", "torchvision", "torchaudio"):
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
    try:
        completed = subprocess.run(command, cwd=ROOT, check=False)
    except FileNotFoundError:
        print("PyInstaller олдсонгүй. `pip install -e \".[packaging]\"` ажиллуулна уу.",
              file=sys.stderr)
        return 1
    if completed.returncode != 0:
        print(f"PyInstaller exit {completed.returncode}", file=sys.stderr)
        return completed.returncode
    exe_dir = _copy_runtime_resources(args.name, out_dir)
    binary = _binary(args.name, out_dir)
    print(f"Build: {exe_dir}")
    if not binary.is_file():
        print(f"WARNING: executable олдсонгүй: {binary}", file=sys.stderr)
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
