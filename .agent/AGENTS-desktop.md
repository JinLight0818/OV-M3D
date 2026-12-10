# OV-M3D agent rules

- Desktop entry point is `src/ui/desktop.py`. Qt widgets are in `src/ui`, capture is in `src/media`, inference is in `src/models`.
- Use a Python 3.12 venv for the default development workflow. Install with `python -m pip install -e ".[desktop,dev]"`.
- Keep OpenCV headless as the sole `cv2` distribution in the desktop venv. Check with `python -m pip list`.
- Use a separate `[export]` venv for torch, torchvision, ultralytics, transformers, CLIP and ONNX export.
- Run `QT_QPA_PLATFORM=offscreen python -m pytest -q`, `python -m ruff check src tests scripts hooks`, `ov-m3d-desktop --self-test` and `ov-m3d-desktop --diagnose`.
- Build with `python -m build` and `python scripts/build_desktop.py --self-test`.
- Write user-facing UI strings in Mongolian and specify UTF-8 when reading or writing text files.
- Preserve existing local changes and commit history. Record installation or download errors alongside the check that failed.
- Keep progress, decisions and verification for desktop hardening in `.agent/PLANS.md`. See `MANUAL_CHECKS.md` for device checks.
