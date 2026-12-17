# OV-M3D desktop hardening

The desktop must start with one OpenCV distribution, load fixed-vocabulary models without Torch, and measure a scene from results for the same captured frame. The user can save an indoor camera's depth scale from a known distance and repeat the measurement after reopening the app.

## Progress

| Milestone | Changes | Validation |
|---|---|---|
| M0 · Audit | Inspected the nine local desktop commits, capture, workers, startup, model adapters and packaging. | GitHub `main` has `661d5b8`, local `main` has `0ff59a2`. Push dry run failed to resolve GitHub from the shell. |
| M1 · Startup and shutdown | Early OpenCV guard and crash log. Qt platform selection, diagnostic output and a GUI self-test. Stop and join the workers before closing. | OpenCV metadata tests, offscreen Qt and actual CPU inference pass. Native xcb/Wayland require access to a display socket. |
| M2 · Package metadata | SPDX, setuptools 77.0.3 minimum, runtime/desktop/export dependencies. UTF-8 config and bundled DejaVu Sans. | setuptools PEP 517 wheel and editable install validated with local runtime packages. Online resolution of a new `[desktop,dev]` environment remains to check. |
| M3 · Fixed vocabulary | NumPy ByteTrack, OpenCV NMS and lazy loading for the opt-in dynamic path. | Isolated Python 3.12 OpenVINO CPU detector tracked two objects across two frames without Torch or Ultralytics. |
| M4 · OpenVINO | Shared Core, local cache, exception logging and worker device updates. | Mocked compile/inference fallback and real CPU run passed. Intel GPU is unavailable inside the sandbox. |
| M5 · Capture | Dedicated FFmpeg reader, latest-frame delivery, constructor timeouts, retry and freeze detection, safe URL persistence, responsive source switching. | Fake stream reconnect, worker lifecycle and Qt tests pass. Phone and LAN testing remain. |
| M6 · Measurements | Cached raw depth, matched detection/depth, per-source resolution profiles, known-distance calibration. | Synthetic depth and pairing tests passed. The actual indoor IR changed an object's Z from 0.708 m to 1.061 m at scale 1.5. Physical accuracy remains to measure. |
| M7 · Frozen build | PyInstaller hook bundles OpenVINO plugins and metadata. Fixed-vocabulary build excludes Torch and verifies the executable with a self-test. | Build command verified with `--dry-run`. PyInstaller is missing locally and the package index is unreachable. |
| M8 · CI | Linux and Windows jobs with a separate Linux Xvfb/xcb check, dependency guard, build and frozen self-test. | Workflow YAML syntax checked locally. Hosted jobs run after publication. |
| M9 · User guide and media | Quickstart, camera workflow, `MANUAL_CHECKS.md` and visualization-only outdoor sample rendering. | Both indoor images and three outdoor media outputs generated using the existing sources in a temporary directory. Existing demo edits were preserved. |

## Surprises & Discoveries

- Both viewport paint paths already own their pixels via `QImage.copy()`. The original shutdown did have bounded waits, and closing could discard workers during model compilation.
- The original self-test forced offscreen and bypassed detector initialization when no model was found. It now exercises detector inference and tracking even when the real assets are absent.
- The original OpenCV stream set timeout properties after creating an unopened capture. FFmpeg requires the timeout values in the open call. A stalled stream ended capture instead of reconnecting.
- The old UI paired independently delivered results and cached depth that included the focal factor. Prompt and model updates share a generation counter. Splitting the generation by worker is a follow-up.
- The desktop did not read the ESP32 ToF sensor. That feature still belongs to the legacy `src.app` workflow.
- The installed `.venv` had only the headless OpenCV wheel but also installed Ultralytics, which still declares the GUI wheel. No original segfault stack was available to confirm a root cause.

## Decision Log

- Chose `AGPL-3.0-only` from the repository's README license statement after checking the version 3 LICENSE and source headers. Retained upstream attribution in the vendored tracker.
- Kept runtime Python `>=3.12`. The pinned export models use a separate Python 3.12 or 3.13 environment. ONNX Runtime remains available as an optional backend.
- The default config uses exported classes. Dynamic PyTorch fallback is opt-in for environments prepared for export.
- Kept `train_focal_px: null` and the default GPU-depth/CPU-detector split. Profiles use source identity and the actual resolution. Calibration fits a scalar to the optical-axis distance at the center.
- Feed both inference workers the latest frame after both finish the previous analysis. This bounds pending work and allows measurements to match by frame index even when inference speeds differ.
- Preserve the nine-commit history and existing demo edits. Generate revised demo assets in a temporary directory. Publish the existing history before committing reviewed hardening changes.

## Outcomes & Retrospective

The original crash, metric accuracy on hardware, GPU driver behavior and real phone reconnection are covered by [MANUAL_CHECKS.md](../MANUAL_CHECKS.md). The sandbox denied local HTTP listen sockets and access to the display sockets, which also prevented the existing downloader integration tests and the platform-specific Qt checks from running here.

The offline `.venv-desktop` contains independent copies of the installed runtime distributions and a fresh editable desktop install. The original `.venv` is intact. `pip check` passed and OpenCV reports `GUI: NONE`. The installed console command passed `--diagnose` and `--self-test` with the real OpenVINO IRs. Offscreen pytest had 100 passes and four loopback tests skipped on permission errors. Ruff and PyInstaller could not be installed here. The attempted native Qt runs wrote abort traces to the new crash log when they failed to reach the display sockets.

Suggested commits after review

| Milestone | Files | Commit message |
|---|---|---|
| M0 | `AGENTS.md`, `.agent/PLANS.md`, `codex_prompt.md` | `docs: record the desktop baseline and verification plan` |
| M1 | `src/ui/desktop.py`, `src/ui/main_window.py`, `src/ui/worker.py`, `tests/test_desktop.py` | `fix: guard desktop startup and join active Qt workers` |
| M2–M3 | `pyproject.toml`, `requirements.txt`, `src/models/detector.py`, `src/models/bytetrack.py`, model tests | `refactor: separate desktop inference from export dependencies` |
| M4 | `src/models/runtime.py`, UI and worker device handlers, `tests/test_models.py` | `fix: share OpenVINO Core and show device fallback` |
| M5 | `src/media/media_source.py`, UI and capture worker integration, stream tests | `fix: keep phone streams current and reconnect automatically` |
| M6 | `src/models/depth_estimator.py`, controls, viewport and frame pairing, UI tests | `feat: calibrate depth profiles using a known distance` |
| M7 | `scripts/build_desktop.py`, `hooks/hook-openvino.py`, `src/viz/fonts/` | `build: bundle OpenVINO desktop inference and its fonts` |
| M8–M9 | `.github/workflows/ci.yml`, setup and demo scripts, sample manifest, README, `MANUAL_CHECKS.md` | `ci: verify desktop builds on Linux and Windows` |
