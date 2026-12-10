# OV-M3D desktop — iPhone USB-C + speed diagnosis

Work on branch `iphone-app` in the existing Python desktop app. Swift/iOS app
files are out of scope and were not modified. The goal is to give the user a
test-backed wired-path helper and enough instrumentation/benchmarks to tell
whether Wi-Fi/network or local inference is the bottleneck.

## Progress

- [x] **M0 Baseline and plan.** Confirmed branch `iphone-app`, clean worktree,
      104 baseline desktop tests (`.venv-desktop`, offscreen) after installing
      the declared dev-only test dependencies pytest/matplotlib. Read media,
      worker, control, exporter and desktop bootstrap code. Archived the prior
      iPhone plan/report as `.agent/PLANS-iphone-app.md` and
      `.agent/REPORT-iphone-app.md`.
- [x] **M1 USB tunnel helper.** Added `scripts/iphone_usb.sh` with package
      checks (`idevice_id` from `libimobiledevice-utils`, `iproxy` from
      `libusbmuxd-tools`), device/Trust guidance, local port check, background
      iproxy with cleanup, HEAD probe and URL output. Added shell tests and
      README/manual instructions. UNVERIFIED on hardware.
- [x] **M2 USB camera fallback.** Documented DroidCam client + usbmuxd +
      v4l2loopback path from official docs, including what was not confirmed.
      Added sysfs `/dev/video*` names/refresh picker, Linux V4L2 + MJPG +
      one-buffer capture, and tests with a fake sysfs tree and fake capture.
- [x] **M3 Stream presets and latest-frame latency.** Added Wi-Fi/USB/Custom
      preset combo above the URL, QSettings persistence, camera coalescing,
      source FPS, frame age in ms, dropped-frame count, and a viewport HUD.
- [x] **M4 Bottleneck diagnosis.** Added capture/detector/depth/measure/render/
      E2E timing to HUD and log, actual device + fallback reason propagation,
      CI-safe `scripts/bench_pipeline.py`, CPU depth interval default 4 and UI,
      optional detector downscale, and detection-only measurement-off mode.
- [x] **M5 Docs and manual checks.** Ordered USB/benchmark manual checks,
      Mongolian report, AGENTS hardware/sudo rules, benchmark results and
      explicit UNVERIFIED labels.

## Surprises & Discoveries

- The checked-out branch is `iphone-app`, not `main`; the working tree was
  clean. Swift package/iPhone app files are committed on this branch and were
  left untouched.
- `.venv-desktop` was missing the declared dev-only `pytest`/`matplotlib`
  packages, so the required test command initially failed during collection.
  Installing only declared dev packages (no torch, no GUI OpenCV wheel)
  restored the 104-test baseline. `ruff` and `shellcheck-py` were also absent;
  both are dev-only tools, installed locally for verification.
- Root README/MANUAL_CHECKS on this branch document the iPhone app. Desktop
  docs exist as `README-desktop.md` and `MANUAL_CHECKS-desktop.md`. The desktop
  USB section and ordered checks were added to the root documents without
  deleting the iPhone documentation; old iPhone plan/report were archived.
- Verified package mapping on Ubuntu 26.04 with apt-cache:
  `idevice_id` comes from `libimobiledevice-utils`, `iproxy` from
  `libusbmuxd-tools`; `usbmuxd` is installed. `curl`, `ss` are present.
- On this machine both USB helper commands were absent; the script printed the
  verified command
  `sudo apt install libimobiledevice-utils libusbmuxd-tools` and exited 2
  without sudo. `usbmuxd` service state was not active.
- Official DroidCam Linux docs confirm the Linux client talks to `usbmuxd` for
  iOS USB and that GUI/`droidcam-cli` and v4l2loopback variants exist. The exact
  `droidcam-cli` iOS-USB argument is not documented on that page and was not
  invented.
- `--diagnose` sees 2 sysfs video devices and OpenVINO `['CPU', 'GPU']` here.
  This is not a physical-camera or iGPU manual validation.
- A local automated benchmark (not an iPhone, not a manual hardware check) on
  `assets/docs/indoor_cup_desk.png`, 5 measured frames + 1 warmup:
  - detector CPU: mean 278.7 ms, p95 385.3 ms (~3.6 FPS);
  - depth CPU: mean 544.9 ms, p95 754.7 ms (~1.8 FPS);
  - depth GPU: mean 111.0 ms, p95 116.5 ms (~9.0 FPS); detector run was
    mean 358.3 ms in that process.
  This indicates local inference is already a major bottleneck before any
  Wi-Fi/cable latency; the USB path can still improve frame age/source FPS.
  iGPU/device performance remains UNVERIFIED.
- GUI frame coalescing previously applied only to `is_stream`; USB cameras were
  not coalesced even though the flag was set. It now applies to both URL streams
  and camera sources.
- `ruff check` reported pre-existing issues (66 before changes). Safe/unsafe
  auto-fixes plus a small documented lint configuration for intentional
  worker-boundary broad exceptions and existing ValueError contracts made the
  whole tree clean. 126 tests remain green.

## Decision Log

- Do not modify Swift/iOS files or the `OVM3DCore` package.
- Keep USB path A explicitly UNVERIFIED until a physical iPhone/cable/browser
  test is recorded. Script never runs sudo; it prints verified apt commands.
- Prefer path A (iproxy to the existing HTTP reader) as least code. Path B
  remains documentation-only and uses the user's system-installed DroidCam
  client/v4l2loopback.
- Preserve existing URL redaction. Add QSettings keys:
  `stream/preset`, `camera/last_index`, `performance/depth_interval`,
  `performance/detector_downscale`, `performance/measurement_enabled`.
- Put capture timestamps and source FPS in immutable `Frame`/`FrameJob`
  payloads; do not read mutable source fields from the GUI thread.
- Use nearest-rank p95 in `TimingSeries`; log every 30 HUD updates.
- Depth interval default changed from 2 to 4; CPU UI tooltip recommends 4–6.
  Detector downscale is only preprocessing (model input remains 640), so docs
  explicitly describe its limited benefit.
- Measurement-off still runs detector and displays detection-only boxes without
  depth; no depth jobs are submitted and stale depth results are ignored.
- Ruff config ignores `BLE001` and `TRY004` globally with a comment, because
  worker boundaries intentionally catch backend exceptions and public helpers
  historically use ValueError for invalid values/types. All other reported
  rules were fixed.

## Outcomes & Retrospective

### Verified by automation

- `QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q`:
  **126 passed**.
- `ruff check src tests scripts/bench_pipeline.py`: **All checks passed**.
- `bash -n scripts/iphone_usb.sh`: success.
- `shellcheck scripts/iphone_usb.sh scripts/fetch_models.sh`: clean.
- `scripts/bench_pipeline.py --help`: exit 0. Missing-model path: exit 1 with
  `src.models.export_openvino` export command.
- `ov-m3d-desktop --self-test` offscreen: MainWindow/Detector/Depth OK.
- Benchmark executed on local IRs: detector/depth numbers above; no GUI.

### Not verified here

- USB tunnel reachability from iPhone DroidCam to host port 4747; no iPhone or
  cable.
- DroidCam client/iOS USB and v4l2loopback path B.
- Physical V4L2 camera capture and device names beyond sysfs reading.
- Actual iPhone Wi-Fi vs USB frame age/FPS comparison.
- iGPU production performance and OpenVINO fallback on the user's exact runtime.
- Browser smoothness and hardware Trust/pairing flow. These are all in
  `MANUAL_CHECKS.md` with exact commands and expected observations, marked
  UNVERIFIED.

### Retrospective

The app-side path/preset/camera/HUD/timing work is testable and now covered by
offscreen fake-source tests. The largest unresolved uncertainty is entirely
physical: whether DroidCam's iOS server accepts usbmuxd connections on port
4747 and whether the cable/Trust path is stable. The local CPU/GPU benchmark
already shows that inference can be slower than the network itself, so users
must compare HUD stage timings with the standalone benchmark before blaming the
USB-C cable. Nothing in this report claims hardware success.

## Verification Commands

```bash
QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q
.venv-desktop/bin/python -m ruff check src tests scripts/bench_pipeline.py
bash -n scripts/iphone_usb.sh
.venv-desktop/bin/shellcheck scripts/iphone_usb.sh scripts/fetch_models.sh
.venv-desktop/bin/python scripts/bench_pipeline.py --help
```
