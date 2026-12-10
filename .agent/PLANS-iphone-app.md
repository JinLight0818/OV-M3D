# OV-M3D iPhone ExecPlan

Port the Python OV-M3D measurement behaviour to a standalone, offline iPhone
application. The existing Python desktop sources are the reference for
coordinates, sampling, smoothing, tracking and snapshot keys; they were not
modified.

## Progress

- [x] **M0 Plan & scaffold.** Read `src/geometry/spatial_3d.py`,
  `config/default_config.yaml`, `src/app.py`, `src/media/exporter.py` and the
  ByteTrack port. Added root `Package.swift` (`OVM3DCore`), XCTest target,
  `project.yml`, Info.plist, iOS 17 app target, Mongolian camera permission,
  portrait + landscape and bundle id `mn.ovm3d.app`. Backed up prior desktop
  documentation before replacing the root README/checks.
- [x] **M1 Core maths (Linux-tested).** Back-projection, independent-axis
  intrinsics scaling, image/intrinsics rotation, depth range and confidence
  filtering, 38% centre patch, linear 30th percentile, 0.5 valid-ratio gate,
  border clipping, object visible W×H, radial distance, pairwise distance and
  0.30 m proximity, EMA with discontinuity/source reset, IoU ByteTrack-style
  two-stage tracker, A→B ruler sampling. 90 XCTest cases.
- [x] **M2 Export (Linux-tested).** Python-compatible snapshot keys including
  null sensor fields, session document, atomic JSON/CSV writes, exact CSV column
  order, UTF-8 BOM, escaping and round-trip tests.
- [x] **M3 Camera + depth (Mac-only source).** ARSession/ARSCNView wrapper,
  serial background processing queue, capacity-1 `LatestMailbox<ARFrame>`,
  LiDAR depth/confidence extraction and Core ML metric-depth provider, thermal
  throttle, interruptions, permission denial, Mongolian messages.
- [x] **M4 Detection (logic Linux-tested; adapter Mac-only).** Vision
  `VNCoreMLRequest`, YOLO-World export script, class list sidecar, letterbox,
  raw/split confidence-coordinate and padded-class decoding, auto
  normalized/pixel handling, class-aware NMS, class filtering. `scripts/export_coreml.py`,
  `scripts/fetch_models.sh`.
- [x] **M5 UI (Mac-only source).** SwiftUI camera, overlay boxes/labels/track id,
  XYZ/distance/visible size, pair lines, modes Объект/Шугаман/Хоёулаа, A→B ruler
  with undo/clear, depth colormap toggle, HUD FPS/latency/source/thermal,
  shared aspect-fill `AspectFillMapper` for overlay and hit testing.
- [x] **M6 Calibration (Mac-only UI; logic tested).** Tap point, tape distance,
  median scale, per-device+resolution UserDefaults profile, applied to raw depth,
  warning "Масштаб тохируулаагүй" until calibrated, LiDAR single-point
  verification.
- [x] **M7 Export UI (Mac-only source).** JSON/CSV/PNG share sheet, Documents/
  OVM3D, annotated PNG composite, session JSON.
- [x] **M8 Docs & checks.** Mongolian README, MANUAL_CHECKS.md with every
  `VERIFY-ON-MAC` item, this plan and `.agent/REPORT.md`.

## Surprises & Discoveries

- The workspace already had a working Python desktop project with many
  uncommitted changes from earlier work. Those source changes were left intact.
  Root docs were replaced only after copying them to `README-desktop.md`,
  `MANUAL_CHECKS-desktop.md`, `.agent/AGENTS-desktop.md` and
  `.agent/PLANS-desktop.md`.
- `swift` and `xcodebuild` were absent. Passwordless sudo is unavailable, so
  Swift 6.1.2 was installed under `/home/jinlight/.local/swift`. Ubuntu 26.04
  ships libxml2.so.16 while the Ubuntu 24.04 toolchain expects libxml2.so.2;
  local libxml2/ICU compatibility libraries were used. A wrapper at
  `/home/jinlight/.local/bin/swift` makes plain `swift test` work.
- The Python object sampler does not enforce the valid-ratio rule described for
  the iPhone app. The Swift port follows the explicit iPhone spec: 0.05…20 m and
  valid ratio >= 0.5.
- Current Ultralytics Core ML exports can emit two arrays (`confidence`,
  `coordinates`) rather than a single raw tensor, and class scores may be padded
  to 80. The core decoder was extended and tested for raw, split and padded class layouts.
- Apple's official `DepthAnythingV2SmallF16` Core ML model is **relative**
  depth. It cannot supply metric XYZ with only a scalar calibration. The app
  therefore targets `Depth-Anything-V2-Metric-Indoor-Small-hf` exported by this
  repo's script. The Apple build/licence were checked but it is not bundled or
  used for metric measurements.
- XcodeGen generation was verified on Linux by building XcodeGen from source;
  only the Xcode/iOS build remains Mac-only. The project uses a post-build copy
  phase so the app can be generated and built without the large binaries.

## Decision Log

- Keep the Swift package at the repository root so `swift test` works directly.
  Apple-framework code lives only under `OVM3DApp/`.
- Keep all Python desktop sources untouched.
- Treat a large EMA jump or a depth-source/orientation change as a
  discontinuity: discard stale history and seed from the new measurement.
- Use the raw ARFrame camera image orientation model: rotate image, intrinsics
  and depth map together; measurement stays in an upright oriented coordinate
  space. Orientation→rotation mapping remains `VERIFY-ON-MAC`.
- Store the calibration profile keyed by machine identifier plus native sensor
  resolution. LiDAR never applies the scale.
- Build `.mlmodelc` in `fetch_models.sh` with `coremlcompiler` instead of
  committing 50 MB+ packages. XcodeGen copies compiled models with a post-build
  phase only when they are present.
- Snapshot `mode` keeps Python semantics (`lidar`/`mono`), not the UI segmented
  mode. Snapshot objects include `xyz_m`, `width_cm`, `height_cm`.
- Use metric Depth Anything V2 Small rather than Apple's relative build because
  metric geometry is a hard requirement.
- Use `LatestMailbox` and a serial background queue; ARSession delegate callbacks
  only enqueue. Main thread never runs inference, depth processing or file
  writes. PNG capture itself is main-thread because ARSCNView snapshot is
  view-bound; PNG encoding and all file writes happen off-main.

## Outcomes & Retrospective

### Verified here (Linux)

- `swift test`: **90 tests, 0 failures**.
- `swift build` debug and release: success.
- XcodeGen built from source on Linux; `xcodegen generate` produced
  `OVM3D.xcodeproj` from `project.yml`, with the local Swift package and model
  copy script phase.
- `python3 -m py_compile scripts/export_coreml.py`: success.
- `bash -n scripts/fetch_models.sh`: success.
- YAML parses; project name/bundle id/source entries correct.
- Info.plist parses; Mongolian camera description and three orientations present.
- All app Swift files pass `swiftc -frontend -parse` (syntax only).

### Not verified here

- `xcodebuild`, iOS Simulator/device launch.
- ARKit camera preview and sceneDepth/confidence buffers.
- Vision/Core ML model loading, output layout and letterbox alignment.
- SwiftUI layout/overlay/hit test in all orientations.
- ImageRenderer + ARSCNView snapshot composite.
- Free-provisioning/Trust flow, thermal behavior, tape-measure accuracy and share
  sheet. These are all in `MANUAL_CHECKS.md`.

### Retrospective

The Linux-testable core is complete and covers all numerical rules that can be
separated from Apple frameworks. The main remaining risk is not the maths but
device-side integration: camera orientation mapping, ARSCNView's actual aspect
fill, and the exact Core ML detector tensor layout produced by the user's
Ultralytics version. The app supports raw, split and padded output layouts and logs a clear
Mongolian error, but a Mac must confirm it. A second Mac step is the depth model
export because the metric checkpoint is required for meaningful calibration.

## Verification Commands

```bash
swift test
python3 -m py_compile scripts/export_coreml.py
bash -n scripts/fetch_models.sh
# Mac only:
scripts/fetch_models.sh --install
xcodegen generate
xcodebuild -project OVM3D.xcodeproj -scheme OVM3D \
  -sdk iphonesimulator -destination 'generic/platform=iOS Simulator' build
```
