# OV-M3D desktop — detector speed

Work on branch `iphone-app`; Swift/iOS files are untouched. This plan optimises
the Python desktop pipeline and records every performance claim from
`scripts/bench_pipeline.py`.

## Progress

- [x] **M0 Baseline bench harness.** Extended the bench with
      `--detector-device`, `--detector-interval` and a concurrent
      detector+depth measurement. Ran detector/depth CPU/GPU combinations on
      the same source image with 3 warmup + 50 measured frames.
- [x] **M1 Detector every N frames.** `detector_every_n_frames` (1–10, default
      1) and `max_predict_frames` (default 6) are configurable. ByteTrack has a
      predict-only path; skipped frames reuse track IDs/labels and are marked
      `predicted=True`. Discontinuity (including a reset requested while a
      newer frame is queued), prompt change and source change force a fresh
      detection. Tracks leaving the frame or older than the prediction limit
      are dropped. Predicted boxes are dashed; JSON snapshots add
      `"predicted": true` without changing `schema_version`.
- [x] **M2 Smaller detector input.** `export_openvino.py --imgsz` writes
      `detector_<imgsz>.xml/.onnx/.labels.json`; the default path stays
      `models/detector.xml`. `Detector` reads the actual IR input size, the HUD
      shows it (`Detector: GPU · 320px`), and
      `scripts/compare_detector_sizes.py` reports detections, confidence and
      latency per available IR. Missing images/models/labels and broken models
      are skipped cleanly.
- [x] **M3 Detector device experiment.** The detector accepts CPU/GPU through
      the existing shared `ov.Core`, cache directory and per-worker compiled
      model/runtime. The controls panel has a detector device selector; compile
      or inference failure falls back to CPU and shows the reason. The default
      detector device was changed to GPU after the measurement below; the GPU
      detector uses f32 because FP16 produced NaN, and non-finite output also
      triggers a CPU fallback. GPU-less machines still fall back to CPU.
- [x] **M4 Pipeline behaviour.** Camera/stream capture already coalesces to the
      newest frame; the detector mailbox is capacity-1 and the live-analysis
      test confirms only the first and newest queued frame reach both workers.
      HUD now shows `Detector … fps` and `Display … fps` separately. Automated
      checks cover undistort-before-downscale and exact downscale/letterbox box
      mapping. Concurrent pipeline FPS is measured by the bench.
- [x] **M5 Docs and report.** README “Хурдасгах” section, MANUAL_CHECKS desktop
      speed checks, Mongolian `.agent/REPORT.md`, AGENTS performance/reset
      rules, archived previous USB plan/report.

## Benchmark protocol

- Host: Linux desktop, OpenVINO CPU and GPU devices both reported as actual
  devices by the bench. This is an automated inference check, not a manual
  camera/iPhone/display validation; those paths remain UNVERIFIED.
- Source: `assets/docs/indoor_cup_desk.png` for every row (identical input).
- Loop: 3 warmup iterations, 50 measured iterations.
- Command template:

```bash
.venv-desktop/bin/python scripts/bench_pipeline.py \
  --image assets/docs/indoor_cup_desk.png --frames 50 --warmup 3 \
  --detector-device <CPU|GPU> --depth-device <CPU|GPU> \
  --detector-interval <1|2> --detector-downscale <1.0|0.5>
```

- The script runs detector and depth sequentially for their per-model rows,
  then re-runs them concurrently for `Combined pipeline`. The combined number
  is therefore a real two-worker pipeline measurement, not a sum of the rows.
- Three repeats were run for every decision row. Individual combined FPS
  varies with CPU/GPU contention, so decisions use the median of three 50-frame
  runs; per-model means were stable except where noted.
- GPU detector rows use `precision: f32`. The default FP16 GPU compile on this
  host produced an all-NaN tensor, so the detector config requests f32; depth
  keeps its default precision. The detector also validates output and falls
  back to CPU with a reason if a GPU still returns NaN/Inf.

## M0 baseline — detector/depth CPU/GPU, interval 1

Representative exact script output (run 1 of 3; 50 measured frames, 3 warmup):

```text
Detector requested: CPU · actual: CPU (OpenVINO)
Depth requested: CPU · actual: CPU
Detector  mean= 179.32 ms  p95= 249.46 ms    5.58 FPS
Depth     mean= 389.65 ms  p95= 467.37 ms    2.57 FPS
Combined pipeline:   1.92 FPS (concurrent, 50 frames)

Detector requested: CPU · actual: CPU (OpenVINO)
Depth requested: GPU · actual: GPU
Detector  mean= 293.25 ms  p95= 330.26 ms    3.41 FPS
Depth     mean= 115.13 ms  p95= 122.63 ms    8.69 FPS
Combined pipeline:   4.43 FPS (concurrent, 50 frames)

Detector requested: GPU · actual: GPU (OpenVINO)
Depth requested: CPU · actual: CPU
Detector  mean=  78.07 ms  p95=  86.46 ms   12.81 FPS
Depth     mean= 506.73 ms  p95= 628.32 ms    1.97 FPS
Combined pipeline:   2.46 FPS (concurrent, 50 frames)

Detector requested: GPU · actual: GPU (OpenVINO)
Depth requested: GPU · actual: GPU
Detector  mean=  57.02 ms  p95=  60.37 ms   17.54 FPS
Depth     mean= 100.77 ms  p95= 111.75 ms    9.92 FPS
Combined pipeline:   6.99 FPS (concurrent, 50 frames)
```

Median of the three repeats, interval 1:

| detector | depth | detector mean / p95 | depth mean / p95 | combined FPS (3 runs) | median |
|---|---|---|---:|---:|---|---:|
| CPU | CPU | 178.80 / 237.90 ms | 407.70 / 499.70 ms | 1.92, 1.92, 1.78 | 1.92 |
| CPU | GPU | 293.25 / 330.26 ms | 115.13 / 123.09 ms | 4.43, 4.73, 2.27 | 4.43 |
| GPU | CPU | 77.57 / 86.46 ms | 496.87 / 628.32 ms | 2.46, 2.45, 2.64 | 2.46 |
| GPU | GPU | 56.80 / 60.37 ms | 100.29 / 109.16 ms | 6.99, 7.01, 7.24 | 7.01 |

## M1/M3 decision runs — interval comparison

Same command, only detector interval changed (three repeats each):

| detector | depth | interval | combined FPS (3 runs) | median |
|---|---|---:|---|---:|
| CPU | GPU | 1 | 4.43, 4.73, 2.27 | 4.43 |
| CPU | GPU | 2 | 8.07, 7.74, 7.72 | 7.74 |
| GPU | GPU | 1 | 6.99, 7.01, 7.24 | 7.01 |
| GPU | GPU | 2 | 8.21, 8.17, 6.64 | 8.17 |

Detector row medians (mean ms, same runs):

| detector | interval | mean / p95 ms | note |
|---|---:|---:|---|
| CPU | 1 | 293.25 / 330.26 | full detection every frame |
| CPU | 2 | 145.03 / 333.10 | mix of full detection and predicted frames |
| GPU | 1 | 56.80 / 60.37 | full detection every frame, f32 |
| GPU | 2 | 28.57 / 60.02 | prediction does not reduce full-detection p95 |

Depth row medians (mean / p95 ms, same runs):

| detector | interval | depth mean | depth p95 |
|---|---:|---:|---:|
| CPU | 1 | 115.13 | 123.09 |
| CPU | 2 | 109.31 | 120.24 |
| GPU | 1 | 100.29 | 109.16 |
| GPU | 2 | 102.25 | 112.75 |

Conclusion: GPU detection is the measured win for the default interval-1
pipeline (median 4.43 → 7.01 combined FPS, 1.58×; detector mean 293.25 →
56.80 ms, 5.2×). Interval 2 helps the CPU detector strongly (4.43 → 7.74
median) and gives a smaller GPU+GPU gain (7.01 → 8.17), but it is opt-in; the
default interval stays 1. `--detector-downscale 0.5` on GPU/GPU measured
`Detector mean=52.31 ms p95=53.82 ms`, `Depth mean=97.18 ms p95=99.70 ms`,
`Combined pipeline: 7.23 FPS`; this is within run-to-run noise of the 7.01
median, so the default stays 1.0.

## Surprises & Discoveries

- The old bench bypassed the tracker (`track=False`) while the GUI always
  tracked. The new bench uses `track=True` so detector numbers include the real
  default path.
- GPU and CPU results interleave noisily when both workers run concurrently.
  Repeating the 50-frame run three times was necessary before choosing a
  default.
- The detector IR compiled on GPU with the default FP16 hint returned an
  all-NaN tensor (CPU was correct). Requesting `precision: f32` for the GPU
  detector produced correct detections; detector output is now validated and
  falls back to CPU with a reason if a GPU still returns NaN/Inf.
- The GPU f32 detector is slower than the earlier invalid FP16 run but still
  much faster than CPU: 56.80 ms vs 293.25 ms full-detection mean.
- CPU detector full-inference cost is unchanged by the interval; its lower mean
  is simply the cheap predicted frames averaged in.
- The capture path already coalesced stream/camera frames and the worker
  mailbox was already capacity-1. M4 mainly added observability and exact
  tests rather than a new queue.
- A discontinuity could be overwritten in the mailbox before dispatch. Workers
  now get a sticky `request_reset()` in addition to the per-frame flag.
- `max_predict_frames` must be applied to the real track age; a predicted
  track's `frame` field is only updated by a real detection, so age is
  `current_frame - last_detection_frame`.

## Decision Log

- Change default detector device CPU → GPU, based on the recorded median
  (4.43 → 7.01 combined FPS; detector 293.25 → 56.80 ms) plus the existing CPU
  fallback with visible reason.
- Set detector `precision: f32` for GPU; FP16 produced NaN on this host.
- Keep `detector_every_n_frames: 1`; interval 2 is an opt-in UI choice, not the
  default.
- Keep detector downscale at 1.0; 0.5 measured 7.23 FPS vs the 7.01 median,
  within run-to-run noise, so it is not a measured win.
- Keep snapshot `schema_version: 1`; `predicted` is additive.
- No torch/Ultralytics in the desktop environment; export stays in the separate
  env.

## Outcomes & Retrospective

- `QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q`: 149 passed.
- `ruff check src tests scripts/bench_pipeline.py scripts/compare_detector_sizes.py`:
  clean.
- `shellcheck -S warning scripts/*.sh`: clean.
- Verified automatically: detector tracking/prediction/age reset, dashed box
  drawing and JSON flag, IR-size loading, export naming/default path, compare
  script skip paths, HUD detector/display FPS, downscale/letterbox mapping,
  undistort-before-return, concurrent bench harness.
- CPU (f32) and GPU (f32) detectors produced the same 3 detections, labels,
  boxes and confidences on `assets/docs/indoor_cup_desk.png` (`cup` 0.385,
  `laptop` 0.215, `phone` 0.514); GPU FP16 produced an all-NaN tensor.
- UNVERIFIED: real camera/iPhone input, live display rendering, thermal
  stability, physical GPU behavior on the user’s exact machine, manual box
  alignment. Steps are in `MANUAL_CHECKS.md`.

---

# 2026-12-17 — Хэмжилтийн чанар, олон цэгийн scale, калибровк, parity

Салбар: `feat/measurement-quality-calibration` (base `iphone-app` @ `87d2db3`).
Өмнөх desktop хурдны ажил хэвээр; энэ шатанд геометр/чанар, калибровк,
ToF, export, UI болон Swift parity нэмэгдсэн.

## Гүйцэтгэсэн

- [x] **M6 Measurement quality/uncertainty.** `measure_object_detailed` ROI-ийн
      valid ratio ≥0.5 ба `max(4, min(64, ceil(0.02·ROI)))` түүвэр шаардана;
      нэг valid пиксел хэмжилт болохгүй. MAD/spread, standard error, profile
      relative uncertainty-г Jacobian-аар R/W/H болон pair distance руу
      тараана. `VALIDATED/ESTIMATED/STALE/INVALID` статус, `reason`,
      `measurement_status` нэмэгдсэн. Хүчингүй ROI объект хүснэгт/export-д
      `INVALID` + шалтгаантай үлдэж, pair-д орохгүй. `closest_surface_distance`
      нэмэгдсэн.
- [x] **M7 Multi-point scale calibration.** `src/calibration/scale_calibration.py`:
      `ScaleObservation` (train/validation), Huber IRLS / weighted LS /
      median ratio, scale vs affine-г тусдаа validation RMSE (≥5%, >1e-6 м)-ээр
      сонгоно, condition ≤1e6, extrapolation тэмдэг, usable range,
      source/resolution/model hash холболт, atomic save + `.bak`, restore.
      UI `MultiPointScaleDialog` + QSettings профайл; `scripts/capture_scale_samples.py`
      (зай бүрд fresh кадр, median/MAD, raw CSV) ба `scripts/calibrate_scale.py`.
      Засах дараалал: raw → focal → profile (a·z+b) → valid mask → geometry → smooth.
- [x] **M8 Camera calibration validation + wizard.** `calibrate_views` нь
      train/holdout (25%, ≥2) салгаж fit RMS, holdout p95/RMS, per-view RMS,
      `calibration_id`, `model`, `square_mm` хадгална. `CalibrationWizard` Qt
      дээр хавтас/камераас булан илрүүлж, blur/clip/duplicate татгалзаж,
      atomic save + backup restore хийнэ. `resolve_intrinsics` source/lens
      metadata mismatch шалгана.
- [x] **M9 Depth metadata/parity.** `model_metadata` (profile_version, model
      hash, input size, preprocessing ID, units=m, axial_depth_estimated,
      train_focal_px) нэмэгдсэн; `profile_version: 1` config-д. CPU/GPU болон
      ONNX/OpenVINO parity хэмжсэн (`scripts/check_model_parity.py`).
- [x] **M10 ToF robustness.** Zone status==0 valid (partial valid zones),
      VL53L5CX Huber affine + residual/condition/valid_zones, range check
      (0.02–4 м), seq duplicate/reorder/rollover, coefficient age
      (`max_age_s=2.0`, stale үед raw буцаана), reject reasons.
- [x] **M11 Frame pairing/staleness/export.** Detector үр дүнг 32-frame cache-д
      хадгалж depth ирэхэд ижил frame index-ээр хослоно; хоцролтыг `STALE`,
      `depth_age_frames`-ээр тэмдэглэнэ. Export JSON/CSV-д unit, source/session,
      detector frame, calibration/profile ID, model hashes, status/reason,
      uncertainty, predicted, sensor age нэмэгдэж, NaN/Inf → null/blank.
- [x] **M12 UI.** 6 баганатай объектын хүснэгт (`±` uncertainty, төлөв),
      «Хурдан таних / Тэнцвэртэй / Нарийвчлалтай хэмжих» профайл,
      calibration wizard ба олон цэгийн scale товч.
- [x] **M13 Swift parity.** `tests/fixtures/metric_fixtures.json`-г Python ба
      Swift хоёулаа уншиж шалгана; `MultiPointScaleCalibration` affine/holdout
      сонголт нэмэгдсэн. `swift test`: 94 passed.
- [x] **M14 Verification.** 177 Python тест, ruff clean, self-test OK,
      real webcam 12 s, real-model UI E2E, model parity, benchmark 3×3,
      `python -m build` OK; локал frozen PyInstaller UNVERIFIED (libpython
      shared library байхгүй), харин GitHub CI Windows frozen build +
      self-test PASS; PR #1 CI (Ubuntu/Windows/Swift) PASS (run 50030370725).

## 2026-12-17 benchmark raw (50 frames, 3 warmup, 3 repeat)

Ачаалал: load average ~9.1 (өөр project-ийн training process 395% CPU);
иймд өмнөх тайлангийн 7.01/8.17/4.43 FPS-тэй шууд харьцуулахгүй.

```text
GPU/GPU interval=1: detector 64.24/77.70 ms, depth 111.94/135.38 ms, combined 6.77 FPS
GPU/GPU interval=1: detector 77.96/89.51 ms, depth 141.06/156.77 ms, combined 4.97 FPS
GPU/GPU interval=1: detector 75.64/81.61 ms, depth 139.26/152.42 ms, combined 5.31 FPS
GPU/GPU interval=2: detector 31.39/69.57 ms, depth 110.75/122.33 ms, combined 6.32 FPS
GPU/GPU interval=2: detector 39.49/84.40 ms, depth 140.08/152.88 ms, combined 7.37 FPS
GPU/GPU interval=2: detector 31.69/74.03 ms, depth 110.00/131.46 ms, combined 7.35 FPS
CPU/GPU interval=1: detector 315.10/388.86 ms, depth 127.88/140.84 ms, combined 3.01 FPS
CPU/GPU interval=1: detector 294.21/353.88 ms, depth 123.13/136.77 ms, combined 2.82 FPS
CPU/GPU interval=1: detector 269.80/357.73 ms, depth 120.20/132.91 ms, combined 3.53 FPS
```

## Model lineage / hashes (2026-12-17)

- `models/depth.xml` `ec4afbaedd05...` + `depth.bin` `abe7db6d887e...`;
  `models/detector.xml` `080fd1a0c71f...` + `detector.bin` `e79a160e39b6...`;
  labels `["cup","phone","laptop"]`. `models_backup/` нь ижил bin-тэй;
  `detector.xml` зөвхөн `<date>` metadata-аараа ялгаатай (`a5eb999f...`).
- Detector IO: input `[1,3,640,640] f32`, output `[1,7,8400] f32`.
- Depth IO: input `[1,3,392,518] f32`, output `depth_m [1,392,518] f32`.
- `model_hash` (xml+bin): depth `876febbac26e...`, detector config f32 GPU.

## Blockers / UNVERIFIED

- Physical reference ground truth (G3–G10), camera calibration with printed
  board, ESP32 ToF hardware, iPhone USB / DroidCam network, 30 min run,
  thermal, frozen PyInstaller (static system Python lacks libpython3.12.so),
  PyTorch HF checkpoint parity (HF cache хоосон) — UNVERIFIED.
- Webcam `/dev/video0` ажилласан (640×480@30, 12 s, 288 frame, drop 0) боловч
  линз хаалттай (mean 1.7) тул detection/accuracy хэмжих боломжгүй.

---

# 2026-12-17 — Бодит TUM RGB-D видео benchmark, calibration, demo

Салбар `feat/measurement-quality-calibration`, base `e7f4bbd` дээр нэмэгдсэн.
Production inference model/config өөрчлөөгүй; benchmark/calibration/demo
хэрэгсэл, range-aware measurement status, tests нэмэгдсэн.

## Протокол (үр дүнгээс өмнө түгжсэн)

- `data/benchmark/protocol.json` (locked=true) ба `video_manifest.json`:
  - TUM RGB-D freiburg1_desk (CC BY 4.0, sha256 e983d683…): calibration
    first 70% (82 frame), validation last 30% (36 frame), every-5th
    associated RGB-depth pair (Δt ≤ 0.02 s).
  - TUM freiburg1_desk2 (sha256 a569e4cb…): final holdout 127 frame.
  - Reference: 16-bit PNG/5000 м, registered RGB; valid mask 0.3–5.0 м;
    prediction finite>0; coverage = evaluated/reference-valid.
  - RGB-only inference; reference depth зөвхөн eval/fit/visualization.
  - ARKitScenes 3DOD NOT_APPLICABLE (label mismatch, 623.4 GB);
    OVM3D-Det reference only; challenge fair_walk (CC BY 2.0) qualitative/perf.

## Хийсэн

- [x] `scripts/rgbd_benchmark.py`: association, contiguous split, masks,
      depth metrics/bins/coverage, profile fit (scale vs affine, Huber,
      selection on validation), holdout run, object ROI proxy, plots.
- [x] `scripts/make_demo.py`: 3-panel MP4 + comparison PNG + GIF, decode check.
- [x] `scripts/ui_video_check.py`: real MainWindow offscreen on TUM video,
      profile apply, interactions, timings/RSS/cleanup.
- [x] `scripts/calibrate_scale.py`, `capture_scale_samples.py` (өмнөх), plus
      range-aware status: `usable_range_m` гадуур `ESTIMATED (extrapolation)`.
- [x] Tests: `tests/test_rgbd_benchmark.py` (6), range/extrapolation test;
      нийт Python 184, Swift 94.

## Гол үр дүн (holdout desk2, 127 frame, 29,184,389 pixel)

- Calibration fit (desk): affine a=0.787514, b=-0.235202 m; train RMSE
  251.0 мм; validation RMSE 244.0 мм, MAE 183.5 мм, p95 474.8 мм,
  bias -3.0 мм; usable range 0.491–3.884 м; extrapolation=true.
- Holdout baseline → final: bias +535.7 → -89.1 мм; MAE 560.5 → 207.5 мм;
  RMSE 619.4 → 305.3 мм; median abs 555.4 → 142.0 мм; p95 981.9 → 652.4 мм;
  Emax 3091.6 → 2742.6 мм; coverage 100% → 100%.
- 3–5 м bin: MAE 554.7 → 748.7 мм (муудсан; affine extrapolation).
- Object proxy holdout: laptop 45 box/43 valid/9 track; baseline MAE 515.1 мм
  → final 208.1 мм; validation desk 21 box (laptop17, cup3, phone1).
  Detection precision/recall/3D AP NOT_APPLICABLE (annotationгүй).
- Real TUM video perf (50 frame, 3 warmup, 3 repeat, load ~6–7.7):
  GPU/GPU int1 6.08 FPS median (det 65.97/78.66 ms, depth 120.71/133.89 ms);
  GPU/GPU int2 6.13 FPS (det 57.48/80.17, depth 121.05/149.62);
  CPU/GPU int1 3.22 FPS (det 283.63/377.83, depth 113.76/132.61).
- Real MainWindow offscreen 14.07 s: 420 frame, display 31.2 FPS, source 30,
  drop 0, paired 63, measurement 4.48 FPS, E2E 205.0/281.1 ms, RSS 531.8 MB,
  first measurement 0.788 s; pause/resume/seek/step OK; threads stopped.
- Demo: `results/demo/ovm3d_reference_demo.mp4` 1920×540@10fps 127 frame
  12.7 s, decode 127/127; `comparison.png`, `preview.gif` 2.1 MB.
- Challenge fair_walk: 184 frame decode; 19 sampled frame-д label илрээгүй;
  combined 6.15/5.34/5.33 FPS.

## Decision log

- Affine profile сонгосон (validation RMSE 294.7 → 244.0 мм).
- 3–5 м-д муудсан тул production-д range-aware status нэмсэн; профилийг
  range-ээр таслахгүй (validation-д хангалттай нотолгоо байхгүй), харин
  extrapolation-ийг ESTIMATED гэж тодорхой харуулна.
- `percentile: 30` (p30) production default хэвээр: p50 нь reference ROI
  median-тай харьцуулахад байгалиасаа давуу; annotationгүй тул өөрчлөхгүй.
- Detector threshold/NMS өөрчлөхгүй: TUM-д annotationгүй; overlapping laptop
  box-ийг failure жишээ болгон хадгалсан.
- Model/config/precision өөрчлөхгүй; speed хэмжилт нь одоогийн GPU f32 +
  GPU depth baseline.

## UNVERIFIED / blockers

- Физик ruler/reference-тэй метрийн нарийвчлал; TUM Kinect нь reference
  боловч physical truth биш.
- TUM detector precision/recall/AP, 3D IoU/AP; tracking ID switch GT.
- ARKitScenes 3DOD бүрэн evaluate (label mismatch).
- 30 мин run, thermal, physical display, iPhone/USB/DroidCam, ESP32 ToF.
- Linux frozen PyInstaller (static system Python libpython байхгүй); Windows CI
  frozen build pass хэвээр.

## 2026-12-17 Phone RGB-only production pipeline (branch `feat/measurement-quality-calibration`)

Goal: production inference-д зөвхөн нэг гар утасны RGB камер болон intrinsic
metadata ашиглах; ToF/ESP32/LiDAR/Kinect/ARKit sceneDepth/AVDepthData-г
бүрэн салгах; phone RGB profile, physical reference workflow, replay
benchmark/demo/artifacts-ыг нэмж, physical phone хэсгийг шударгаар
UNVERIFIED гэж тэмдэглэх.

### Progress

- [x] **P1 Desktop RGB-only default.** `config/default_config.yaml` нь
      `mode: rgb_only`, `fusion.enabled: false`, `serial.enabled: false`.
      `src/app.py` legacy ToF/SerialReader-ийг зөвхөн `fusion.enabled: true`
      үед lazy import хийнэ; default `run()` ToF/Serial ачаалахгүй.
      `tests/test_app.py` (legacy fusion тестийг `src.sensor.esp32_tof`
      monkeypatch болгосон), `tests/test_phone_rgb_only.py` static/runtime
      contract-аар батална.
- [x] **P2 Phone camera profile.** `src/calibration/phone_profile.py`:
      `PhoneCameraProfile` (device_id, lens, zoom, resolution, orientation,
      mirror, transport, intrinsics, calibration_id, square_mm, validated,
      valid_working_range_m, model_id/hash, provenance), schema
      `data/phone_benchmark/profile_schema.json`, template
      `config/phone_profile.template.yaml`, atomic save + `.bak`,
      `resolve_intrinsics` metadata mismatch шалгалт (zoom/orientation/mirror).
- [x] **P3 RGB-only phone pipeline.** `scripts/phone_rgb_pipeline.py`:
      live MJPEG/USB stream эсвэл video replay; `PhoneCameraProfile` +
      scale profile binding; mismatch → `ESTIMATED` + reason; usable range
      шалгалт; `VALIDATED`/`ESTIMATED`/`STALE`/`INVALID` status; CSV/summary,
      demo MP4/screenshot/GIF; provenance `replay_fixture`, `phone_recorded`,
      `reference_depth_used_in_runtime: false`, `external_depth_sensor_used: false`.
- [x] **P4 Production uncertainty.** `src/geometry/spatial_3d.py` нэмэлт
      `model_uncertainty_m` (validation RMSE) нь relative болон sampling
      standard error-тэй квадрат нийлбэрээр нэгдэж, measurement ±σ-г бүрдүүлнэ;
      desktop UI (`src/ui/main_window.py`), pipeline болон reference capture
      дамжуулна. `tests/test_measurement_quality.py` квадрат нийлбэрийг шалгана.
- [x] **P5 Physical reference workflow.** `scripts/phone_reference_capture.py`:
      trials JSON/CSV, 30–100 fresh frame/зай, reference instrument/resolution/
      uncertainty, `scale_observations.csv`, `trials_summary.csv`; протокол
      `data/phone_benchmark/protocol.json` (0.3–3.0 м + 5 м хүртэл, тусдаа
      calibration/validation/final holdout session). Бодит утасгүй тул бодит
      туршилт хийгдээгүй; `per_trial.csv` нь `UNVERIFIED`.
- [x] **P6 iOS RGB-only source.** `MeasurementPipeline.swift` нь
      `depthSource = .monocular` + `CoreMLDepthProvider`; LiDAR provider,
      sceneDepth/confidenceMap/AVDepthData код/UI хасагдсан;
      `DepthSource` (OVM3DCore) нь зөвхөн `.monocular`;
      `RGBIntrinsicDelivery.swift` AVFoundation intrinsic helper нэмсэн
      (`// VERIFY-ON-MAC`). Linux дээр Swift `OVM3DCore` 94 тест pass;
      iOS app compile/device **UNVERIFIED**.
- [x] **P7 Replay benchmark, demo, artifacts.** TUM desk2 RGB 127 frame-ийг
      phone pipeline-аар replay (profile `replay_tum_desk2.yaml`,
      `calibrated: false`, phone биш): 127/0 error, GPU detector p50/p95
      77.8/94.6 ms, depth 142.0/179.9 ms, E2E 229.0/281.2 ms, 4.01 FPS;
      `laptop` 34 + `cup` 1 бүгд `ESTIMATED` (35). `results/phone_benchmark/*`
      (baseline/final metrics, CSV, environment, 5 plots, pixel stats),
      `results/demo/phone_rgb_only_demo.mp4` (127 frame, 1280×536, 10 fps,
      12.7 s, decode 127/127), screenshot PNG, GIF 1.7 MB. TUM holdout
      baseline MAE 560.5 → final 207.5 мм (offline evaluator), гэхдээ
      phone-recorded accuracy биш. Production uncertainty ±1σ/±2σ coverage
      78.8%/94.1% (TUM replay offline).
- [x] **P8 Tests/ruff/Swift/self-test.** Python 196 passed, ruff clean,
      Swift 94 passed, `--self-test` OK. CI PR #3 run `50055520475`
      Ubuntu/Windows/Swift бүгд PASS.
- [ ] **Physical phone (blocked).** iPhone 15 Pro Max USB/Wi-Fi stream,
      бодит phone profile calibration, 0.3–5 м physical reference trials,
      phone holdout accuracy, 30 мин thermal/device test — энэ орчинд
      төхөөрөмж/stream байхгүй тул **UNVERIFIED**.
- [ ] **iOS Mac build/device test (blocked).** Apple framework-ууд Linux дээр
      compile хийх боломжгүй; `RGBIntrinsicDelivery` болон app UI-г Mac дээр
      `xcodegen generate` + `xcodebuild`-ээр шалгана.

### Decision log

- Replay fixture-ийг `phone_recorded: false`, `replay_fixture: true`,
  `physical_phone_holdout: UNVERIFIED` гэж бүх JSON/CSV/демо metadata-д
  тодорхой тэмдэглэсэн; TUM holdout-ыг phone accuracy гэж тайлбарлахгүй.
- `phone_profile` mismatch бүрд `ESTIMATED` + шалтгаан; replay profile
  `calibrated: false` тул бүх live/replay хэмжилт `ESTIMATED` (буруу
  `VALIDATED` шошго гаргахгүй).
- Production uncertainty-д validation RMSE-г абсолют загварын алдаа болгон
  нэмсэн (relative-only coverage 42.6% байсныг бодит 78.8% болгосон).
- Legacy ESP32/ToF кодыг бүрэн устгахгүй (user backup/түүх хамгаалах);
  харин default-аар унтрааж, desktop production модулиудаас импортыг
  салгасан. iOS-д LiDAR/ARKit гүнийг source-оос хассан.
