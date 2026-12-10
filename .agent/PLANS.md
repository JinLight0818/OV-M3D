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
