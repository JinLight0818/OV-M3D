# Third-party notices

This repository contains no model weights. The user builds or downloads them
separately with `scripts/fetch_models.sh`. The large `.mlpackage`/`.mlmodelc`
artifacts are git-ignored.

## YOLO-World v2-S detector

- Upstream: https://github.com/AILab-CVC/YOLO-World
- Ultralytics implementation and export tooling: AGPL-3.0
- The detector is exported with a fixed vocabulary by `scripts/export_coreml.py`.
- The OV-M3D Python project is also AGPL-3.0-only. Keep the repository's
  license and attribution notices when redistributing a bundled app.

## Depth Anything V2 Small (metric indoor fine-tune)

- Upstream code: https://github.com/DepthAnything/Depth-Anything-V2 (Apache-2.0)
- Checkpoint used:
  `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`
- The upstream project states that the Small model is Apache-2.0, while
  Base/Large/Giant checkpoints are CC-BY-NC-4.0. The Hugging Face metadata for
  the metric small fine-tune does not repeat a `license` field, so verify the
  exact checkpoint's license before redistributing it. This app does not commit
  or bundle the weights.
- Apple's published `DepthAnythingV2SmallF16` Core ML build is relative depth,
  not metric. It is not used by this app for XYZ measurements.

## Apple frameworks

ARKit, Vision, Core ML, SwiftUI and related SDKs are provided under Apple's
SDK/licence terms. No Apple binary is included in this repository.
