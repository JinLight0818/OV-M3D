# Model files

This directory is intentionally empty in git. Core ML packages are larger than
50 MB and are built on a Mac.

Required artifacts (compiled `.mlmodelc` directories):

- `OVM3DDetector.mlmodelc` and `OVM3DDetector.labels.json`
- `DepthAnythingV2MetricIndoorSmall.mlmodelc` for non-LiDAR iPhones

Run `scripts/fetch_models.sh --install` on the Mac. It exports the YOLO-World
detector with a fixed vocabulary and the metric Depth Anything V2 Small model,
then compiles both with `xcrun coremlcompiler`. Run `xcodegen generate` once;
a post-build phase copies any present `.mlmodelc`/labels into the app bundle, so
the project can also be generated and built without model files. The model files
are ignored by `.gitignore` and are not committed.

Apple's published `DepthAnythingV2SmallF16` is a **relative-depth** model, so it
is not used for metric XYZ measurements. The script exports
`Depth-Anything-V2-Metric-Indoor-Small-hf` instead. Upstream states the small
checkpoint is Apache-2.0; base and large checkpoints are non-commercial and must
not be substituted. The HF metadata for the metric small fine-tune does not
repeat a license field, so verify it before redistributing. See
`THIRD_PARTY_NOTICES.md`.
