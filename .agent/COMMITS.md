# OV-M3D iPhone commits

The repository was writable, so Conventional Commits were created directly on
`main`. Nothing was pushed. Pre-existing desktop commits/working-tree changes
were not reset or amended.

| Hash | Message |
|---|---|
| `8ee3ef9` | `feat(core): add Linux-testable OV-M3D measurement engine` |
| `d7261f6` | `feat(ios): add ARKit depth, Vision detection and measurement UI` |
| `c5c3862` | `build(models): add Core ML export and fetch scripts` |
| `18e9da7` | `docs(iphone): add Mongolian guide, plan and manual checks` |
| `c54093a` | `chore: ignore Swift package and Core ML build outputs` |
| `d938acf` | `docs(agent): record iPhone commit log` |
| `38257c5` | `fix(ios): copy compiled models in build phase and show XYZ` |
| `cefb868` | `docs(models): record license checks and XcodeGen verification` |
| `856565b` | `fix(detection): accept padded class channels in YOLO tensors` |
| `391eb50` | `docs: update test count and padded detector layout` |
| `0bdd9de` | `chore: ignore the model export virtualenv` |
| `88dc84a` | `docs(agent): refresh iPhone commit log` |
| `db2c1fc` | `docs(agent): refine final verification notes` |
| `4bcf58f` | `build(ios): pin minimal Swift concurrency checking` |
| `a7ad575` | `fix(ios): harden depth validation and photo sharing` |
| `6a7f496` | `docs(ui): clarify calibration distance origin` |
| `6b2be68` | `refactor(ios): remove unused image and depth helpers` |

The partial `.gitignore` commits include only the iOS additions; pre-existing
desktop `.gitignore` edits remain unstaged in the working tree. Other unstaged
desktop changes from earlier work were deliberately left alone.

## 2026-12-17 desktop measurement quality / calibration branch

Branch `feat/measurement-quality-calibration` (base `iphone-app` @ `87d2db3`).
`models_backup/` stayed untracked and untouched.

| Hash | Message |
|---|---|
| `eb2dac5` | `feat(core): add measurement quality, multi-point scale calibration and robust ToF` |
| `6c403f8` | `feat(ui): add calibration wizard, multi-point scale dialog and quality status` |
| `b2fcd53` | `feat(swift): add shared fixture parity and multi-point calibration` |
| `15d3e8b` | `docs: document measurement quality, calibration workflow and verification` |
| `a704a72` | `ci: add X11 Qt libs, Windows file lock fallback and Linux Swift job` |
| `e9af641` | `ci: force UTF-8 Python output and skip bash helper tests without bash` |
| `e580117` | `test: skip bash helper contract on Windows` |
| `8c06555` | `fix(ui): tolerate Windows temp cleanup during synthetic self-test` |

## 2026-12-17 real TUM RGB-D video benchmark

PR #1 merged to `iphone-app` (`fffe8e8`), PR #2 merged to `main` (`d222948`);
new work is on PR #3 from `feat/measurement-quality-calibration` to `main`.

| Hash | Message |
|---|---|
| `19a24dc` | `feat(measurement): flag extrapolated profile measurements as ESTIMATED` |
| `b0d92e1` | `feat(benchmark): add TUM RGB-D benchmark protocol, evaluator and demo tools` |
| `076bc83` | `docs(benchmark): record TUM RGB-D baseline/final metrics, plots and demo` |
| `709bafb` | `docs: report TUM RGB-D real-video benchmark and limitations` |
| `ac9610b` | `test: wait for recovered frame after stream reconnect on slow CI` |

## 2026-12-17 Phone RGB-only production pipeline

PR #3 (https://github.com/JinLight0818/OV-M3D/pull/3), branch
`feat/measurement-quality-calibration`; CI run `50055520475` —
Ubuntu 24.04, Windows, Swift-core бүгд PASS (196 Python + 94 Swift).
Physical iPhone/USB/Wi-Fi, бодит ruler reference болон iOS Mac build нь
**UNVERIFIED**; TUM replay fixture нь `phone_recorded: false`.

| Hash | Message |
|---|---|
| `028b0ad` | `feat(rgb-only): make phone RGB the production input and remove sensor depth` |
| `4d54adc` | `feat(calibration): add phone RGB camera profile, manifest and reference protocol` |
| `9b1364f` | `feat(phone): add RGB-only pipeline, reference capture and replay benchmark artifacts` |
| `dab7895` | `docs: document phone RGB-only pipeline, profile and physical verification steps` |
