# OV-M3D Desktop — iPhone USB-C ба гүйцэтгэлийн тайлан

## Товч дүгнэлт

`iphone-app` branch дээр Python desktop апп-д iPhone-ыг USB-C кабелиар
холбох туслах скрипт, DroidCam Wi-Fi/USB preset, sysfs камерын жагсаалт,
latest-frame latency HUD, per-stage timing, GPU fallback-ийн шалтгаан,
CPU/GPU benchmark болон хэмжилт идэвхгүй горимыг нэмсэн. Swift/iOS файлуудыг
хөндөөгүй.

USB/DroidCam/iGPU-ийн physical зам бодитоор ажиллаж байгааг энд баталж
чадахгүй. Энэ орчинд iPhone, USB-C кабель, DroidCam төхөөрөмж байхгүй.
Тиймээс тэдгээрийг **UNVERIFIED** гэж тодорхой тэмдэглэсэн.

## Автоматаар батлагдсан

- `QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q` —
  **126 passed**.
- `ruff check src tests scripts/bench_pipeline.py` — **All checks passed**
  (ruff 0.17.6).
- `bash -n scripts/iphone_usb.sh` — syntax OK.
- `shellcheck scripts/iphone_usb.sh scripts/fetch_models.sh` — clean
  (ShellCheck 0.11.0).
- `scripts/bench_pipeline.py --help` — exit 0.
- Загвар дутуу үед bench скрипт export командыг хэвлэж exit 1 болохыг тестээр
  шалгасан.
- `ov-m3d-desktop --self-test` offscreen — MainWindow/Detector/Depth OK.
- Sysfs fake directory-ээр `/dev/video*` нэр, `CAP_V4L2` + MJPG + buffer=1,
  preset/QSettings, camera coalescing, frame age/FPS/drop HUD, detection-only
  mode, fallback reason, timing aggregation-ийг fake source-уудаар шалгасан.
- `apt-cache` шалгалт: `idevice_id` → `libimobiledevice-utils`,
  `iproxy` → `libusbmuxd-tools`, `usbmuxd` суусан. USB командууд энд байхгүй
  үед скрипт sudo ажиллуулахгүйгээр зөв apt мөрийг хэвлэж exit 2 болсныг
  ажиллуулж шалгасан.

## Гүйцэтгэлийн анхны дүгнэлт

`scripts/bench_pipeline.py`-г энэ орчин дээр бодит OpenVINO IR-үүдээр
(5 measured frame + 1 warmup, `assets/docs/indoor_cup_desk.png`) ажиллуулсан.
Энэ нь iPhone эсвэл physical гараар хийсэн шалгалт биш:

| Хэсэг | Mean | p95 | FPS |
|---|---:|---:|---:|
| Detector CPU | 278.7 ms | 385.3 ms | ~3.6 |
| Depth CPU | 544.9 ms | 754.7 ms | ~1.8 |
| Depth GPU (OpenVINO) | 111.0 ms | 116.5 ms | ~9.0 |

Ижил process дээр GPU depth ашигласан detector хэмжилт 358.3 ms байсан ч
detector нь CPU дээр ажилладаг. Дүгнэлт: **Wi-Fi/кабель хоцролтоос гадна
локал inference өөрөө аль хэдийн ноцтой bottleneck байж болно**. Default
`depth_every_n_frames`-ийг 2-оос 4 болгож, CPU үед 4–6 сонгохыг UI болон
зааварт тусгасан. GPU-ийн бодит production гүйцэтгэл, iGPU зам нь
**UNVERIFIED**; physical шалгалтаар дахин батална.

## UNVERIFIED hardware замууд

- `usbmuxd` + `iproxy`-оор iPhone дээрх DroidCam-ын 4747 порт руу хүрэх эсэх.
- iPhone Trust/pairing, кабель, usbmuxd udev/service.
- Браузераар `http://127.0.0.1:4747/video` видео тогтвортой урсах эсэх.
- DroidCam Linux client-ийн iOS USB + v4l2loopback path B.
- Physical V4L2 камер, iGPU, thermal, бодит Wi-Fi vs USB frame age/FPS.
- Эдгээрийг `MANUAL_CHECKS.md`-ийн 1–7 дарааллаар шалгаж, үр дүнг бичнэ.

## Гол шийдвэрүүд

1. Path A-г хамгийн бага кодын зам гэж сонгосон: одоогийн HTTP video reader
   хэвээр, зөвхөн USB TCP tunnel. Гэхдээ хүрэх эсэх нь бодит шалгалтаас
   хамаарна.
2. Скрипт нь sudo ажиллуулахгүй. `libimobiledevice-utils` ба
   `libusbmuxd-tools` гэсэн багцын нэрийг apt-cache-аар шалгаж, зөвхөн
   хэрэглэгчид хэвлэнэ.
3. Camera picker нь `/sys/class/video4linux/*/name`-ыг уншина; sysfs байхгүй
   үед index-ийн fallback. Linux дээр `CAP_V4L2`, MJPG, сонгосон resolution,
   `CAP_PROP_BUFFERSIZE=1`.
4. Wi-Fi (DroidCam), iPhone USB (127.0.0.1:4747), Custom preset нэмж, сүүлийн
   сонголтыг QSettings-д хадгална. URL-ийн userinfo/query/fragment хуучин
   redaction хэвээр.
5. URL болон camera source хоёуланд нь capacity-1 latest-frame coalescing
   ашиглана. Source FPS, frame age ms, dropped frames-ыг HUD-д харуулна.
6. Timing-ийг immutable `Frame`/`FrameJob` timestamp-аар дамжуулж, GUI thread
   дээр source-ийн mutable талбарыг уншихгүй.
7. `DepthEstimator`/`Runtime` нь GPU→CPU fallback-ийн exception текстийг
   хадгалж, worker → HUD/status bar/log руу дамжуулна.
8. `Идэвхгүй хэмжилт` үед detector ажиллаж, detection-only box гарна; depth
   ажил илгээхгүй, ирсэн depth-ийг алгасна.
9. CPU default depth interval 4. Detector downscale 0.75×/0.5× нь зөвхөн
   preprocessing-ийг багасгана; model input 640 хэвээр гэдгийг docs-д
   тодорхой бичсэн.
10. 66 pre-existing ruff issue-ийг safe/unsafe auto-fix болон зөвхөн
    worker-boundary broad exception/ValueError contract-д зориулсан
    `BLE001`/`TRY004` lint config-оор цэвэрлэсэн.

## Хэрэглэгчийн эхний 3 алхам

1. **Утас ба багц бэлтгэх.**
   ```bash
   sudo apt install libimobiledevice-utils libusbmuxd-tools
   systemctl status usbmuxd
   idevice_id -l
   ```
   iPhone-оо нээж, USB-C кабелиар холбож, **Trust this computer** дарна.
   `idevice_id -l` хоосон бол кабель/Trust/usbmuxd-ийг шалгана.

2. **Tunnel нээж, браузераар батлах.**
   ```bash
   scripts/iphone_usb.sh 4747 4747
   ```
   Скрипт `PROBE: OK` ба `http://127.0.0.1:4747/video` хэвлэнэ. Браузераар
   энэ URL-ыг нээж, видео тогтвортой урсаж байгааг батална. Энэ алхам
   UNVERIFIED; browser амжилттай болсны дараа л апп-д оруулна.

3. **Апп ба benchmark.**
   ```bash
   QT_QPA_PLATFORM=xcb .venv-desktop/bin/ov-m3d-desktop
   ```
   **Stream preset → iPhone USB (127.0.0.1:4747)** → Connect. HUD-ийн source
   FPS/frame age/drop болон stage ms-ийг Wi-Fi үетэй харьцуулна. Дараа нь:
   ```bash
   .venv-desktop/bin/python scripts/bench_pipeline.py \
     --image assets/docs/indoor_cup_desk.png --depth-device CPU
   .venv-desktop/bin/python scripts/bench_pipeline.py \
     --image assets/docs/indoor_cup_desk.png --depth-device GPU
   ```
   Хэрэв frame age өндөр, inference ms хэвийн бол кабель/Wi-Fi; inference ms
   өндөр бол CPU/GPU depth interval/downscale тал руу харна. Path A болохгүй
   бол MANUAL_CHECKS.md-ийн path B (DroidCam client → v4l2loopback) руу шилжинэ.

## Файлын өөрчлөлт

- `scripts/iphone_usb.sh`, `scripts/bench_pipeline.py`
- `src/media/devices.py`, `src/media/media_source.py`
- `src/ui/controls.py`, `src/ui/main_window.py`, `src/ui/viewport.py`,
  `src/ui/worker.py`, `src/ui/desktop.py`
- `src/models/runtime.py`, `src/models/detector.py`, `src/models/depth_estimator.py`
- `src/diagnostics/timing.py`
- `config/default_config.yaml`, `pyproject.toml` (ruff config only)
- tests: device/sysfs, V4L2, presets, timing HUD, camera coalescing,
  measurement-off, fallback reason, downscale, timing aggregation, bench CLI,
  USB helper syntax/help
- `README.md` desktop section, `MANUAL_CHECKS.md`, `README-desktop.md`,
  `.agent/PLANS.md`, `.agent/REPORT.md`, `AGENTS.md`

## Хязгаарлалт

- Physical iPhone/USB/DroidCam, iGPU, V4L2 камер, browser stream,
  hardware Trust/pairing, thermal, бодит frame age/FPS — бүгд UNVERIFIED.
- `iproxy` зөвхөн TCP proxy; video decode/FFmpeg болон DroidCam серверын
  бодит 4747 listening interface-аас хамаарна.
- `droidcam-cli` iOS USB-ийн яг аргументыг official docs дээр баталж
  чадаагүй тул таамаглаагүй; GUI client/v4l2loopback замыг ашиглана.
- Local benchmark нь зөвхөн энэ host-ийн нэг зураг дээрх inference; iPhone
  эсвэл хэрэглэгчийн iGPU-ийн баталгаа биш.
- Free-account/Swift/App Store ажлын хүрээнээс гадуур.
