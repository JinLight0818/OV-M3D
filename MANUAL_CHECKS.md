# OV-M3D гар шалгалтын нэгдсэн жагсаалт

> **UNVERIFIED:** iPhone 15 Pro Max, USB-C кабель, DroidCam, Ubuntu-ийн
> physical camera, iGPU зэргийг энэ ажлын орчинд шалгах боломжгүй байсан.
> Доорх 1–7-г зөвхөн хэрэглэгч Mac/Ubuntu физик орчинд гүйцэтгэнэ. Linux дээр
> зөвхөн unit/UI test, syntax, багцын нэр, fake source-ууд шалгагдсан.

## Desktop: iPhone USB-C ба гүйцэтгэлийн шалгалт

### 0. Linux дээр аль хэдийн шалгагдсан

- [x] `QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q` —
      196 passed (USB/UI/timing fake source, phone RGB-only/profile/pipeline/benchmark тестүүд орно).
- [x] `.venv-desktop/bin/python -m ruff check src tests scripts hooks`
      — All checks passed.
- [x] `bash -n scripts/iphone_usb.sh` — syntax OK.
- [x] `.venv-desktop/bin/shellcheck scripts/iphone_usb.sh scripts/fetch_models.sh`
      — clean (ShellCheck 0.11.0).
- [x] `scripts/bench_pipeline.py --help` — exit 0; missing-model path exit 1
      болон export командыг тестээр шалгасан.
- [x] `apt-cache` дээр `libimobiledevice-utils` (idevice_id) ба
      `libusbmuxd-tools` (iproxy) байгааг шалгасан; скрипт sudo ажиллуулахгүй.

### 1. iPhone-ыг idevice_id-ээр харах

```bash
idevice_id -l
```

Хүлээгдэх: утасны UDID нэг буюу хэд хэдэн мөрөөр гарна. Хоосон бол:

```bash
systemctl status usbmuxd
```

Утас нээлттэй, Trust хийгдсэн, өгөгдөл дамжуулдаг кабель, зөв порт байх
ёстой. `usbmuxd` идэвхгүй бол зөвхөн хэрэглэгч өөрөө
`sudo systemctl restart usbmuxd` ажиллуулна; repo script үүнийг хийхгүй.

### 2. iproxy tunnel эхлүүлэх

```bash
cd /home/jinlight/OV-M3D
scripts/iphone_usb.sh 4747 4747
```

Хүлээгдэх (жишээ):

```text
usbmuxd: active
Илэрсэн iPhone:
  <UDID>
iproxy-г эхлүүлж байна: 127.0.0.1:4747 -> iPhone:4747
PROBE: OK — HTTP/1.1 200 OK
...
Апп-д тавих URL:
  http://127.0.0.1:4747/video
```

`PROBE: FAIL` гарвал скрипт туслах шалтгаан хэвлэнэ. DroidCam `HEAD`-ийг
дэмжихгүй байж болзошгүй тул 3-р алхам заавал хийгдэнэ. Скриптийг Ctrl-C
хийхэд iproxy зогсох ёстой.

Хэрэв команд дутуу бол скрипт зөвхөн дараах мөрийг хэвлэнэ (sudo-г өөрөө
ажиллуулахгүй):

```bash
sudo apt install libimobiledevice-utils libusbmuxd-tools
```

### 3. Браузераар видео шалгах

Браузераар нээнэ:

```text
http://127.0.0.1:4747/video
```

Хүлээгдэх: DroidCam-ын видео тасралтгүй, хөлдөхгүй, хэт удаан delayгүй
урсана. Энэ бол path A-ийн хамгийн чухал шалгалт. Браузераар урсахгүй бол
апп-д оруулахгүй; DroidCam сервер, Trust, usbmuxd, портыг дахин шалгана.
Энэ алхам бүхэлдээ **UNVERIFIED**; browser-ийн бодит FPS/хоцролтыг тэмдэглэнэ.

### 4. Апп-д USB preset-ээр холбох

```bash
QT_QPA_PLATFORM=xcb .venv-desktop/bin/ov-m3d-desktop
```

- Эх сурвалж → **Stream preset** → **iPhone USB (127.0.0.1:4747)**.
- **Connect Stream**.
- Хүлээгдэх: `IP camera stream · амьд`; HUD-ийн timing мөрөнд source FPS,
  frame age, dropped, capture/detector/depth/measure/render/E2E харагдана.
- Камерын жагсаалтад `/dev/video*` нэрс харагдана; **↻** товчоор дахин уншина.
- GPU→CPU fallback гарвал status bar/HUD-д exception текст 12 секунд харагдана.

### 5. Wi-Fi ба USB-ийг харьцуулах

1. Wi-Fi preset эсвэл Custom `http://192.168.0.224:4747/video`-оор холбогдоно.
2. 60 секунд тогтвортой байлгаж, HUD-ийн `Эх ... fps`, `frame age ... ms`,
   `drop ...` болон inference мөрүүдийг тэмдэглэнэ.
3. USB preset рүү шилжиж, ижил 60 секунд хэмжинэ.
4. Дараах дүгнэлтийг бичнэ:
   - frame age USB дээр мэдэгдэхүйц бага, inference ms ижил → сүлжээ/DroidCam;
   - frame age ижил, detector/depth ms өндөр → локал inference;
   - хоёулаа муу → CPU/GPU ачаалал + камерын resolution/fps.
5. `--diagnose` болон app log дахь `TIMING ...` мөрүүдийг хавсаргана.
   Log нь 30 HUD update тутам capture/detector/depth/measure/render/E2E-ийн
   mean/p95-г бичнэ.

### 6. CPU vs GPU benchmark

```bash
.venv-desktop/bin/python scripts/bench_pipeline.py \
  --image assets/docs/indoor_cup_desk.png --frames 50 --warmup 3 \
  --detector-device CPU --depth-device CPU
.venv-desktop/bin/python scripts/bench_pipeline.py \
  --image assets/docs/indoor_cup_desk.png --frames 50 --warmup 3 \
  --detector-device GPU --depth-device GPU
```

Хүлээгдэх: detector CPU/GPU болон depth CPU/GPU нь ижил зураг дээр
mean/p95/FPS, actual device, fallback reason, concurrent pipeline FPS-ийг
хэвлэнэ. Загвар байхгүй бол export команд хэвлэгдээд exit 1 болно. Энэ
орчинд OpenVINO CPU/GPU бодит төхөөрөмжөөр ачаалагдаж, 50 кадрын хэмжилт
амжилттай болсон (дэлгэрэнгүй `.agent/PLANS.md`); камер/дэлгэц/thermal зам
доорх шинэ хэсгээр **UNVERIFIED** хэвээр.

Тохируулга:

- GPU detector нь хэмжилтээр ~5.2× хурдан; GPU байхгүй эсвэл GPU гаралт
  NaN/Inf бол CPU fallback шалтгааныг status bar/HUD-д харна;
- depth CPU бол **Гүн алхам**-ыг 4–6 болгоно;
- detector CPU үед **Detector алхам** 2–3 нь predicted frame-ээр дамжуулан
  combined FPS-ийг нэмэгдүүлнэ; GPU+GPU үед depth bottleneck тул нэмэгдэхгүй;
- **Detector жижигрүүлэх** 0.75×/0.5× нь preprocessing-ыг багасгана, гэхдээ
  model input 640 хэвээр тул inference-ийн хурд их өөрчлөгдөхгүй;
- зөвхөн detector хурдыг хэмжих бол **Идэвхгүй хэмжилт**-ийг асаана.

### 7. Path A болохгүй бол Path B

DroidCam-ийн албан ёсны Linux хуудаснаас батлагдсан
(<https://www.dev47apps.com/droidcam/linux/>): iOS USB холболт `usbmuxd`
ашиглана; GUI client эсвэл `droidcam-cli` бий; видео нь `v4l2loopback-dkms`
эсвэл DroidCam-ийн `v4l2loopback-dc`-ээр `/dev/video*` болно. Ubuntu дээр
`v4l2loopback-dkms`, `v4l-utils` пакетууд apt-cache-д байгааг шалгасан.

Албан ёсны хуудсанд `droidcam-cli`-ийн iOS USB-ийн яг аргумент бичээгүй тул
энд таамагласан команд оруулаагүй. Хийх дараалал:

1. DroidCam-ийн official зааврын дагуу `v4l2loopback`-ыг суулгана;
   энэ repo/system script нь sudo эсвэл модуль ачаалах үйлдэл хийхгүй.
2. DroidCam GUI client-ыг нээж, iOS USB төхөөрөмжөө сонгоно.
3. `lsmod | grep v4l2loopback` (DroidCam-ийн DC модуль бол
   `v4l2loopback_dc`) болон `/dev/video*` гарч байгааг шалгана.
4. Апп-ын **Камер** жагсаалтыг **↻**-ээр шинэчилж, DroidCam/loopback нэрийг
   сонгоно.
5. Камер нээгдэж, HUD-д source FPS/frame age харагдана. Path B мөн
   **UNVERIFIED**.

### Хэмжилтийн бүртгэл

| Огноо | Зам | Кабель/сүлжээ | Source FPS | Frame age ms | Drop | Detector ms | Depth ms | E2E ms | Тэмдэглэл |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| | A USB | | | | | | | | |
| | Wi-Fi | | | | | | | | |
| | B v4l2 | | | | | | | | |

---

## iPhone апп — хуучин гар шалгалтын жагсаалт

Linux дээр `swift test` ажиллана. Доорх зүйлсийг Mac болон физик iPhone дээр
гүйцэтгэнэ. `// VERIFY-ON-MAC` гэж код дотор тэмдэглэсэн API бүр энд байна.
Алдаа гарвал Xcode console, төхөөрөмжийн модель, iOS хувилбар, гүний эх сурвалж,
гэрэлтүүлэг, хэмжсэн зайг хамт тэмдэглэнэ.

## 0. Linux дээр хийгдсэн шалгалт

- [x] `swift test` — 94 тест, 0 failure (Apple framework-гүй `OVM3DCore`).
- [x] `python3 -m py_compile scripts/export_coreml.py`.
- [x] `bash -n scripts/fetch_models.sh`.
- [x] `swift build` (Linux, debug) — success.
- [x] XcodeGen 2.x-ийг Linux дээр build хийж `xcodegen generate` ажиллуулсан;
      `OVM3D.xcodeproj` үүссэн. (iOS build, ARKit, Vision, Core ML Linux дээр
      боломжгүй хэвээр.)

## 1. Mac дээр build

- [ ] macOS 14+; Xcode 15.4+; `xcodegen` суулгасан.
- [ ] `scripts/fetch_models.sh --install` амжилттай; дараах файлууд байна:
      `OVM3DDetector.mlmodelc`, `OVM3DDetector.labels.json`,
      `DepthAnythingV2MetricIndoorSmall.mlmodelc`.
- [ ] `xcodegen generate` алдаагүй; `OVM3D.xcodeproj` үүссэн. Linux дээр
      generation аль хэдийн шалгагдсан; Mac дээр зөвхөн Xcode build-ийг шалгана.
- [ ] `xcodebuild -project OVM3D.xcodeproj -scheme OVM3D -sdk iphonesimulator
      -destination 'generic/platform=iOS Simulator' build` амжилттай.
- [ ] Загваргүйгээр ч build болно; апп нээгдэхэд "Танигчгүй"/"Гүний загваргүй"
      гэсэн монгол мессеж гарна.
- [ ] Signing & Capabilities → Team сонгож, physical iPhone дээр суулгасан.
      Үнэгүй Apple ID бол 7 хоногийн provisioning болон Trust developer profile
      алхмыг шалгана.
- [ ] `Info.plist`-ийн `NSCameraUsageDescription` монгол хэлээр харагдана;
      portrait + landscape эргэлт ажиллана.

## 2. Камер, зөвшөөрөл, тасалдал

- [ ] Анх нээхэд камерын зөвшөөрөл асууна; "Зөвшөөрөх" үед preview гарна.
- [ ] "Зөвшөөрөхгүй" үед монгол мессеж, "Тохиргоог нээх" товч гарна.
      Settings-ээс зөвшөөрөл өгч буцаж ирэхэд камер сэргэнэ.
- [ ] Control Center / notification / камер ашиглах өөр апп-аар interruption
      үүсгэхэд "Камер түр зогссон" мессеж; буцаж ирэхэд preview, хэмжилт
      үргэлжилнэ.
- [ ] Аппыг background → foreground хийхэд ARSession дахин эхэлж, track ID
      хуучин түүхээс буруу үсрэхгүй.
- [ ] Камерын preview болон box overlay хоорондын зөрүү бүх orientation дээр
      харагдахгүй (доорхи orientation шалгалт).

## 3. Production RGB-only — LiDAR/sceneDepth хасагдсан эсэх

`2026-12-17`-ны өөрчлөлтөөр iPhone апп-ын production inference нь зөвхөн
RGB камер + intrinsic metadata ашигладаг. LiDAR, ARKit `sceneDepth`,
`smoothedSceneDepth`, `AVDepthData`, `confidenceMap`, `LiDARDepthProvider`
кодыг app source-оос бүрэн хассан; `DepthSource` нь зөвхөн `.monocular`.

- [ ] Mac дээр `xcodegen generate && xcodebuild ... build` амжилттай;
      `OVM3DApp/Sources` болон `Sources/OVM3DCore`-д дээрх тэмдэгтүүд
      байхгүйг `rg -n "sceneDepth|smoothedSceneDepth|AVDepthData|LiDAR|\.lidar"`
      (хоосон гаралт) болон Linux дээрх
      `pytest -q tests/test_phone_rgb_only.py` static scan-аар батална.
- [ ] Цонх/UI дээр LiDAR калибровк эсвэл LiDAR гүний эх сурвалжийн сонголт
      байхгүй; зөвхөн RGB монокуляр гүн болон "Масштаб тохируулаагүй"
      анхааруулга харагдана.
- [ ] `MeasurementPipeline` нь `.monocular` + `CoreMLDepthProvider`-ийг л
      ачаалж, ARKit-ийг RGB `capturedImage` болон `camera.intrinsics`-д л
      ашиглаж байгааг Xcode debugger-ээр шалгана. `// VERIFY-ON-MAC`.
- [ ] `RGBIntrinsicDelivery.enableIfSupported(on:)` нь
      `isCameraIntrinsicMatrixDeliverySupported` / `isCameraIntrinsicMatrixDeliveryEnabled`
      API-г дуудаж, AVFoundation intrinsic matrix ирж байгааг Mac/device дээр
      шалгана. `// VERIFY-ON-MAC` — Linux дээр compile хийх боломжгүй.
- [ ] Камерын зөвшөөрөл өгөхгүй, interruption, background→foreground үед
      LiDAR/ARKit sceneDepth-тэй холбоотой crash/мессеж гарахгүй.

## 4. RGB-only монокуляр зам (бүх iPhone)

- [ ] HUD дээр "Монокуляр"; "Масштаб тохируулаагүй" улбар шар анхааруулга
      гарна.
- [ ] Гүний загвар ачаалагдаж, хэмжилт гарч эхэлнэ. `// VERIFY-ON-MAC` —
      Core ML загварын input нь 518×392, output нь метр гэдгийг
      `coremltools` spec болон апп-ын "Гүний загвар метрээр гаралт өгөхгүй"
      шалгалтаар батална.
- [ ] "Зай" → цэг сонгох → туузаар 1.0 м хэмжиж оруулах → коэффициент хадгалагдана.
      Дахин 2 цэг нэмж, медиан коэффициентийг шалгана.
- [ ] Калибровк хийсний дараа 0.5, 1.0, 2.0, 3.0 м-д хэмжиж, зорилт **±10%**
      дотор эсэхийг тэмдэглэнэ.
- [ ] Аппыг хааж дахин нээхэд ижил төхөөрөмж, ижил native нягтралд
      "Калибровк OK" хэвээр байна. `UserDefaults` key нь model identifier +
      native resolution.
- [ ] Камерын native нягтрал өөрчлөгдөх (жишээ нь өөр формат) үед хуучин
      коэффициент буруу хэрэглэгдэхгүй.
- [ ] Калибровк хийхээс өмнө `calibrated=false`, дараа нь `true` snapshot-д
      харагдана.

## 5. Orientation ба hit testing

- [ ] Portrait: overlay, box, A→B цэгүүд камерын дүрсэн дээр яг таарна.
- [ ] Landscape left/right: `// VERIFY-ON-MAC` — UIDevice orientation-ийг
      `ImageRotation` руу хөрвүүлэх mapping болон ARSCNView-ийн preview
      эргэлт таарна.
- [ ] Portrait upside down (хэрэв дэмжсэн бол) ижил.
- [ ] Overlay-ийн аль нэг объект дээр дарахад A/B цэг буруу байрлалд
      очихгүй; бүх hit test нь `AspectFillMapper`-ээр дамжина.
- [ ] Local notification/status bar-аас буцаж ирэхэд orientation mapping
      дахин зөв болно.
- [ ] Camera preview aspect-fill талбарын гадна талд дарвал цэг
      бүртгэгдэхгүй.

## 6. Танигч / Vision / Core ML

- [ ] `coremltools`-оор `OVM3DDetector.mlpackage`-ийн output names, shapes,
      coordinate normalization, padded class channels (жишээ нь 80) байгаа эсэхийг
      хэвлэж тэмдэглэнэ. `// VERIFY-ON-MAC`.
- [ ] Хэрэв гаралт нь `confidence` + `coordinates` бол `decodeSplit`; нэг tensor
      бол `YOLODecoder` ашиглагдана. Аль ч тохиолдолд box нь объектын эргэн тойронд
      яг таарна.
- [ ] Vision `.scaleFit` letterbox-той нийцэж, 16:9 камер дээр box доод/дээд
      хэсэгт шилжихгүй. `// VERIFY-ON-MAC`.
- [ ] `OVM3DDetector.labels.json`-той `cup, phone, laptop` сонголт зөв ажиллана.
      Зөвхөн нэг ангилал сонгоход бусад box гарахгүй.
- [ ] Шинэ ангилал нэмэхийн тулд дахин экспортлох шаардлагатайг UI тайлбарлана.
- [ ] 10 FPS орчимд HUD FPS/latency шинэчлэгдэж, main thread block болохгүй.
      Урт inference үед UI эргэлт, товчлуур хариу үйлдэлтэй хэвээр.
- [ ] `imageCropAndScaleOption = .scaleFit`-ийн улмаас үүсэх padding-ыг
      `LetterboxTransform` зөв хасна.

## 7. Snapshot, CSV, session

- [ ] Snapshot авсны дараа Documents/OVM3D дотор `*.json`, `*.csv`, `*.png`
      гурвуулаа байна.
- [ ] JSON нь дараах key-тэй: `timestamp_utc, source, mode, frame_index,
      objects, pairs, calibrated, intrinsics, image_size, prompts,
      depth_device, detector_device, schema_version, ruler_measurements`,
      мөн Python-ийн нэмэлт key-үүд.
- [ ] CSV-ийн эхний 3 byte нь `EF BB BF`; Excel дээр монгол текст зөв харагдана.
- [ ] CSV мөрүүд object/pair/ruler гэж ялгагдана; pair_ids `1-2`.
- [ ] PNG дээрх box, label, A→B зураас нь апп дэлгэцтэй таарна.
      `// VERIFY-ON-MAC` — `ImageRenderer` + `ARSCNView.snapshot` composite.
- [ ] Share sheet-ээр JSON/CSV/PNG-г Files руу хуулж, дахин нээж болно.
      PNG-г Photos руу хадгалах үед `NSPhotoLibraryAddUsageDescription` зөв
      асууна.
- [ ] "Сессиа" нь бүх хадгалсан агшныг `session-*.json` болгож экспортлоно;
      `schema_version`, `calibration_scale` (эсвэл null) агуулна.
- [ ] 200-аас олон snapshot хадгалахад санах ой хэтрэхгүй (session snapshots
      cap 200).
- [ ] Файл бичих үед main thread block болохгүй; том JSON/PNG дээр ч UI
      хариу үйлдэлтэй.

## 8. Thermal / 10 минутын туршилт

- [ ] 10 минут тасралтгүй RGB-only монокуляр (inference + depth) ажиллуулж,
      HUD thermal state "Хэвийн" → "Бага зэрэг дулаан" руу шилжиж болно,
      latency/FPS уналт, crash/black preview гарахгүйг тэмдэглэнэ.
- [ ] serious/critical үед processing interval буурч, апп хариу үйлдэлтэй
      хэвээр; ямар ч тохиолдолд main thread дээр inference хийхгүй.
- [ ] Thermal state буцаж nominal болоход хурд сэргэнэ (эсвэл дахин
      эхлүүлэх шаардлагатайг тэмдэглэнэ).

## 9. Бүх `VERIFY-ON-MAC` зүйлсийн нэгдсэн жагсаалт

- [ ] ARSCNView camera preview болон `AspectFillMapper`-ийн aspect-fill
      нийцэл (portrait + landscape).
- [ ] `RGBIntrinsicDelivery.enableIfSupported(on:)`:
      `isCameraIntrinsicMatrixDeliverySupported` /
      `isCameraIntrinsicMatrixDeliveryEnabled` болон intrinsic matrix-ийн
      утга RGB хүрээтэй нийцэж байгааг Mac/device дээр шалгана.
- [ ] UIDevice orientation → `ImageRotation` (clockwise/counterClockwise/up/down)
      болон `CameraIntrinsics.rotated`-той нийцэх.
- [ ] `CIImage.oriented` + `ImageFactory` rotated image/intrinsics scale.
- [ ] `VNCoreMLModel`/`VNCoreMLRequest` `.scaleFit`, detector output layout
      (raw/split, normalized/pixels), class-aware NMS, letterbox removal.
- [ ] `MLMultiArray`/CVPixelBuffer depth output layout, dtype, units=metres,
      input image 518×392, `CoreMLDepthProvider` metric validation.
- [ ] `coremlcompiler compile` command in `scripts/fetch_models.sh`, resulting
      `.mlmodelc` is in the main bundle and loads on device.
- [ ] `ImageRenderer` + `ARSCNView.snapshot` coordinate space and PNG output.
- [ ] `Info.plist` scene manifest + camera usage description + free-account
      provisioning/trust profile.
- [ ] XcodeGen local Swift package `OVM3DCore` builds from the project; no
      package resolution/network required.
- [ ] `UserDefaults` calibration key per model identifier + native resolution.
- [ ] Documents/OVM3D share sheet opens Files and exports UTF-8 BOM CSV.
- [ ] Production app-д LiDAR/sceneDepth/AVDepthData/`DepthSource.lidar` код
      болон UI байхгүй; `DepthSource` нь зөвхөн `.monocular`.

## 10. Алдаа бүртгэх

| Огноо | Төхөөрөмж / iOS | Загвар | Зай (м) | Гүн | Хэмжсэн (м) | Алдаа % | Тэмдэглэл |
|---|---|---|---:|---|---:|---:|---|
| | | RGB mono | 0.5 | | | | |
| | | RGB mono | 1.0 | | | | |
| | | RGB mono | 2.0 | | | | |
| | | RGB mono | 3.0 | | | | |

## 11. Desktop detector speed / tracking

`// UNVERIFIED` — automated tests cover the logic, but the following need a real
camera/display.

- [ ] **Default GPU detector.** `config/default_config.yaml`-д
      `detector.device: GPU` байна. App-ыг эхлүүлэхэд HUD/status bar
      `Detector: GPU (OpenVINO)` гэж харагдана. GPU байхгүй машин дээр
      `GPU→CPU: ...` шалтгаан 12 секунд харагдаж, detector CPU дээр
      үргэлжлэн ажиллана. Алхам: app нээж, 10 секунд хүлээж, HUD-ийн
      `Detector:` мөр болон status bar-ыг тэмдэглэнэ.
- [ ] **Detector алхам.** Controls → `Detector алхам` = 3. Камерын өмнө нэг
      объект хөдөлгөнө. 10 секундэд:
      - track ID солигдохгүй;
      - 2/3 кадрт хайрцаг тасархай шар, `(P)`/`таамаглал` гэж харагдана;
      - объект кадрын захаас гарахад хайрцаг 1 секундын дотор алга болно;
      - 6-аас олон тасралтгүй таамаглал үлдэхгүй (default
        `max_predict_frames: 6`).
- [ ] **Discontinuity/prompt/source reset.** Дээрх Detector алхам 3 үед:
      видео seek хийнэ, prompt солино, өөр камер/зураг нээнэ. Дараагийн
      хүрээ нь тасархай биш, шинэ бүрэн detector-ийн хатуу хайрцаг байх ёстой;
      хуучин track ID/хайрцаг шинэ эх сурвалж руу “үсрэхгүй”.
- [ ] **Downscale + undistort.** Камерын undistort асаалттай, Detector
      жижигрүүлэх 0.5×. Хайрцаг нь объектын ирмэгтэй давхцаж, зураг
      жижигрүүлсэн/letterbox-оос болж зөрөхгүй. Дараа нь 1.0× болгож ижил
      объект дээр хайрцаг ижил байрлалд байгаа эсэхийг харна. (Автомат тест:
      `test_detector_downscale_maps_letterboxed_box_exactly`,
      `test_image_undistort_is_applied_before_frame_is_returned`.)
- [ ] **IR input size.** `--imgsz 320`-аар export хийсэн IR сонгоход HUD
      `Detector: ... · 320px` гэж харуулна; 640 IR руу буцаахад `640px`
      болно. Export default `models/detector.xml` хэвээр.
- [ ] **FPS HUD.** HUD-д `Detector … fps` ба `Display … fps` тусдаа
      харагдана. Detector алхам 3 үед Detector FPS нь Display FPS-ээс бага
      байх ёстой; таамаглал ажиллаж байгаа ч display гацахгүй.
- [ ] **Newest-frame input.** Камерын удаан горимд (жишээ нь 640×480@15)
      10 секунд ажиллуулж, frame age өсөхгүй; HUD `drop` нь хуучин кадруудыг
      хаясныг харуулна. Mailbox/stream coalescing-ийн автомат тест:
      `test_detector_worker_processes_only_newest_queued_frame`,
      `test_gui_stream_delivery_coalesces_frames_and_preserves_discontinuity`.
- [ ] **Thermal/10 min.** GPU detector + GPU depth-ээр 10 минут ажиллуулж,
      HUD FPS уналт, overpower/thermal throttle, crash байхгүй эсэхийг
      тэмдэглэнэ. Энэ орчинд зөвхөн 50 кадрын богино хэмжилт хийсэн.
- [ ] **Box comparison.** Ижил кадр дээр CPU detector vs GPU detector-ийн
      хайрцгийг харьцуулна: ижил объект дээр IoU өндөр (жижиг ялгаа
      зөвшөөрөгдөнө), ангилал/id ижил. GPU IR өөр precision бол
      `.agent/REPORT.md`-д тэмдэглэнэ.

## 12. Desktop measurement quality, calibration wizard, multi-point scale (2026-12-17)

`// UNVERIFIED` — automated/offscreen tests болон энэ машин дээрх зарим бодит
шалгалт хийгдсэн; доорх физик reference/утас/сенсорын хэсгийг хэрэглэгч
өөрийн орчинд батална.

- [ ] **Бодит камерын калибровк.** `ov-m3d-desktop` → Камерын дотоод үзүүлэлт →
      `Калибровк wizard…` → «Камер эхлүүлэх» (эсвэл 15–25 зурагтай хавтас).
      9×6 дотоод булантай самбарыг төв/зах/quadrant/налуу/ойр-хол байрлалд
      бүрэн харагдуулж «Кадр авах». Бүдэг/таслагдсан/давхардсан кадр
      татгалзаж байгааг харна. Нүдний бодит хэмжээг (жишээ нь 25 мм)
      хэмжиж оруулаад «Тохируулах ба хадгалах». `fit_rms_px ≤ 0.5`,
      `heldout_p95_px ≤ 1.0` байх ёстой; `config/camera_intrinsics.yaml`
      шинэчлэгдэж, `.bak` үүссэн эсэхийг шалгана. «Сүүлчийн backup
      сэргээх» ажиллана. Дараа нь HUD/status-д `calibrated` intrinsics
      хэрэглэгдэж байгааг харна.
- [ ] **Олон цэгийн scale (UI).** Камерыг rigid бэхэлж, target-ийг 0.5, 1.0,
      1.5, 2.0, 2.5, 3.0 м-д байрлуулж, туузаар хэмжсэн зайг оруулан
      «Одоогийн кадраас дээж нэмэх». 4 дэх зайг `validation` болго.
      «Тохируулах» → validation MAE/RMSE/p95/Emax/coverage харагдаж,
      «Профайл хэрэглэх» идэвхжинэ. Профайлыг хадгалж, аппыг хааж нээхэд
      ижил source/resolution дээр `a`/`b` болон `VALIDATED` төлөв
      сэргэсэн байх ёстой. Нягтрал/эх сурвалж/загвар солиход профайл
      хэрэглэгдэхгүй байхыг шалгана.
- [ ] **CLI scale цуглуулалт.** `scripts/capture_scale_samples.py`-аар
      зай бүрд 30–100 fresh кадр авч `--raw-output` түүхий CSV-д хадгална;
      `scripts/calibrate_scale.py`-аар train/validation салгаж профайл
      гаргана. Validation зай нь train-ийн мужаас гадуур бол
      `extrapolation: true` гэж харагдана.
- [ ] **Бодит reference нарийвчлал (G3–G5).** Калибровкын дараа мэдэгдэж
      буй хэмжээтэй хайрцаг/сав/самбарыг 0.5–3 м-д байрлуулж, туузаар
      хэмжсэн W/H болон A→B зайтай харьцуулна. Объект бүрийн `±`
      uncertainty болон `VALIDATED`/`ESTIMATED`/`STALE` төлөвийг тэмдэглэнэ.
      Хэмжилт бүрийг JSON/CSV-д экспортлож, `status`, `reason`,
      `calibration_id`, `profile_id`, `depth_age_frames`, `model_hashes`
      талбарыг шалгана. Хүчингүй ROI дээр `INVALID` + шалтгаан гарах ёстой.
- [ ] **Frame pairing / stale.** Live камер дээр depth алхам 4 үед HUD-д
      зарим объект `хуучирсан (N кадр)` болж, шинэ depth ирэхэд
      `≈ тооцоолсон`/`✓ баталгаажсан` болж сэргэх ёстой. Объект хөдөлгөхөд
      хуучин хайрцаг/зай шинэ объектод “үсрэхгүй”.
- [ ] **GPU/CPU parity.** `.venv-desktop/bin/python scripts/check_model_parity.py
      --runs 10` ажиллуулж detector CPU/GPU ижил label/box ойролцоо,
      depth CPU/GPU finite, diff бүртгэнэ. Энэ машин дээр 2026-12-17-нд
      detector max conf diff 1.5e-5, depth mean abs diff 2.33 мм (max
      21.8 мм) гарсан; өөр машин/жин дээр дахин хэмжинэ.
- [ ] **DroidCam / iPhone USB.** Одоогийн сүлжээнд `192.168.0.128/24`
      байна; өмнөх `192.168.1.180`, `192.168.0.224:4747` хариу өгсөнгүй,
      USB-д Apple төхөөрөмж алга, `iproxy`/`idevice_id` суугаагүй,
      `usbmuxd` inactive. Утас/кабель холбож, trust хийж, `scripts/iphone_usb.sh`
      ажиллуулаад бодит кадр, дахин холболт, 10 минут тогтвортой байдлыг
      шалгана.
- [ ] **ESP32 ToF.** `/dev/ttyUSB*`/`/dev/ttyACM*` байхгүй тул бодит
      мэдрэгчийн туршилт хийгдээгүй. Firmware-аар 1 бүс/64 бүс, хүчингүй
      бүсийн status, seq rollover, disconnect/reconnect, хуучин коэффициентийн
      `max_age_s` зан төлөвийг бодит мэдрэгч дээр шалгана.
- [ ] **Frozen package.** Энэ машин дээр PyInstaller системийн Python-ийн
      `libpython3.12.so.1.0` олдоогүй тул бүтээсэнгүй. `libpython`-той
      Python 3.12 эсвэл Windows CI дээр `python scripts/build_desktop.py
      --out frozen-dist --self-test` ажиллуулж, гарсан executable дээр
      `--self-test`, `--diagnose` шалгана.

## 13. Real-video TUM RGB-D benchmark ба demo (2026-12-17)

`// UNVERIFIED` — automated/offscreen болон энэ машин дээрх TUM RGB-D
туршилт; доорх физик reference, бодит дэлгэц/камер, 30 минутын run хэрэглэгч
өөрөө батална.

- [ ] **TUM дахин татах ба hash.** `data/benchmark/video_manifest.json`-ийн
      `download_instructions`-ийг ажиллуулж, `sha256sum` нь
      `e983d683…` (desk) ба `a569e4cb…` (desk2)-тэй таарч байгааг шалгана.
      `data/benchmark/raw/` Git-д орохгүй (`.gitignore`).
- [ ] **Protocol хөндөхгүй.** `data/benchmark/protocol.json`-ийг өөрчлөхгүй;
      calibration=desk first 70% (82 frame), validation=desk last 30%
      (36 frame), holdout=desk2 (127 frame). Reference depth-г model-ийн оролт,
      scale lookup, runtime validity болгон ашиглахгүй.
- [ ] **Baseline/final reproduce.** `README-desktop.md` дахь `rgbd_benchmark.py`
      командуудыг дараалан ажиллуулж, `results/benchmark/final_metrics.json`-ийг
      харьцуулна. Хүлээгдэж буй (recorded): holdout 29,184,389 pixel,
      coverage 100%, baseline MAE 560.5 мм → final 207.5 мм; RMSE 619.4 → 305.3 мм.
      GPU/load өөр бол latency өөр байж болно; accuracy нь ижил байх ёстой.
- [ ] **3–5 м extrapolation.** `accuracy_vs_distance.png` болон final per-frame
      bin-д 3–5 м-д final MAE 748.7 мм (baseline 554.7 мм) болж муудсаныг харна.
      Профайлын usable range 0.491–3.884 м; гадуурх хэмжилт UI-д `ESTIMATED
      (extrapolation)` гэж гарах ёстой (`test_measurement_outside_profile_usable_range_is_estimated_extrapolation`).
- [ ] **Demo decode ба харагдац.** `results/demo/ovm3d_reference_demo.mp4`-ийг
      VLC/ffplay-ээр бүрэн тоглуулж, 127 frame, 1920×540, 10 fps, 12.7 s,
      3 panel (RGB+overlay, predicted depth, GT Kinect) зөв харагдаж байгааг
      шалгана. `ffprobe` болон OpenCV decode 127/127 болсон. GIF preview-г
      хэт том эсвэл тасарсан эсэхийг шалгана.
- [ ] **Бодит дэлгэц дээр UI.** Offscreen тест нь physical display биш.
      TUM RGB видео (эсвэл `data/benchmark/video/tum_freiburg1_desk2_rgb_30fps.mp4`)-г
      `ov-m3d-desktop` дээр нээж, Side-by-Side, pause/resume/seek/step,
      snapshot/CSV/JSON, Record товч, HUD display/measurement FPS, `хуучирсан
      (N кадр)` төлөв, object table `±` uncertainty-г нүдээр шалгана.
- [ ] **Бодит reference accuracy.** TUM Kinect нь reference боловч физик
      хэмжилт биш. Туузаар хэмжсэн target/object-той харьцуулж G3–G10-ийн
      MAE/RMSE/p95/Emax/coverage-г тусад нь бүртгэнэ; одоогоор UNVERIFIED.
- [ ] **Challenge видео.** `assets/samples/video/fair_walk.webm` (CC BY 2.0,
      184 frame) бүрэн decode; 19 sampled frame-д `cup/phone/laptop` илрээгүй.
      Гадаа/гэрэлтүүлэг/өөр объектод detector-ийн бодит recall-г annotationгүй
      тул батлахгүй.
- [ ] **Урт хугацаа ба thermal.** 30 минут тасралтгүй, source switch ≥20,
      record/export-той ачаалалд memory growth/thermal/deadlock шалгана.
      Одоогийн хамгийн урт offscreen run: 14.07 s (420 frame, RSS 531.8 MB).
- [ ] **CI.** PR #2 (эсвэл шинэ PR) дээр Ubuntu/Windows/Swift job pass эсэхийг
      шалгана; TUM raw dataset/модель CI-д татахгүй (offline fixtures л).

## 14. Гар утасны RGB-only pipeline, profile ба physical reference (2026-12-17)

> **UNVERIFIED:** энэ орчинд iPhone 15 Pro Max, Apple USB төхөөрөмж, DroidCam
> stream байгаагүй (`lsusb`-д Apple төхөөрөмж алга, `usbmuxd` inactive,
> `iproxy`/`idevice_id` суугаагүй, LAN `192.168.0.129/24` дээр
> `192.168.0.224:4747` хариу өгөөгүй). `/dev/video0` HP webcam-ийн линз
> хаалттай (mean ~1.7) байсан тул объектын туршилтад ашиглаагүй. Доорх
> автомат шалгалт нь TUM RGB replay fixture дээр л хийгдсэн бөгөөд
> **утасны бичлэг ч биш, физик нарийвчлал ч биш**.

- [x] RGB-only static contract: `config/default_config.yaml` нь
      `mode: rgb_only`, `fusion.enabled: false`, `serial.enabled: false`;
      `src/ui`, `src/models`, `src/media`, `src/geometry`, `src/calibration`
      дотор `src.sensor`/`esp32_tof`/`SerialReader`/`ToFFusion`/sceneDepth/
      AVDepthData/LiDAR импорт байхгүй; `src.app` default `run()` ToF/Serial
      ачаалахгүй. `tests/test_phone_rgb_only.py`.
- [x] iOS static contract: `OVM3DApp/Sources` болон `Sources/OVM3DCore`-д
      LiDAR/sceneDepth/smoothedSceneDepth/AVDepthData/AVCaptureDepthDataOutput/
      confidenceMap/LiDARDepthProvider/.lidar тэмдэгт байхгүй;
      `MeasurementPipeline` нь `.monocular` + `CoreMLDepthProvider`;
      `RGBIntrinsicDelivery.swift` нэмэгдсэн (`// VERIFY-ON-MAC`).
- [x] Phone profile binding: `PhoneCameraProfile` нь device_id, lens, zoom,
      resolution, orientation, mirror, transport, intrinsics, calibration_id,
      model hash, usable range-ыг хадгалж, аль нэг нь таарахгүй бол
      `ESTIMATED`/fallback болон шалтгаан өгнө. Atomic save + `.bak`.
      `tests/test_phone_rgb_only.py`.
- [x] Replay pipeline (offline fixture, phone биш):
      `scripts/phone_rgb_pipeline.py` TUM desk2 127 frame replay-д
      profile compatible `true`, 127/0 error, GPU detector p50/p95 77.8/94.6 ms,
      depth 142.0/179.9 ms, E2E 229.0/281.2 ms, 4.01 FPS (host load ~8.0–8.5);
      `status_counts`: 35 `ESTIMATED` (replay profile calibrated биш);
      `reference_depth_used_in_runtime: false`, `external_depth_sensor_used: false`,
      `phone_recorded: false`, `live_phone_verified: false`.
- [x] Demo export: `results/demo/phone_rgb_only_demo.mp4` 127 frame, 1280×536,
      10 fps, 12.7 s; screenshot PNG ба GIF; `ffprobe`/OpenCV decode 127/127.
- [x] Benchmark artifacts: `data/phone_benchmark/{manifest,protocol,profile_schema}.json`,
      `profiles/replay_tum_desk2.yaml`, `video/replay_tum_desk2_127f_10fps.mp4`;
      `results/phone_benchmark/{baseline,final}_metrics.json`, `per_frame.csv`,
      `per_object.csv`, `per_trial.csv` (UNVERIFIED), `environment.json`,
      `pixel_error_stats.json`, 5 plots, `replay/{pipeline_summary.json,per_frame.csv,per_object.csv}`.
- [x] Production uncertainty formula: `sqrt((relative_sigma*z)^2 + validation_rmse^2)`
      (мөн sampling standard error) — TUM replay дээр production ±1σ/±2σ
      coverage 78.8%/94.1% (nominal 68.3%/95.4%).
- [ ] **Бодит iPhone USB/Wi-Fi холболт.** Утсыг Trust хийж
      `scripts/iphone_usb.sh 4747 4747` эсвэл DroidCam LAN stream
      `http://<phone-ip>:4747/video` холбож, `scripts/phone_rgb_pipeline.py`
      ажиллуулна. Frame rate, drop, frame age, reconnect, 10 минут тогтвортой
      байдлыг бодит төхөөрөмж дээр бүртгэнэ.
- [ ] **Camera profile (physical phone).** Нэг линз/zoom/resolution/orientation
      тогтоож, intrinsics-ийг утасны metadata эсвэл calibration wizard-аар
      (15–25 checkerboard frame, blur/clip/duplicate татгалзал, fit+holdout
      RMS, square_mm) авч `PhoneCameraProfile` YAML үүсгэнэ. Schema:
      `data/phone_benchmark/profile_schema.json`; template:
      `config/phone_profile.template.yaml`. Утсаны profile одоогоор байхгүй.
- [ ] **Physical reference trials.** `scripts/phone_reference_capture.py`-аар
      0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0 м (боломжтой бол 5 м хүртэл)
      зай бүрд 30–100 fresh frame авч, calibration/validation/holdout-ыг
      тусдаа session болгон хуваана. Туузаар хэмжсэн axial Z, reference
      instrument/resolution/uncertainty-г `trials.json`/CSV-д бичнэ;
      `scale_observations.csv`-оос `scripts/calibrate_scale.py`-аар профайл
      фит хийнэ. Holdout-ыг fit/parameter сонголтод хэзээ ч ашиглахгүй.
- [ ] **Physical phone accuracy.** Дээрх бодит туршилтгүйгээр phone
      physical accuracy = **UNVERIFIED**; ямар ч тоо нь TUM replay fixture-ийн
      offline үр дүн бөгөөд зөвхөн pipeline/profile/export-ийг батална.
- [ ] **Physical phone holdout update.** Бодит утасны бичлэгээр
      `results/phone_benchmark/` болон `results/demo/phone_rgb_only_*`-г
      дахин үүсгэж, `per_trial.csv` дахь UNVERIFIED мөрийг бодит trial-аар
      солино; `phone_recorded: true` болсны дараа л phone accuracy зарлана.
- [ ] **iOS native build/device test.** Mac дээр `xcodegen generate` +
      `xcodebuild` (simulator/device) хийж, `RGBIntrinsicDelivery` helper,
      monocular CoreML path, calibration/UI-г физик төхөөрөмж дээр шалгана.
      Linux дээр Swift `OVM3DCore` 94 тест pass; iOS app compile **UNVERIFIED**.

### Phone benchmark шалгах командууд

```bash
# Unit/static/artifact тестүүд
QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q \
  tests/test_phone_rgb_only.py tests/test_phone_benchmark_artifacts.py

# Replay pipeline (TUM RGB fixture; phone биш)
.venv-desktop/bin/python scripts/phone_rgb_pipeline.py \
  --source data/phone_benchmark/video/replay_tum_desk2_127f_10fps.mp4 \
  --profile data/phone_benchmark/profiles/replay_tum_desk2.yaml \
  --scale-profile results/benchmark/final_profile.yaml \
  --device GPU --detector-device GPU --transport replay \
  --device-id replay-fixture --lens tum-freiburg1-640x480 --max-frames 127 \
  --out-dir results/phone_benchmark/replay \
  --demo-dir results/demo --demo-fps 10 --no-smoothing

# Benchmark metrics/plots (TUM holdout replay + honest UNVERIFIED trial row)
.venv-desktop/bin/python scripts/phone_benchmark.py

# Бодит утас холбогдсоны дараа (одоогоор UNVERIFIED)
.venv-desktop/bin/python scripts/phone_rgb_pipeline.py \
  --source http://<phone-ip>:4747/video \
  --profile data/phone_benchmark/profiles/<iphone_profile>.yaml \
  --transport wifi_mjpeg --device-id iphone15pro-user --lens <lens> \
  --out-dir results/phone_benchmark/live_wifi
```
