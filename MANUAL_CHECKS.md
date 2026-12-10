# OV-M3D гар шалгалтын нэгдсэн жагсаалт

> **UNVERIFIED:** iPhone 15 Pro Max, USB-C кабель, DroidCam, Ubuntu-ийн
> physical camera, iGPU зэргийг энэ ажлын орчинд шалгах боломжгүй байсан.
> Доорх 1–7-г зөвхөн хэрэглэгч Mac/Ubuntu физик орчинд гүйцэтгэнэ. Linux дээр
> зөвхөн unit/UI test, syntax, багцын нэр, fake source-ууд шалгагдсан.

## Desktop: iPhone USB-C ба гүйцэтгэлийн шалгалт

### 0. Linux дээр аль хэдийн шалгагдсан

- [x] `QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q` —
      126 passed (USB/UI/timing fake source-ууд орно).
- [x] `.venv-desktop/bin/python -m ruff check src tests scripts/bench_pipeline.py`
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
.venv-desktop/bin/python scripts/bench_pipeline.py   --image assets/docs/indoor_cup_desk.png --depth-device CPU --frames 30
.venv-desktop/bin/python scripts/bench_pipeline.py   --image assets/docs/indoor_cup_desk.png --depth-device GPU --frames 30
```

Хүлээгдэх: detector нь CPU (OpenVINO) дээр, depth нь CPU/GPU дээр ажиллаж,
mean/p95/FPS болон actual device/fallback reason хэвлэгдэнэ. Загвар байхгүй
бол `python -m src.models.export_openvino` гэсэн export команд хэвлэгдээд
exit 1 болно. Загварууд байгаа үед л бодит тоо гарна; энэ орчинд загварууд
байгаа ч **physical GPU байхгүй** тул зөвхөн CPU/fallback кодын замыг тестээр
шалгасан.

Тохируулга:

- depth CPU бол **Гүн алхам**-ыг 4–6 болгоно;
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

- [x] `swift test` — 90 тест, 0 failure (Apple framework-гүй `OVM3DCore`).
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

## 3. LiDAR зам (iPhone/iPad Pro)

- [ ] HUD дээр "LiDAR" гэж харагдана; "Калибровкгүй" гэсэн анхааруулга
      **гарахгүй** (LiDAR-д масштаб шаардлагагүй).
- [ ] `ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)` үнэн.
      `// VERIFY-ON-MAC` — ARDepthData-ийн depthMap нь Float32 метр,
      confidenceMap нь 0/1/2 гэдгийг Xcode debugger/PixelFormat-оор шалгана.
- [ ] `ARSCNView`-ийн камер ба overlay нь aspect-fill crop-той яг таарна.
      `// VERIFY-ON-MAC` — `AspectFillMapper` ба ARSCNView дэлгэцийн
      coordinate space.
- [ ] 0.5, 1.0, 2.0, 3.0 м зайд хавтгай объект тавьж, объектын зайг туузаар
      харьцуулна. Зорилт: **±3%** дотор. Хүснэгтэнд бичнэ.
- [ ] Ruler A→B-г 0.5, 1.0, 2.0, 3.0 м дээр шалгана; ΔXYZ тэмдэг зөв.
- [ ] 0.30 м-ээс ойрхон хоёр объект улаан шугам/анхааруулгатай; 0.31 м дээр
      анхааруулгагүй.
- [ ] Гэрэлтүүлэг муу, хар гадаргуу, тунгалаг шилэн дээр LiDAR-ийн алдаа
      өсөхийг тэмдэглэнэ.
- [ ] LiDAR "Зай" → нэг цэгийн шалгалт: таамагласан ба туузаар хэмжсэн зай,
      алдаа ±3% дотор.

## 4. Монокуляр зам (LiDARгүй iPhone)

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

- [ ] 10 минут тасралтгүй LiDAR хэмжилт; HUD-ийн thermal state "Хэвийн" →
      "Бага зэрэг дулаан" руу шилжиж болно, crash/black preview гарахгүй.
- [ ] 10 минут монокуляр (inference + depth) ажиллуулж, HUD latency/FPS
      уналтыг тэмдэглэнэ.
- [ ] serious/critical үед processing interval буурч, апп хариу үйлдэлтэй
      хэвээр; ямар ч тохиолдолд main thread дээр inference хийхгүй.
- [ ] Thermal state буцаж nominal болоход хурд сэргэнэ (эсвэл дахин
      эхлүүлэх шаардлагатайг тэмдэглэнэ).

## 9. Бүх `VERIFY-ON-MAC` зүйлсийн нэгдсэн жагсаалт

- [ ] ARSCNView camera preview болон `AspectFillMapper`-ийн aspect-fill
      нийцэл (portrait + landscape).
- [ ] `ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)`,
      `.sceneDepth` frameSemantics, `ARDepthData` Float32/confidence 0/1/2.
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

## 10. Алдаа бүртгэх

| Огноо | Төхөөрөмж / iOS | Загвар | Зай (м) | Гүн | Хэмжсэн (м) | Алдаа % | Тэмдэглэл |
|---|---|---|---:|---|---:|---:|---|
| | | LiDAR / mono | 0.5 | | | | |
| | | LiDAR / mono | 1.0 | | | | |
| | | LiDAR / mono | 2.0 | | | | |
| | | LiDAR / mono | 3.0 | | | | |
