# OV-M3D iPhone — гар шалгалтын жагсаалт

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
