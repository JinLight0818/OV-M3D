# OV-M3D iPhone — эцсийн тайлан

## Товч дүгнэлт

OV-M3D-ийн iPhone хувилбарын бүх эх код, Linux дээр тестлэгдэх цөм, XcodeGen
төсөл, Core ML экспортын скрипт, монгол хэлний заавар болон гар шалгалтын
жагсаалтыг бичсэн. Linux дээр `swift test` **90 тест, 0 failure** өгсөн.
Apple framework ашигладаг апп хэсгийг энд compile/ажиллуулах боломжгүй тул
Mac дээрх эхний алхмууд болон бүх эргэлзээтэй API-г MANUAL_CHECKS.md-д нарийвчлан
оруулсан.

## Юу батлагдсан (Linux)

- `swift test` — 90 meaningful XCTest:
  - back-projection, radial distance, intrinsics scaling, rotation;
  - depth valid range, confidence, 38% patch, 30th percentile, valid ratio;
  - object XYZ, visible W×H, border/tiny box, pairwise distance, 0.30 m threshold;
  - ruler median patch, valid ratio, border clipping, ΔXYZ;
  - EMA alpha, dimensions, source reset, jump rejection;
  - IoU tracker: two-stage high/low association, IDs, loss/recovery, expiry;
  - YOLO raw/split/padded output decode, letterbox, normalized coordinates,
    class-aware NMS, class filtering;
  - snapshot keys/round-trip, atomic JSON/CSV, UTF-8 BOM, CSV escaping, session;
  - per-device calibration median/apply/key, aspect-fill view transform;
  - frame analyzer, calibration scale, depth-source reset, capacity-1 mailbox.
- `swift build` debug ба release: success.
- `swiftc -frontend -parse` бүх app Swift файл дээр: syntax success.
- XcodeGen 2.x-ийг Linux дээр build хийж, `xcodegen generate`-ээр
  `OVM3D.xcodeproj` үүсгэсэн; Swift package, app target, model copy script
  phase зөв холбогдсоныг pbxproj-оос шалгасан.
- `python3 -m py_compile scripts/export_coreml.py`, `bash -n
  scripts/fetch_models.sh`: success.
- `project.yml` YAML болон `Info.plist` plist parse: success; bundle id
  `mn.ovm3d.app`, камерын монгол тайлбар, portrait/landscape ориентац байна.

Linux дээр Swift 6.1.2-ыг `~/.local/swift`-д гараар суулгасан (sudo боломжгүй
байсан). Ubuntu 26.04-ийн libxml2/ICU-тэй нийцүүлэх хувилбарын сан болон
`swift` wrapper ашигласан. Ердийн Mac/Linux дээр стандарт `swift test`
хангалттай.

## Юу compile/ажиллаагүй (Mac-only)

- `xcodebuild`, iOS Simulator/device launch.
- ARKit: ARSCNView camera preview, `.sceneDepth`, ARDepthData Float32/confidence.
- Core ML: YOLO detector output layout, Vision `.scaleFit`, metric depth model
  input/output, `.mlmodelc` bundle loading.
- SwiftUI overlay orientation/hit testing, color map, HUD.
- `ImageRenderer` + `ARSCNView.snapshot` PNG composite.
- Free Apple ID 7-day provisioning, Trust developer profile.
- Physical tape-measure accuracy:
  - LiDAR target ±3% at 0.5, 1, 2, 3 m;
  - calibrated monocular target ±10%.
- 10-minute thermal, permission-denied, interruption and share-sheet flows.

Эдгээрийн бүрэн жагсаалт, ялангуяа бүх `// VERIFY-ON-MAC` зүйл:
`MANUAL_CHECKS.md` §9.

## Гол шийдвэрүүд

1. **Python desktop-ыг хөндөөгүй.** Хуучин Python source, config, test хэвээр.
   Хуучин root README/AGENTS/PLANS/MANUAL_CHECKS-ийг backup болгож хадгалсан:
   `README-desktop.md`, `MANUAL_CHECKS-desktop.md`,
   `.agent/AGENTS-desktop.md`, `.agent/PLANS-desktop.md`.
2. **Цөм нь root Swift package.** `Sources/OVM3DCore`-д Apple framework байхгүй;
   `swift test` Linux дээр ажиллана. App код `OVM3DApp/`-д тусдаа.
3. **Метрийн depth.** Apple-ийн `DepthAnythingV2SmallF16` нь relative depth тул
   метрийн XYZ-д тохиромжгүй. Small metric indoor checkpoint-ыг
   `scripts/export_coreml.py`-оор Core ML болгоно. Small checkpoint
   upstream-ийн мэдээлснээр Apache-2.0; HF metric card-д license талбар
   давтагдаагүй тул түгээхийн өмнө баталгаажуулна. Base/large CC-BY-NC-4.0.
4. **Загварууд git-д орохгүй.** `.mlpackage` экспортлоод `coremlcompiler`-оор
   `.mlmodelc` болгож, XcodeGen post-build script-ээр багцална. Загваргүй
   төслийг ч generate/build хийж болно; апп crash биш, монгол мессеж харуулна.
5. **Detection output-ыг хоёр хэлбэрээр дэмжсэн.** Ultralytics хувилбараас
   хамаарч нэг raw tensor эсвэл `confidence`+`coordinates`; NMS, letterbox,
   normalized/pixel coordinate-ыг `OVM3DCore` дээр тестэлсэн.
6. **Калибровк.** Монокуляр замд per-device model identifier + native sensor
   resolution key-тэй UserDefaults профайл; медиан scale; LiDAR-д зөвхөн
   шалгалт, коэффициент хэрэглэхгүй.
7. **Хэмжилтийн дүрэм.** Python `spatial_3d.py`-ийн геометр, 38%/30th
   percentile, EMA, snapshot schema-г баримталсан. Python object sampler-т
   байхгүй 0.05…20 m/valid-ratio 0.5 хаалтыг iPhone spec-ийн дагуу нэмсэн.

## Mac дээрх эхний 3 алхам

1. **Загвар ба Xcode төсөл бэлтгэх.**

   ```bash
   brew install xcodegen
   scripts/fetch_models.sh --install
   xcodegen generate
   ```

   Эхний команд нь Core ML загваруудыг экспортлож, `.mlmodelc` болгоно.
   `--install` нь тусдаа `.venv-ios` Python орчин үүсгэнэ; интернэт зөвхөн энэ
   бэлтгэлийн үед хэрэгтэй, апп runtime-д хэрэггүй.

2. **Xcode дээр нээж, signing тохируулах.**

   ```bash
   open OVM3D.xcodeproj
   ```

   `OVM3D` target → Signing & Capabilities → Team-д Apple ID сонгоно. Үнэгүй
   account бол provisioning 7 хоног; iPhone дээр Settings → General → VPN &
   Device Management → Developer App → Trust хийнэ.

3. **Физик iPhone дээр ажиллуулж, шалгалтын дарааллыг эхлүүлэх.**
   Эхлээд `MANUAL_CHECKS.md` §1–§2 (build, камер, зөвшөөрөл), дараа нь
   LiDAR эсвэл монокуляр замаар §3/§4-ийн 0.5, 1, 2, 3 м-ийн туузан
   хэмжилтийг хийнэ. Монокуляр бол эхлээд "Зай" → 2–3 цэгийн калибровк.

## Файлын хяналтын жагсаалт

- `Package.swift`, `Sources/OVM3DCore/`, `Tests/OVM3DCoreTests/`
- `OVM3DApp/Sources/`, `OVM3DApp/Info.plist`, `OVM3DApp/Resources/Models/`
- `project.yml`
- `scripts/export_coreml.py`, `scripts/fetch_models.sh`
- `README.md`, `MANUAL_CHECKS.md`, `.agent/PLANS.md`
- Desktop backup docs (дээр дурдсан)

## Хязгаарлалт ба эрсдэл

- Хамгийн том эрсдэл: Mac дээр анхны compile. Зарим SwiftUI/ARKit/Core ML
  API-г зөвхөн документ, туршлагад тулгуурлан бичсэн; `// VERIFY-ON-MAC`-аар
  тэмдэглэсэн.
- ARSCNView-ийн камерын preview ба SwiftUI overlay-ийн aspect-fill/orientation
  нийцлийг физик төхөөрөмж дээр заавал шалгана.
- YOLO Core ML гаралтын layout нь Ultralytics хувилбар бүрт өөр байж болно;
  апп хоёр мэдэгдэж буй layout-ыг дэмждэг ч, шинэ хувилбар гарвал
  `export_coreml.py` болон decoder-ыг шинэчилнэ.
- Apple-ийн relative depth загварыг ашиглахыг хүсвэл affine/scale тааруулалт
  нэмэх шаардлагатай; одоогийн апп метрийн загвар шаардана.
- Free Apple ID-ийн 7 хоногийн хязгаар, App Store/Android/cloud/training
  хүрээнээс гадуур.
- Python desktop-ийн өмнөх uncommitted өөрчлөлтүүдийг commit хийгээгүй;
  зөвхөн iPhone ажил, түүний backup docs-ыг commit хийнэ.
