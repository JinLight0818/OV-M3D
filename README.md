# OV-M3D iPhone

**Камер ба гүнээс объектын орон зайн хэмжилт хийдэг, бүрэн offline iPhone апп.**

Энэ хавтас нь OV-M3D төслийн iPhone хувилбар юм. Камер → объект таних →
метрийн гүн → объектын XYZ, зай, харагдах өргөн/өндөр, хоёр объектын хоорондын
3D зай, мөн чөлөөт A→B шугаман хэмжилт хийнэ. Бүх боловсруулалт төхөөрөмж дээр
явагдана. Сүлжээ, аккаунт, телеметр, аналитик ашиглахгүй.

> Python desktop хувилбарын хуучин тайлбарыг [README-desktop.md](README-desktop.md)-ээс,
> desktop-ийн гар шалгалтыг [MANUAL_CHECKS-desktop.md](MANUAL_CHECKS-desktop.md)-ээс үзнэ үү.
> Энэ ажлын явцад Python эх код өөрчлөгдөөгүй.

## Хурдан эхлэл (Mac дээр)

1. **Шаардлагатай зүйлсийг суулгана.**

   ```bash
   xcode-select --install
   brew install xcodegen
   python3.12 --version
   ```

   Xcode 15.4 буюу түүнээс шинэ, macOS 14+ шаардлагатай. Камер, ARKit, Core ML
   ажиллуулахын тулд физик iPhone хэрэгтэй; iOS Simulator дээр зөвхөн compile
   шалгана.

2. **Загваруудыг бэлтгэнэ.**

   ```bash
   scripts/fetch_models.sh --install
   ```

   Энэ нь тусдаа `.venv-ios` Python орчин үүсгэж, YOLO-World v2-S танигчийг
   `cup, phone, laptop` гэсэн тогтмол толь бичигтэйгээр, метрийн Depth Anything
   V2 Indoor Small гүний загварыг Core ML болгон экспортлоод
   `.mlmodelc` болгон compile хийнэ. Дараа нь:

   ```bash
   xcodegen generate
   ```

   Загвар байхгүй бол апп эвдрэхгүй: монгол хэлээр "Танигчгүй" / "Гүний
   загваргүй" гэсэн тодорхой мессеж харуулна. Загварууд 50 MB-аас том тул git-д
   орохгүй.

3. **Xcode дээр нээж, гарын үсэг зурна.**

   ```bash
   open OVM3D.xcodeproj
   ```

   `OVM3D` target → Signing & Capabilities → Team-д өөрийн Apple ID-г сонгоно.
   Үнэгүй Apple ID ашиглаж болно. Үнэгүй provisioning 7 хоногийн дараа дуусдаг
   тул дахин build хийнэ. Эхний удаа iPhone дээр Settings → General → VPN & Device
   Management → Developer App → Trust хийнэ. Bundle ID нь `mn.ovm3d.app`
   (placeholder); өөр хүнтэй мөргөлдвөл өөрчилнө.

## Загварын дэлгэрэнгүй

### Танигч

`scripts/export_coreml.py` нь YOLO-World v2-S загварыг
`set_classes(["cup", "phone", "laptop"])`-оор экспортлоод Core ML болгоно.
Ангиллын жагсаалт экспортын үед тогтдог; апп дотор зөвхөн экспортлосон
ангиллуудаас сонгоно. Шинэ ангилал нэмэх бол `--classes`-оор дахин экспортлох
шаардлагатай.

`OVM3DDetector.labels.json` нь ангиллын нэрсийн эх сурвалж. Загварын гаралт нь
Ultralytics хувилбараас хамаарч:

- нэг raw tensor `[1, 4+C, N]` эсвэл `[1, N, 4+C]`, эсвэл
- `confidence` ба `coordinates` гэсэн хоёр массив

байж болно. `OVM3DCore` дэх `YOLODecoder` хоёуланг дэмжинэ; NMS нь
class-aware. Гаралтын layout-ыг Mac дээр `MANUAL_CHECKS.md`-ийн дагуу шалгана.

### Гүн

- **LiDAR зам (үндсэн):** `ARWorldTrackingConfiguration` дээр `.sceneDepth`.
  `ARFrame.sceneDepth.depthMap` нь метрээр Float32; `confidenceMap`-ийн medium-ээс
  доогуур пикселийг хаяна. AI гүн, масштабын калибровк шаардлагагүй.
  `supportsFrameSemantics(.sceneDepth)`-ээр runtime-д шалгана.
- **Монокуляр зам:** `Depth-Anything-V2-Metric-Indoor-Small-hf`-ийг Core ML болгож
  ашиглана. Гаралт нь метр; гэхдээ байгалийн гүн загварын масштаб найдваргүй
  тул апп "Масштаб тохируулаагүй" гэж анхааруулж, туузаар хэмжсэн зайгаар
  per-device коэффициент тохируулна. Калибровкгүй үед хэмжилтийн тоог
  бодит гэж үзэхгүй.

Apple-ийн нийтэлсэн `DepthAnythingV2SmallF16` нь **харьцангуй** гүн гаргадаг
тул метрийн XYZ-д шууд ашиглахгүй. Тиймээс метрийн indoor Small хувилбарыг
экспортлоно. Upstream-ийн мэдээлснээр Small нь Apache-2.0, base/large нь
CC-BY-NC-4.0. Гэхдээ HF дээрх metric small картад license талбар давтагдаагүй
тул түгээхийн өмнө THIRD_PARTY_NOTICES.md-ийн дагуу баталгаажуулна.

## Хэрэглээ

- **Объект:** илрүүлсэн объект бүрт track ID, зай, харагдах өргөн × өндөр,
  объектуудын хоорондын 3D зайг зурна. 0.30 м-ээс ойрхон хосыг улаанаар
  анхааруулна.
- **Шугаман:** дэлгэц дээр A цэг, дараа нь B цэг дарна. Зай метр ба см-ээр,
  ΔX/ΔY/ΔZ-ийн хамт гарна. "Буцаах", "Арилгах" ажиллана.
- **Хоёулаа:** объект ба шугаманыг зэрэг үзүүлнэ.
- **Гүн:** гүний colormap overlay-г асаах/унтраана.
- **Зай:** калибровк эсвэл LiDAR-ийн нэг цэгийн шалгалт.
- **Ангилал:** зөвхөн экспортлосон ангиллуудаас сонгоно.
- **Агшин:** PNG + JSON + CSV-г Documents/OVM3D дотор хадгалаад share sheet
  нээлттэй болгоно.
- **Сессиа:** хадгалсан агшнуудыг нэг session JSON болгож экспортлоно.

### Калибровк (монокуляр)

1. "Зай" товч дарж, хэмжих цэг дээр дарна.
2. Туузаар хэмжсэн бодит зайг метрээр оруулна.
3. "Хэмжилт нэмэх" дарна. 2–3 цэгээр давтаж, медиан коэффициентийг авна.
4. "Дараагийн цэг" → дахин цэг сонгоно; "Дуусгах" → хадгална.

Коэффициент нь төхөөрөмжийн model identifier болон камерын native нягтралаар
`UserDefaults`-д хадгалагдана. LiDAR дээр зөвхөн шалгалт хийнэ; коэффициент
хадгалахгүй.

## Файлын бүтэц

```text
Package.swift                     OVM3DCore (Linux дээр тестлэгдэнэ)
Sources/OVM3DCore/                Цэвэр Swift: геометр, sampling, tracker, export
Tests/OVM3DCoreTests/             90 XCTest
OVM3DApp/Sources/                 ARKit, Vision, Core ML, SwiftUI (Mac-only)
OVM3DApp/Resources/Models/        git-д орохгүй .mlmodelc загварууд
project.yml                       XcodeGen-ээр .xcodeproj үүсгэнэ
scripts/export_coreml.py          YOLO-World + метрийн гүн export
scripts/fetch_models.sh           Mac дээр загвар бэлтгэх, compile хийх
MANUAL_CHECKS.md                  Mac/device шалгалтын жагсаалт
THIRD_PARTY_NOTICES.md            Загвар/фреймворкийн лицензийн тэмдэглэл
.agent/PLANS.md                   ExecPlan
.agent/REPORT.md                  Эцсийн тайлан
```

## Тест

Linux дээр Apple framework-гүй цөмийг шалгана:

```bash
swift test
```

Одоогийн байдал: **90 тест, 0 failure**. Тестүүд нь back-projection, intrinsics
масштаб, patch percentile, valid ratio, object W×H, pair distance, EMA,
ByteTrack-style tracker, YOLO decode/NMS (raw, split, padded layout), aspect-fill
transform, snapshot/CSV/session, calibration, mailbox зэргийг хамарна.

Mac дээр:

```bash
xcodegen generate
xcodebuild -project OVM3D.xcodeproj -scheme OVM3D \
  -sdk iphonesimulator -destination 'generic/platform=iOS Simulator' build
```

## Хэмжилтийн зарчим

- Pinhole: `X=(u-cx)·Z/fx`, `Y=(v-cy)·Z/fy`, `Z=depth`.
- Зай: `sqrt(X²+Y²+Z²)` (radial, шулуун шугам).
- Intrinsics: ARKit-ийн full-resolution `camera.intrinsics`-ийг гүний зурагны
  нягтралд `fx,cx` ба `fy,cy`-г тэнхлэг тус бүрээр нь масштаблана; нэг тэнхлэгийг
  л сунгахгүй.
- Объектын гүн: bbox-ийн төвийн 38% талбай, хүчинтэй (finite, >0,
  0.05…20 м) утгуудын 30-р percentile. Хүчинтэй харьцаа <0.5 бол хаяна.
- Харагдах өргөн/өндөр: bbox-ийн ирмэгүүдийг объектын гүнд back-project хийж
  тооцно. Энэ нь **харагдах** хэмжээ; биетийн бүтэн хэмжээ биш.
- Ruler: `(2r+1)²` цонх, `r=3`, медиан, хүчинтэй харьцаа ≥0.5; A→B Евклид зай,
  ΔXYZ.
- Бүх track-д EMA (alpha 0.35), том үсрэлт/эх сурвалж/ориентац солигдоход
  түүхээс татгалзаж шинэ төлөвөөс эхэлнэ.
- Tracker: IoU дээр суурилсан ByteTrack-style хоёр шатлалт association
  (high→low confidence), 30 frame хүртэл lost track хадгална.
- Snapshot JSON нь Python snapshot-той ижил түлхүүрүүдтэй:
  `schema_version, timestamp_utc, source, mode, frame_index, objects, pairs,
  ruler_measurements, calibrated, intrinsics, image_size, prompts,
  depth_device, detector_device` болон Python-ийн нэмэлт талбарууд.
  CSV нь UTF-8 BOM-той, Python-ийн баганы дарааллаар бичигдэнэ.

## Мэдэгдэж буй хязгаарлалт

- Хэмжилт нь камер руу харсан **харагдах** гадаргуу дээр суурилна. Битүү,
  халхлагдсан, маш налуу, тунгалаг, толигор биет дээр алдаа ихэснэ.
- LiDAR нь 0.05–20 м мужид; нарны гэрэл, хар гадаргуу, нимгэн биетэд
  найдваргүй.
- Монокуляр гүн нь өрөөний метрийн indoor model; гадаа, маш ойр, маш хол,
  бага гэрэлд алдаатай. Калибровк нь зөвхөн нэг скаляр коэффициент; камерын
  фокус/zoom өөрчлөгдвөл дахин хийнэ.
- Нэг кадрт хоёр объектын хоорондын зай нь тэдгээрийн төвийн 3D цэгээр
  тооцогдоно. Object center нь bbox төвийн цацраг дээр.
- Snapshot PNG нь камерын дүрс дээрх overlay-г render хийнэ; Metal/ARKit
  snapshot-ийн яг coordinate space-ийг physical device дээр шалгана.
- Үнэгүй Apple ID-ийн provisioning 7 хоног; App Store release, cloud,
  accounts, Android, SLAM, model training энэ ажлын хүрээнээс гадуур.
- Моделийн лиценз: YOLO-World/Ultralytics AGPL-3.0; Depth Anything V2 Small
  Apache-2.0 (upstream); exact checkpoint-ийн license-ийг түгээхийн өмнө
  баталгаажуулна. Төслийн Python хэсэг нь AGPL-3.0.
- Linux дээр Apple framework-уудыг compile хийх боломжгүй. Тиймээс
  `OVM3DApp/` нь зөвхөн Mac дээр compile/ажиллана; эргэлзээтэй API бүрийг
  `// VERIFY-ON-MAC` гэж тэмдэглэж, MANUAL_CHECKS.md-д оруулсан.

## Алдаа засах

- **"Танигчгүй" / "Гүний загваргүй"** — `scripts/fetch_models.sh --install`
  дахин ажиллуулж, `xcodegen generate` хийнэ. `Bundle` дотор
  `OVM3DDetector.mlmodelc`, `OVM3DDetector.labels.json`,
  `DepthAnythingV2MetricIndoorSmall.mlmodelc` байх ёстой.
- **Камерын зөвшөөрөл** — Settings → OV-M3D → Camera.
- **Overlay байрлал зөрөх** — `MANUAL_CHECKS.md`-ийн orientation/letterbox
  шалгалтыг хийнэ; Core ML output layout-ыг өөрчилсөн бол дахин экспортлоно.
- **LiDAR ажиллахгүй** — зөвхөн LiDAR бүхий iPhone/iPad Pro дэмжинэ; бусад
  төхөөрөмж автоматикаар монокуляр зам руу шилжинэ.
- **Free account expired** — Xcode-оор дахин build хийж, provisioning-ыг
  шинэчилнэ.

## Лиценз ба эх сурвалж

- Python OV-M3D: https://github.com/JinLight0818/OV-M3D (AGPL-3.0)
- YOLO-World / Ultralytics: AGPL-3.0
- Depth Anything V2: upstream Small нь Apache-2.0; exact metric checkpoint-ийн
  license-ийг түгээхийн өмнө баталгаажуулна. Apple-ийн Core ML build нь
  харьцангуй гүн тул ашиглагдаагүй.
- `OVM3DCore` нь Foundation-оос өөр Apple framework импортлохгүй.
