# OV-M3D iPhone

**Нэг RGB камер ба monocular гүнээс объектын орон зайн хэмжилт хийдэг, бүрэн offline iPhone апп.**

> **Production RGB-only:** inference нь зөвхөн RGB камер болон түүний intrinsic
> metadata-г ашиглана. ARKit-ийг RGB `capturedImage` + `camera.intrinsics`-д л
> ашиглаж, ARKit `sceneDepth`, `smoothedSceneDepth`, `AVDepthData`, LiDAR,
> `confidenceMap`, ToF/ESP32/Kinect зэрэг гүний мэдрэгчийг production
> pipeline-д огт ашиглахгүй. Бодит физик утас/зайны reference туршилт болон
> iOS native device тест нь **UNVERIFIED**; desktop телефон RGB-only
> pipeline/benchmark-ийн дэлгэрэнгүйг
> [README-desktop.md-ийн утасны RGB-only хэсэг](README-desktop.md#утасны-rgb-only-pipeline-ба-benchmark-2026-12-17)-ээс үзнэ үү.

Энэ хавтас нь OV-M3D төслийн iPhone хувилбар юм. RGB камер → объект таних →
метрийн monocular гүн → объектын XYZ, зай, харагдах өргөн/өндөр, хоёр
объектын хоорондын 3D зай, мөн чөлөөт A→B шугаман хэмжилт хийнэ. Бүх
боловсруулалт төхөөрөмж дээр явагдана. Сүлжээ, аккаунт, телеметр, аналитик
ашиглахгүй.

> Python desktop хувилбарын тайлбар, калибровкын wizard, олон цэгийн scale
> профайл, хэмжилтийн чанар/uncertainty болон 2026-12-17-ны бодит тест/хурдны
> үр дүнг [README-desktop.md](README-desktop.md)-ээс, гар шалгалтыг
> [MANUAL_CHECKS.md](MANUAL_CHECKS.md)-ээс үзнэ үү.
> iPhone USB-C кабель, source preset, timing HUD ба benchmark-ийг доорх
> **OV-M3D Desktop: iPhone USB-C кабелиар** хэсгээс үзнэ үү.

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

### Гүн (RGB-only monocular)

- **Production зам:** зөвхөн `Depth-Anything-V2-Metric-Indoor-Small-hf`-ийг
  Core ML болгон ашиглана. `MeasurementPipeline` нь ARKit-ийг RGB
  `capturedImage` болон `camera.intrinsics`-д л ашиглаж, гүнийг
  `CoreMLDepthProvider`-оос л авна (`depthSource = .monocular`). LiDAR,
  `.sceneDepth`, `smoothedSceneDepth`, `AVDepthData`, `confidenceMap`,
  `LiDARDepthProvider` production кодоос хасагдсан.
- Гаралт нь метр; гэхдээ нэг RGB камераас абсолют масштабыг геометрийн хувьд
  нэг утгатай тогтоох боломжгүй тул апп "Масштаб тохируулаагүй" гэж
  анхааруулж, туузаар хэмжсэн зайгаар per-device коэффициент тохируулна.
  Калибровкгүй үед хэмжилтийн тоог бодит гэж үзэхгүй.
- Desktop дээр нэмэлтээр `PhoneCameraProfile` (device_id, lens, zoom,
  resolution, orientation, mirror, transport, intrinsics, calibration_id,
  model hash, usable range) болон олон цэгийн scale профайл (affine) +
  validation + uncertainty ашиглана; аль нэг metadata таарахгүй бол
  `ESTIMATED` + шалтгаан гарна.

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
- **Зай:** калибровк/профайл эсвэл туузаар хэмжсэн reference цэг.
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
`UserDefaults`-д хадгалагдана. Desktop дээр олон зайн affine scale profile,
тусдаа validation/holdout болон phone/scale profile-ийн binding-ийг
`README-desktop.md`-ийн дагуу удирдана.

## Файлын бүтэц

```text
Package.swift                     OVM3DCore (Linux дээр тестлэгдэнэ)
Sources/OVM3DCore/                Цэвэр Swift: геометр, sampling, tracker, export
Tests/OVM3DCoreTests/             94 XCTest
OVM3DApp/Sources/                 ARKit, Vision, Core ML, SwiftUI (Mac-only)
OVM3DApp/Resources/Models/        git-д орохгүй .mlmodelc загварууд
project.yml                       XcodeGen-ээр .xcodeproj үүсгэнэ
scripts/export_coreml.py          YOLO-World + метрийн гүн export
scripts/fetch_models.sh           Mac дээр загвар бэлтгэх, compile хийх
scripts/phone_rgb_pipeline.py     Утасны RGB-only live/replay pipeline (desktop)
scripts/phone_reference_capture.py Физик reference trial цуглуулга (30–100 frame)
data/phone_benchmark/             Phone manifest/protocol/profile schema/replay fixture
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

Одоогийн байдал: **94 тест, 0 failure** (Linux Swift 6.1.2, 2026-12-17).
Тестүүд нь back-projection, intrinsics масштаб, patch percentile, valid ratio,
object W×H, pair distance, EMA, ByteTrack-style tracker, YOLO decode/NMS (raw,
split, padded layout), aspect-fill transform, snapshot/CSV/session, calibration,
mailbox, мөн desktop-тэй хуваалцсан `tests/fixtures/metric_fixtures.json`
exact projection/planar/pair/ruler fixture болон олон цэгийн scale/affine
holdout сонголтыг хамарна.

Mac дээр:

```bash
xcodegen generate
xcodebuild -project OVM3D.xcodeproj -scheme OVM3D \
  -sdk iphonesimulator -destination 'generic/platform=iOS Simulator' build
```

## Хэмжилтийн зарчим

- Pinhole: `X=(u-cx)·Z/fx`, `Y=(v-cy)·Z/fy`, `Z=depth`.
- Зай: `sqrt(X²+Y²+Z²)` (radial, шулуун шугам).
- Intrinsics: ARKit-ийн RGB `camera.intrinsics` (болон AVFoundation intrinsic
  delivery helper)-ийг RGB кадрын/гүний зурагны нягтралд `fx,cx` ба `fy,cy`-г
  тэнхлэг тус бүрээр нь масштаблана; нэг тэнхлэгийг л сунгахгүй.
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
- Production нь RGB-only тул гүний мэдрэгчийн (LiDAR/sceneDepth/AVDepthData/
  ToF) хэмжилтийг ашиглахгүй. Monocular гүн нь тунгалаг/толигор, маш налуу,
  бага гэрэлтэй, давтагдах хэв маягтай гадаргуу дээр алдаатай; физик
  reference-ээр баталгаажуулах хүртэл нарийвчлал **UNVERIFIED**.
- Монокуляр гүн нь өрөөний метрийн indoor model; гадаа, маш ойр, маш хол,
  бага гэрэлд алдаатай. iOS app-ийн калибровк одоогоор нэг скаляр
  коэффициент; desktop дээр олон зайн scale/affine профайл, тусдаа holdout
  validation, source/resolution/model hash холболт нэмэгдсэн. Камерын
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
- **LiDAR/sceneDepth сонголт харагдахгүй** — зөв: production нь RGB-only
  монокуляр зам. Хуучин хувилбар дээр LiDAR сонголт харагдвал шинэ build-ийг
  дахин суулгана.
- **Free account expired** — Xcode-оор дахин build хийж, provisioning-ыг
  шинэчилнэ.

## Лиценз ба эх сурвалж

- Python OV-M3D: https://github.com/JinLight0818/OV-M3D (AGPL-3.0)
- YOLO-World / Ultralytics: AGPL-3.0
- Depth Anything V2: upstream Small нь Apache-2.0; exact metric checkpoint-ийн
  license-ийг түгээхийн өмнө баталгаажуулна. Apple-ийн Core ML build нь
  харьцангуй гүн тул ашиглагдаагүй.
- `OVM3DCore` нь Foundation-оос өөр Apple framework импортлохгүй.

---

## OV-M3D Desktop: iPhone USB-C кабелиар

> **UNVERIFIED:** энэ орчинд iPhone, USB-C кабель, DroidCam апп байхгүй тул
> доорх замыг бодитоор ажиллуулж шалгаагүй. Зөвхөн командуудын syntax,
> багцын нэр, апп-ын кодын зам болон өөр өөр fake source-уудыг тестээр
> шалгасан. Эхний бодит шалгалтыг браузераар хийнэ.

iPhone нь Linux дээр шууд UVC вебкамер болж харагддаггүй. Хамгийн бага
өөрчлөлттэй зам нь `usbmuxd` + `iproxy`-оор iPhone дээрх DroidCam серверийн
TCP портыг USB-ээр локал порт руу дамжуулж, одоогийн HTTP video reader-ээр
унших юм. Энэ таамаглал нь DroidCam сервер зөвхөн Wi-Fi интерфейс биш,
usbmuxd-ээр хүрэх порт дээр сонсож байгааг шаардана.

### 1. Багц ба утасны тохиргоо

Ubuntu дээр дараах багцуудыг шалгасан (энд sudo ажиллуулаагүй):

```bash
sudo apt install libimobiledevice-utils libusbmuxd-tools
```

`idevice_id` нь `libimobiledevice-utils`, `iproxy` нь `libusbmuxd-tools`
багцад байна. `usbmuxd` нь тусдаа үйлчилгээ; ихэвчлэн аль хэдийн суусан
байдаг. Шалгах:

```bash
idevice_id -l
systemctl status usbmuxd
```

Утас дээр:

1. DroidCam-ыг нээж, камерын дэлгэц бэлэн болгоно.
2. USB-C ↔ USB-C кабелиар Ubuntu зөвт холбоно.
3. iPhone дээр **Trust this computer / Энэ компьютерт итгэх** дарна.
4. Утасны дэлгэцийг түгжихгүй байх; дахин холбох шаардлагатай бол кабелиа
   салгаж залгана.

Хэрэв `idevice_id -l` хоосон бол утас түгжигдсэн, Trust хийгдээгүй,
`usbmuxd` ажиллахгүй, эсвэл цэнэглэх-only кабель байж болно. `usbmuxd`
багцтай ирдэг udev дүрэм (`/usr/lib/udev/rules.d/39-usbmuxd.rules`) ажиллаж
байх ёстой. Дахин холбож, `systemctl status usbmuxd`-ийг шалгана.

### 2. Локал TCP tunnel

```bash
scripts/iphone_usb.sh [local_port] [device_port]
# жишээ: scripts/iphone_usb.sh 4747 4747
```

Скрипт нь:

- `idevice_id`, `iproxy`, `curl`-ийг шалгана; дутуу бол зөвхөн
  `sudo apt install ...` мөрийг хэвлэнэ (өөрөө sudo ажиллуулахгүй);
- `idevice_id -l`-ээр утас харна; хоосон бол Trust/reconnect заавар өгнө;
- локал портын завгүй байдлыг `ss`-ээр шалгана;
- `iproxy LOCAL DEVICE`-ийг background-д эхлүүлж, PID-ийг хадгалж,
  EXIT/INT/TERM үед устгана;
- `http://127.0.0.1:4747/video` руу `curl -sS -m 5 -I` хийнэ;
- `PROBE: OK` эсвэл `PROBE: FAIL` болон боломжит шалтгааныг хэвлэнэ;
- апп-д тавих URL-ыг хэвлээд Ctrl-C хүртэл ажиллана.

DroidCam зарим тохиолдолд `HEAD` хүсэлтэд 405 буцаадаг. Тиймээс `PROBE: OK`
боловч HTTP 2xx/3xx биш бол браузераар `GET` хийх нь шийдвэрлэх шалгалт.
`PROBE: FAIL` үед ч iproxy ажиллаж байвал браузераар шалгаж болно.

### 3. Апп дээр холбох

1. `OV-M3D Desktop`-ыг нээнэ.
2. Эх сурвалжийн **Stream preset**-оос **iPhone USB (127.0.0.1:4747)**-ыг
   сонгоно; URL нь `http://127.0.0.1:4747/video` болж дүүрнэ.
3. **Connect Stream** дарна.
4. HUD дээр `Эх ... fps`, `frame age ... ms`, `drop ...` болон
   capture/detector/depth/measure/render/E2E хугацааг харна.

Wi-Fi хувилбартай харьцуулахдаа **Wi-Fi (DroidCam)** preset эсвэл Custom
URL ашиглана. `192.168.0.224` нь тухайн утасны одоогийн Wi-Fi хаяг; IP
өөрчлөгдвөл Custom-оор засна. Preset болон сүүлийн амжилттай URL нь
QSettings-д хадгалагдана; URL-ийн нууц хэсгийг хадгалахгүй.

### 4. Алдаа засах

- **`idevice_id -l` хоосон:** утсаа нээх, Trust, өөр кабель/порт, `usbmuxd`
  үйлчилгээ, udev rules-ийг шалгана. `iproxy`-г утасгүйгээр ажиллуулахгүй.
- **Локал порт завгүй:** `scripts/iphone_usb.sh 4748 4747`, дараа нь апп-д
  `http://127.0.0.1:4748/video` өгнө.
- **`PROBE: FAIL`:** DroidCam сервер 4747-д сонсохгүй, зөвхөн Wi-Fi
  интерфейс дээр bind хийсэн, эсвэл usbmuxd/Trust асуудалтай байж болно.
  Браузераар шалгах; болохгүй бол доорх path B.
- **Видео хөлдөх:** DroidCam-ыг дахин нээх, кабелиа салгаж залгах, апп-ын
  reconnect/backoff-ыг хүлээх. Frame age өсөж байвал сервер/кабель, зөвхөн
  inference ms өндөр байвал CPU/GPU ачаалал.
- **GPU→CPU fallback:** HUD/status bar дахь exception текстийг харна;
  `--diagnose` нь OpenVINO-гийн боломжит төхөөрөмжүүдийг харуулна.

### 5. Path B: DroidCam client → v4l2loopback

Энэ нь зөвхөн баримтжуулсан fallback; апп-ын код үүнийг автоматаар
суулгахгүй, системийн тохиргоо өөрчлөхгүй.

DroidCam-ийн албан ёсны Linux хуудаснаас баталсан зүйл
(<https://www.dev47apps.com/droidcam/linux/>):

- DroidCam Linux client нь iOS USB холболтод `usbmuxd`-тэй харилцана.
- Linux client нь GUI эсвэл `droidcam-cli` хэлбэрээр байна.
- Видео нь `v4l2loopback-dkms` эсвэл DroidCam-ийн `v4l2loopback-dc`
  модулиар `/dev/video*` төхөөрөмж болно.

Баталж чадаагүй зүйл: `droidcam-cli`-ийн iOS USB-ийн яг аргументын
синтаксийг албан ёсны хуудас дээр тодорхой бичээгүй. Тиймээс энэ repo-д
таамагласан CLI команд оруулаагүй. GUI client ашиглах нь илүү найдвартай;
DroidCam-ийн зааврын дагуу `v4l2loopback` суулгаж, client-ыг эхлүүлсний
дараа апп-ын **Камер** жагсаалтыг ↻ товчоор шинэчилж, нэрлэгдсэн
`/dev/video*` төхөөрөмжийг сонгоно.

Ubuntu дээр `v4l2loopback-dkms` (apt-cache-аар шалгасан) эсвэл DroidCam-ийн
тусдаа `v4l2loopback-dc` драйверыг албан ёсны зааврын дагуу суулгана;
`v4l-utils` нь төхөөрөмжийг шалгахад тустай. Эдгээрийг энэ repo-гийн скрипт
суулгахгүй.

Апп нь Linux дээр `cv2.CAP_V4L2`-оор нээж, MJPG, сонгосон нягтрал,
`CAP_PROP_BUFFERSIZE=1`-ийг хүснэ; энэ нь loopback/UVC төхөөрөмжийн frame
хуримтлалыг багасгана. `/sys/class/video4linux/*/name` байхгүй үед
Windows/бусад системд дугаарын жагсаалт руу шилжинэ.

### 6. Inference-ийн хурд: bench script

```bash
.venv-desktop/bin/python scripts/bench_pipeline.py --help
.venv-desktop/bin/python scripts/bench_pipeline.py \
  --image assets/docs/indoor_cup_desk.png --depth-device CPU
.venv-desktop/bin/python scripts/bench_pipeline.py \
  --image assets/docs/indoor_cup_desk.png --depth-device GPU
```

Скрипт нь GUIгүйгээр бодит detector/depth IR-ийг ачаалж, detector ба depth-ийг
тусад нь дундаж/p95/ FPS-ээр хэмжинэ. Загвар байхгүй бол export командыг
хэвлээд exit 1 болно. HUD-ийн stage timing-той хамт харвал:

- зөвхөн `frame age`/`source fps` муу, inference ms хэвийн → кабель/Wi-Fi
  эсвэл DroidCam;
- `detector`/`depth` ms өндөр → CPU/GPU, depth interval, загварын хэмжээ;
- GPU→CPU fallback байвал exception текстийг харна.

### 7. Хурдасгах

Detector-ийн хурдыг GUI-ээс эсвэл export/bench хэрэгслээр тохируулна. Бүх тоо
нь `assets/docs/indoor_cup_desk.png` дээр 3 warmup + 50 хэмжсэн кадраар,
`scripts/bench_pipeline.py`-аар авсан бөгөөд дэлгэрэнгүй түүхийг
`.agent/PLANS.md`-ээс харна.

| Тохиргоо | Detector mean/p95 | Depth mean/p95 | Concurrent pipeline |
|---|---:|---:|---:|
| CPU detector + GPU depth, алхам 1 (хуучин default) | 293.3 / 330.3 ms | 115.1 / 123.1 ms | 4.43 FPS (3 run median) |
| GPU detector + GPU depth, алхам 1 (шинэ default) | 56.8 / 60.4 ms | 100.3 / 109.2 ms | 7.01 FPS (3 run median) |
| CPU detector + GPU depth, алхам 2 | 145.0 / 333.1 ms | 109.3 / 120.2 ms | 7.74 FPS (3 run median) |

- **Detector төхөөрөмж** — `GPU` нь хэмжилтээр detector-ийн дундаж хугацааг
  ~5.2× бууруулсан тул default болсон (combined pipeline 4.43 → 7.01 FPS).
  GPU дээр IR-ийн FP16 гаралт NaN болсон тул detector нь `precision: f32`
  ашиглана; бусад машин дээр ч гаралт NaN/Inf бол CPU руу автоматаар шилжиж,
  шалтгааныг HUD/status bar-д харуулна. GPU байхгүй бол мөн CPU fallback.
- **Detector алхам** — 1 бол кадр бүрт бүрэн detector; 2–3 бол хооронд нь
  ByteTrack таамаглал ажиллуулна. Таамагласан хайрцаг тасархай шар өнгөтэй,
  JSON-д `"predicted": true` гэж хадгална. Хөдөлгөөн тасрах, prompt/эх
  сурвалж солигдох үед дараагийн кадр заавал бүрэн detector ажиллуулна.
- **Detector жижигрүүлэх** — 1.0 default. 0.5× нь IR-ийн 640×640 оролтыг
  өөрчлөхгүй; combined FPS 7.23 болсон нь 7.01 медианаас тогтвортой ялгаагүй
  тул default хэвээр.
- **IR оролтын хэмжээ** — жижиг IR экспортлохдоо:

```bash
# Жишээ: 320×320 export; models/detector_320.xml болно
.venv-export/bin/python -m src.models.export_openvino --only detector --imgsz 320

# Боломжтой IR-үүдийг input size/precision-оор ижил зураг дээр харьцуулна
.venv-desktop/bin/python scripts/compare_detector_sizes.py \
  --images assets/docs --models models
```

GUI нь ачаалагдсан IR-ийн бодит оролтыг (жишээ нь `Detector: GPU · 320px`)
HUD дээр харуулна. `--imgsz`-гүй export нь хуучин `models/detector.xml`
замыг хэвээр ашиглана.

Benchmark:

```bash
.venv-desktop/bin/python scripts/bench_pipeline.py \
  --image assets/docs/indoor_cup_desk.png --frames 50 --warmup 3 \
  --detector-device GPU --depth-device GPU --detector-interval 1
.venv-desktop/bin/python scripts/bench_pipeline.py \
  --image assets/docs/indoor_cup_desk.png --frames 50 --warmup 3 \
  --detector-device CPU --depth-device GPU --detector-interval 2
```

### 8. Одоогийн хязгаарлалт

- iPhone/USB/DroidCam/камер/дэлгэцийн зам **UNVERIFIED**; MANUAL_CHECKS.md-ийн
  дарааллаар бодит төхөөрөмж дээр шалгана. Desktop OpenVINO CPU/GPU-ийн
  inference тоо нь дээрх bench-ээр хэмжигдсэн.
- DroidCam сервер usbmuxd-ээр хүрэхгүй бол path A ажиллахгүй; path B руу шилжинэ.
- `iproxy` нь TCP proxy; video codec/FFmpeg-ийн decode хурд нь үлдэнэ.
- GPU байхгүй эсвэл OpenVINO плагид ачаалагдахгүй бол CPU fallback; шалтгаан
  status bar/HUD/log-д хадгалагдана.
