# OV-M3D desktop — detector хурдатгалын тайлан

Салбар: `iphone-app`. Энэ ажлаар зөвхөн Python desktop апп өөрчлөгдсөн;
Swift/iOS файлд хүрээгүй. Бүх хурдны тоо нь
`scripts/bench_pipeline.py`-ийн бодит гаралтаас авсан бөгөөд түүхий
команд/тоонууд `.agent/PLANS.md`-д бүрэн байна.

## Дүгнэлт

Detector-ийг GPU дээр ажиллуулж, кадр алгасах үед ByteTrack таамаглал
ашиглах боломж нэмэгдлээ. Хэмжилтээр **default pipeline 4.43 FPS-ээс
7.01 FPS болж (1.58×)**, detector-ийн өөрийн дундаж хугацаа **293.3 ms-ээс
56.8 ms болж (5.2×)** буурсан. Default detector төхөөрөмж CPU-ээс GPU болсон;
GPU байхгүй эсвэл GPU гаралт NaN/Inf бол OpenVINO автоматаар CPU руу шилжиж,
шалтгааныг HUD/status bar-д харуулна. GPU дээр энэ IR-ийн FP16 гаралт
бүхэлдээ NaN болсон тул detector нь `precision: f32` ашиглана; depth нь
өөрийн default precision-оо хадгална.

## Өмнө / дараа

Нэг эх зураг (`assets/docs/indoor_cup_desk.png`), 3 warmup + 50 хэмжсэн кадр,
3 удаагийн ажиллуулгын медиан:

| Тохиргоо | Detector mean / p95 | Depth mean / p95 | Concurrent pipeline |
|---|---:|---:|---:|
| Өмнө: CPU detector + GPU depth, алхам 1 | 293.3 / 330.3 ms | 115.1 / 123.1 ms | 4.43 FPS |
| Дараа: GPU detector + GPU depth, алхам 1 | 56.8 / 60.4 ms | 100.3 / 109.2 ms | 7.01 FPS |
| Нэмэлт: CPU detector + GPU depth, алхам 2 | 145.0 / 333.1 ms | 109.3 / 120.2 ms | 7.74 FPS |
| Нэмэлт: GPU detector + GPU depth, алхам 2 | 28.6 / 60.0 ms | 102.3 / 112.8 ms | 8.17 FPS |

Тайлбар:

- Detector CPU-ийн 145.0 ms нь бүрэн detector болон хямд predicted кадруудын
  холимог; бүрэн detector-ийн p95 (333 ms) өөрчлөгдөөгүй.
- GPU+GPU үед detector алхам 2 нь бага зэрэг нэмэгдэл өгсөн (7.01 → 8.17),
  гэхдээ default алхам 1 хэвээр; хэрэглэгч UI-ээс сонгоно.
- `--detector-downscale 0.5` нь IR-ийн 640×640 оролтыг өөрчлөхгүй; combined
  7.23 FPS нь 7.01 медианаас тогтвортой ялгаагүй тул default 1.0.

## Хийсэн өөрчлөлт

1. **Detector алхам / predicted tracking (M1).**
   `detector_every_n_frames` (1–10, default 1), `max_predict_frames` (default
   6). Алгассан кадрт ByteTrack-ийн байнгын хурдны таамаглал ажиллаж, track
   ID/ангилал хадгалагдана. Таамагласан хайрцаг тасархай шар, жагсаалтад
   `(P)`/`таамаглал`, JSON-д `"predicted": true`. Хүрээнээс гарсан эсвэл
   6-аас олон таамагласан track унана. Discontinuity, prompt солих, эх
   сурвалж солих үед дараагийн кадр заавал бүрэн detector ажиллуулна.
2. **IR оролтын хэмжээ (M2).**
   `python -m src.models.export_openvino --only detector --imgsz 320` нь
   `models/detector_320.xml` (мөн `.onnx`, `.labels.json`) үүсгэнэ; `--imgsz`
  гүй үед хуучин `models/detector.xml` зам хэвээр. `Detector` IR-ийн бодит
   оролтыг уншиж, HUD `Detector: GPU · 320px` гэж харуулна.
   `scripts/compare_detector_sizes.py` нь боломжтой IR-үүдийг ижил зураг дээр
   detections/mean confidence/latency-аар харьцуулна; зураг, загвар, labels
   байхгүй эсвэл загвар ачаалагдахгүй бол алгасна.
3. **Detector CPU/GPU (M3).**
   GUI-д `Detector төхөөрөмж` сонголт нэмэгдэж, одоо байгаа shared `ov.Core`,
   cache, per-worker compiled runtime-ийг ашиглана. GPU дээр FP16 гаралт
   бүхэлдээ NaN болсон тул detector нь `precision: f32`; гаралт NaN/Inf
   хэвээр бол эсвэл compile/inference алдаа гарвал CPU руу шилжиж,
   `GPU→CPU: ...` шалтгааныг харуулна. Default GPU болсон.
4. **Pipeline (M4).**
   Capture/stream нь хамгийн шинэ кадрыг л үлдээдэг, detector mailbox нь
   capacity-1. HUD-д `Detector … fps` ба `Display … fps` тусдаа харагдана.
   Downscale нь undistort-ийн дараа хийгдэж, letterbox-ийн дараах хайрцгийг
   эх кадрын координат руу яг буцаадаг нь тестээр батлагдсан.
5. **Хэмжилтийн хэрэгсэл.**
   `scripts/bench_pipeline.py` нь `--detector-device`, `--detector-interval`,
   concurrent detector+depth FPS-ийг дэмжинэ. README-д “Хурдасгах” хэсэг,
   MANUAL_CHECKS-д desktop speed/tracking шалгалтууд нэмэгдсэн.

## Баталгаажуулалт

- `QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q`:
  **149 passed**.
- `ruff check src tests scripts/bench_pipeline.py scripts/compare_detector_sizes.py`:
  **clean**.
- `shellcheck -S warning scripts/*.sh`: **clean**.
- Benchmark: CPU/GPU detector ба depth, 50 кадр, 3 удаа; concurrent pipeline
  FPS бүртгэгдсэн (дэлгэрэнгүй `.agent/PLANS.md`).
- Автомат тестээр батлагдсан: track prediction/age reset, discontinuity
  reset, dashed box, JSON `predicted`, IR input size, export нэр/default зам,
  compare script-ийн skip, HUD detector/display FPS, downscale/letterbox
  mapping, undistort дараалал, newest-frame mailbox.
- `assets/docs/indoor_cup_desk.png` дээр CPU ба GPU (f32) detector ижил 3
  илрүүлэлт, label, box, confidence өгсөн (`cup` 0.385, `laptop` 0.215,
  `phone` 0.514). GPU FP16 нь бүхэлдээ NaN өгсөн.

## UNVERIFIED (гараар шалгах)

Дараах зүйлсийг энэ орчинд бодит камер/дэлгэцгүй тул **UNVERIFIED** гэж
тэмдэглэв. Алхам бүр `MANUAL_CHECKS.md`-ийн 11-р хэсэгт байна.

- Бодит камер/iPhone/USB/DroidCam-аас ирэх кадр дээрх track тогтвортой байдал,
  dashed predicted box-ийн харагдац, хайрцгийн объекттой давхцал.
- 10 минутын thermal/continuous ажиллагаа, GPU throttle.
- Пайплайны HUD/display FPS-ийн бодит дэлгэц дээрх утга.
- Бодит камерын кадр дээрх CPU vs GPU detector-ийн хайрцгийн IoU/ангиллын
  харьцуулалт (статик sample дээр ижил 3 илрүүлэлт гарсан).
- Тухайн хэрэглэгчийн машин дээрх GPU plugin/fallback зан төлөв (энд
  OpenVINO GPU нь бодит төхөөрөмжөөр ачаалагдсан ч энэ нь зөвхөн энэ орчин).

## Хэрэглэгчийн эхний 3 алхам

1. **Шинэ default-оор ажиллуулна.**
   ```bash
   git switch iphone-app
   QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q
   .venv-desktop/bin/python -m src.ui.desktop
   ```
   App нээгдээд HUD/status bar дээр `Detector: GPU (OpenVINO)` эсвэл
   `GPU→CPU: ...` шалтгааныг харна.
2. **Хурдны тоог өөрийн машин дээр батална.**
   ```bash
   .venv-desktop/bin/python scripts/bench_pipeline.py \
     --image assets/docs/indoor_cup_desk.png --frames 50 --warmup 3 \
     --detector-device GPU --depth-device GPU --detector-interval 1
   ```
   Гаралтын `Detector`, `Depth`, `Combined pipeline` мөрүүдийг `.agent/PLANS.md`
   дахь энэ орчны тоотой харьцуулна. GPU байхгүй бол `--detector-device CPU`
   болон `--detector-interval 2`-оор харьцуулна.
3. **Камер дээр tracking/box-оо шалгана.** `MANUAL_CHECKS.md`-ийн 11-р
   хэсгийн дарааллаар Detector алхам 3, prompt/seek reset, downscale+undistort,
   IR 320px HUD, 10 минутын thermal шалгалтыг хийнэ. Үр дүнг `MANUAL_CHECKS.md`
   болон энэ тайлангийн UNVERIFIED хэсэгт тэмдэглэнэ.
