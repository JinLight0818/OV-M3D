# OV-M3D

> **Production горим: зөвхөн нэг гар утасны RGB камер (RGB-only).** ESP32, ToF,
> LiDAR, Kinect болон гадаад зай хэмжигч production inference-д хэрэглэхгүй;
> legacy ESP32 код default-аар унтраалттай. Утасны live холболт, бодит
> физик зай болон iPhone app device тест нь **UNVERIFIED** хэвээр.

**Open-Vocabulary RGB-only 3D Spatial Measurement**<br>
*Гар утасны нэг RGB камераас объект таньж, метрийн monocular depth, зай,
3D байрлал, харагдах өргөн/өндөр, pair distance болон uncertainty-г offline
desktop дээр тооцдог систем.*

OpenVINO, OpenCV, PySide6 болон Swift/OVM3DCore дээр ажилладаг offline-first
систем. Үндсэн оролт нь утасны RGB camera stream (Wi-Fi MJPEG эсвэл iPhone
USB tunnel) эсвэл утсаар бичиж авсан RGB видео replay. Камерын intrinsic
metadata, focal length, resolution, orientation, lens/zoom л ашиглана; ARKit
sceneDepth, smoothedSceneDepth, AVFoundation depth data, LiDAR, ToF, Kinect
зэрэг гүний мэдрэгчийг production pipeline-д ашиглахгүй.

Координатын эх нь камерын оптик төв. $X$ баруун, $Y$ доош, $Z$ урагш чиглэнэ.
Хэмжилтийн цэг нь bbox төв цацраг дээрх харагдах гадаргуугийн robust гүнд
оршино. Харагдах хэмжээ нь бодит бүтэн хэмжээ биш; налуу, халхлагдсан,
толигор, тунгалаг биетэд алдаа ихэснэ. Ганц RGB зургаас абсолют масштабыг
геометрийн хувьд нэг утгатай тогтоох боломжгүй тул metric model, camera
profile, scale profile болон uncertainty-г хамт ашиглана; ямар ч нөхцөлд
"0% алдаа" эсвэл баталгаат сантиметрийн нарийвчлал гэж зарлахгүй.

## Суулгах ба эхний ажиллуулалт

Ubuntu 26.04 болон Windows дээр тусдаа Python 3.12 орчин үүсгэнэ. Командуудыг төслийн үндсээс ажиллуулна.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[desktop,dev]"
ov-m3d-desktop --diagnose
ov-m3d-desktop --self-test
ov-m3d-desktop
```

Windows PowerShell дээр орчныг `py -3.12 -m venv .venv` гэж үүсгээд `.venv\Scripts\Activate.ps1` гэж идэвхжүүлнэ. Ubuntu дээр `bash scripts/setup_ubuntu.sh` нь Python, Qt болон Intel GPU-ийн системийн хамаарлыг суулгана. Өмнөх `.venv`-д Ultralytics байвал скрипт desktop-д `.venv-desktop` ашиглана.

### Загвар бэлтгэх

Анхны жин татах, хөрвүүлэхэд сүлжээ хэрэгтэй. PyTorch болон Ultralytics-ийг Python 3.12 бүхий тусдаа экспортын орчинд суулгана. Desktop нь `models/` доторх OpenVINO `.xml`, `.bin`, detector-ийн `.labels.json` файлыг ашиглана.

```bash
python3.12 -m venv .venv-export
.venv-export/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
.venv-export/bin/python -m pip install -e ".[export]"
.venv-export/bin/python -m src.models.export_openvino
```

Windows дээр экспортын Python нь `.venv-export\Scripts\python.exe` байна. Ubuntu дээр `bash scripts/setup_ubuntu.sh --export` орчныг бэлдэнэ. Өөр ангилал шаардлагатай бол `config/default_config.yaml` дахь `detector.prompts`-ийг солиод экспортын орчноос `python -m src.models.export_openvino --only detector` ажиллуулна. [YOLO-World](https://docs.ultralytics.com/models/yolo-world/) · [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)

### OpenCV ба Qt

Desktop орчны `python -m pip list`-д `opencv-python-headless` дангаараа харагдана. Хуучин desktop орчноо цэвэрлэх бол тухайн орчинд дараахыг ажиллуулна.

```bash
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
python -m pip install --no-deps --force-reinstall "opencv-python-headless>=4.9,<5"
python -m pip check
```

`pip check` Ultralytics-ийн OpenCV хамаарлын алдаа харуулбал шинэ desktop venv үүсгэнэ. `ov-m3d-desktop --platform xcb` нь X11/XWayland, `--platform wayland` нь Wayland-ыг сонгоно. GUI болон төхөөрөмжийн туршилтыг [MANUAL_CHECKS.md](MANUAL_CHECKS.md)-ээр дагана.

### Утасны RGB камер (үндсэн оролт)

Production горимд утасны нэг RGB камерыг ашиглана. `mode: rgb_only` үед
ToF/LiDAR/ESP32/гадаад гүний мэдрэгч шаардахгүй; зөвхөн RGB кадр болон
камерын RGB metadata (intrinsics, resolution, orientation, lens/zoom) орно.

1. **Утсан дээр DroidCam (эсвэл ижил MJPEG) асааж**, компьютертэй ижил LAN-д
   холбоно. Desktop дээр **Эх сурвалж → Stream URL** талбарт
   `http://<phone-ip>:4747/video` оруулаад **Connect Stream** дарна.
   Одоогийн LAN нь `192.168.0.129/24`; `192.168.0.224:4747` хариу өгөөгүй,
   iPhone холбогдоогүй үед энэ зам **UNVERIFIED**.
2. **iPhone USB-C path:** `scripts/iphone_usb.sh 4747 4747` нь `usbmuxd` +
   `iproxy`-ээр `http://127.0.0.1:4747/video` руу tunnel хийнэ. Утаснаа
   **Trust** дарж, DroidCam-ыг асаана. Энэ машин дээр Apple USB төхөөрөмж
   байхгүй, `iproxy`/`idevice_id` суугаагүй, `usbmuxd` inactive тул
   **UNVERIFIED**.
3. **Профайл:** `data/phone_benchmark/manifest.json` болон
   `config/phone_profile.template.yaml`-ийн дагуу тухайн утасны нэг линз,
   нэг zoom, нэг resolution, нэг orientation-оор `PhoneCameraProfile` YAML
   үүсгэнэ (`src/calibration/phone_profile.py`; schema:
   `data/phone_benchmark/profile_schema.json`). Intrinsics-ийг камерын
   intrinsic metadata эсвэл **Камерын дотоод үзүүлэлт → Калибровк wizard…**
   (15–25 кадр, holdout validation, blur/clip/duplicate шалгалт)-аар авна.
   Lens/zoom/resolution/orientation/mirror/model hash өөрчлөгдвөл профайл
   хүчингүй болж, хэмжилт `ESTIMATED` + mismatch шалтгаантай болно.
4. **Live RGB-only pipeline (CLI):**

```bash
# Wi-Fi MJPEG / USB tunnel live stream (profile-той)
.venv-desktop/bin/python scripts/phone_rgb_pipeline.py \
  --source http://<phone-ip>:4747/video \
  --profile data/phone_benchmark/profiles/<phone_profile>.yaml \
  --transport wifi_mjpeg --device-id iphone15pro-user --lens rear-wide-1x \
  --out-dir results/phone_benchmark/live_wifi --device GPU --detector-device GPU

# Утсаар бичиж авсан RGB видео replay (sidecar/profile-той)
.venv-desktop/bin/python scripts/phone_rgb_pipeline.py \
  --source /path/to/phone_rgb.mp4 \
  --profile data/phone_benchmark/profiles/<phone_profile>.yaml \
  --transport replay --out-dir results/phone_benchmark/replay_phone --device GPU
```

5. **Desktop UI:** `ov-m3d-desktop` дээр **Stream URL → Connect Stream** эсвэл
   **Видео** сонгож, **Хэмжилт** хэсгийн объектын хүснэгтээс `± uncertainty`,
   `✓ баталгаажсан / ≈ тооцоолсон / хуучирсан (N кадр) / хүчингүй` төлөвийг
   харна. Snapshot/CSV/JSON/MP4 export нь тухайн кадрын source, profile,
   calibration, model hash, status, uncertainty, depth age-г хамт хадгална.
6. **Бодит physical reference туршилт:** `scripts/phone_reference_capture.py`
   нь туузаар хэмжсэн `reference_m` (axial Z), reference instrument/resolution/
   uncertainty, trial/split-ийг бичиж, 30–100 fresh frame-аас median/MAD,
   coverage, status гаргаж, `scripts/calibrate_scale.py`-д бэлэн CSV үүсгэнэ.
   Протокол: `data/phone_benchmark/protocol.json` (calibration/validation/
   final holdout-ийг тусдаа физик session болгон хуваана; holdout-д тааруулахгүй).
   Утас байхгүй үед бодит reference хэмжилт хийх боломжгүй тул
   `results/phone_benchmark/per_trial.csv` нь `UNVERIFIED` гэж бүртгэсэн.

Холболт тасрахад сүүлчийн сайн кадр дэлгэцэд үлдэж, апп автоматаар дахин
холбогдоно. Дүрс яг ижил байдалтай 2 секундээс удаан давтагдвал хөлдсөн гэж
үзнэ. Нэвтрэх мэдээлэл, URL-ийн query, fragment нь хадгалсан хаяг болон
экспортын мета өгөгдөлд орохгүй. Сүлжээний урсгал зөвхөн LAN дотор; cloud,
telemetry, analytics байхгүй. Камерын зураг зөвшөөрөлгүй хадгалахгүй.

### Intel GPU

Core 5 120U дээр Ubuntu 26.04-ийн `intel-opencl-icd`, `libze-intel-gpu1`, `libze1`, `ocl-icd-libopencl1` багцуудыг хэрэглэх боломжтой. Суулгахдаа `--no-install-recommends` өгнө. Өмнөх `intel-opencl-icd-legacy` багцыг зөвхөн legacy Intel төхөөрөмж ашигладаггүй машин дээр хасна. [Ubuntu Intel Compute Runtime](https://packages.ubuntu.com/source/resolute/libs/intel-compute-runtime)

```bash
sudo usermod -aG render,video "$USER"
# Системээс гараад дахин нэвтэрсний дараа
clinfo -l
ov-m3d-desktop --diagnose
```

Анхны тохиргоонд detector GPU (f32) ба depth GPU дээр ажиллана. GPU ашиглах боломжгүй үед CPU руу fallback хийж, шалтгаан log/HUD/status bar-д харагдана. ToF/ESP32 fusion болон serial нь `fusion.enabled: false`, `serial.enabled: false` тул production RGB-only горимд ачаалагдахгүй. Дахин эхлэхэд OpenVINO өмнө хөрвүүлсэн загварын кэшийг ашиглана. [OpenVINO GPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html)

### Шалгалт ба багцлалт

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
python -m ruff check src tests scripts hooks
ov-m3d-desktop --self-test
xvfb-run -a ov-m3d-desktop --self-test --gui --platform xcb
python -m build
python scripts/build_desktop.py --self-test
```

Self-test нь OpenVINO detector-ийг CPU дээр ажиллуулна. `models/` байхгүй үед түр синтетик IR үүсгэнэ. PyInstaller нэг хавтаст багцыг `dist/OV-M3D/` дотор үүсгэнэ. Бэлэн моделиудыг `models/` хавтсанд байрлуулна.

## Дэлгэц ба удирдлага

Desktop дээр зураг, видео, USB камер эсвэл сүлжээний урсгал нээнэ. Ижил кадрын depth болон detection бэлэн болоход объектын хэмжээс, хоорондын зайг шинэчилнэ. HUD хэмжилтийн кадрын хоцролтыг харуулна. Хоёр цэгийн зайг шугамаар хэмжиж, агшныг PNG, CSV эсвэл JSON хэлбэрээр хадгалж болно.

ESP32 ToF нэгтгэлийг `src.app`-ийн хуучин OpenCV цонхтой горимоор ашиглана. Desktop дээр камерын калибровкыг **Камерын дотоод үзүүлэлт → Калибровк wizard…** цонхоор зурагтай хавтас эсвэл бодит камераас шууд (Qt дотор, HighGUIгүйгээр) хийнэ. ToF-ийн desktop UI автомат калибровк хараахан нэмэгдээгүй.

## Тооцооллын урсгал

1. Гажилт зассан нэг кадрыг илрүүлэгч ба гүний загварт ижил `FrameJob`-оор зэрэг өгнө. Суурь тохиргоонд detector нь Intel GPU дээр `precision: f32`, гүн нь Intel GPU дээр ажиллана. GPU байхгүй эсвэл NaN/Inf/compile алдаа гарвал CPU руу шилжиж, шалтгааныг HUD/status bar-д харуулна.
2. Production нь RGB-only: depth нь зөвхөн RGB monocular metric model-оос; ToF/LiDAR/ESP32 ашиглахгүй. Илрүүлэгчийн тогтмол үгсийг дахин кодлох шаардлагагүй. Шинэ үгсийг desktop-д ашиглахын тулд detector-ийг дахин хөрвүүлнэ. Нэмэлт PyTorch backend болон `dynamic_fallback` нь тусдаа экспортын орчинд ажиллана. `onnx` ба `openvino` нь хөрвүүлсэн үгсийг ашиглана. ByteTrack (объектыг кадр дамнуулан дугаарлах арга) хүрээ ба дугаарыг буцаана.
3. `depth_every_n_frames: 4` үед гүнийг дөрвөн кадр тутамд шинэчилнэ; «Нарийвчлалтай хэмжих» профайлд 1 болно. Гүний утгыг хүрээний төвийн өргөн, өндрийн 38 хувиас 30-р хувийн эрэмбээр сонгоно. Параметрийг 50 болговол медиан хэрэглэнэ.
4. Detector болон depth-ийн үр дүнг **ижил frame index**-ээр хослоно; detector-ийн үр дүнг 32 кадрын хязгаарлагдмал cache-д хадгалж, depth удаан ирсэн ч тэр кадрын хослолыг олно. Хослол хоцорсон бол `STALE` ба `depth_age_frames`-ээр тэмдэглэнэ. Frame discontinuity, seek, source/prompt/model change үед cache, tracker, smoother цэвэрлэгдэнэ.
5. **Legacy (production-д унтраалттай):** ESP32 ToF fusion нь зөвхөн `fusion.enabled: true` үед л ачаалагддаг; үндсэн RGB-only горимд огт ачаалагдахгүй. RGB-only depth correction дараалал: raw → focal/model correction → validated scale profile (a·z+b) → usable-range/extrapolation шалгалт → valid mask → geometry → smoothing.
6. 3D (гурван хэмжээст) координат болон харагдах хэмжээг олж, дугаар бүрд EMA (экспоненциал жинтэй дундаж) эсвэл Kalman Filter (төлөвийн эргэлзээг тооцох шүүлтүүр) хэрэглэнэ. Агшинд хадгалсан зайг шүүсэн координатаас тооцдог. [Урсгалын зураг ба багцын бүтэц](docs/03_system_architecture.md) · [Математик үндэслэл](docs/02_methodology_math.md)

## Хэмжилтийн чанар ба uncertainty

- Хэмжилт бүр `status` (`VALIDATED`, `ESTIMATED`, `STALE`, `INVALID`, `UNVERIFIED`), `reason`, `valid_ratio`, `sample_count`, `spread_m`, `uncertainty_m`, `source`, `depth_age_frames`-тэй. UI-ийн объектын хүснэгтэд зайг `±` uncertainty-тэй, төлөвийг тусдаа баганад харуулна.
- `measure_object` нь ROI-ийн хүчинтэй пикселийн харьцаа ≥0.5 ба ROI хэмжээнээс хамаарсан хамгийн бага түүврийн тоо (`max(4, min(64, ceil(0.02·ROI)))`) хангагдаагүй бол хэмжилт өгөхгүй. UI/export-д ийм объект `INVALID` + шалтгаантайгаар үлдэнэ; pair тооцохгүй.
- Uncertainty нь түүврийн MAD-аас гарсан стандарт алдаа болон (профайл байвал) validation RMSE-ээс гарсан харьцангуй алдааг квадрат нийлбэрээр нэгтгэж, `R`, өргөн, өндөр рүү Jacobian-аар тараана. Энэ нь **самплын + профайлын** тодорхойгүй байдал; загварын системтэй bias-ыг бодит reference хэмжилтгүйгээр мэдэх боломжгүй тул калибровкгүй үед `ESTIMATED` гэж тэмдэглэнэ.
- `VALIDATED` болгохын тулд камерын intrinsics нь `calibrated: true` байх ба гүний scale профайл нь тусдаа validation ажиглалтаар баталгаажсан (`validated: true`) байна.
- Export (JSON/CSV/PNG/MP4) нь ижил кадрын объект/pair/ruler-ийг `unit: "m"`, `calibration_id`, `profile_id`, `detector_frame_index`, `depth_age_frames`, `measurement_status`, `model_hashes`, `source_id`, `session_id`-тай хадгална. NaN/Inf нь JSON-д `null`, CSV-д хоосон нүд + `status`/`reason` болно; бичих үйлдэл атомик ба түр файл үлдээхгүй.

## Камер ба фокус

9×6 **дотоод булантай** буюу 10×7 нүдтэй хавтгай самбар ашиглана. Нэг нүдний талыг миллиметрээр хэмжинэ (жишээ нь 25 мм). Самбарыг дүрсний төв, булан, бүх quadrant, ойр ба хол зайд, зүүн баруун болон дээш доош өөр өөр налуутай, бүрэн харагдуулж авна. Хамгийн багадаа 8 ялгаатай, хурц, ирмэгээс таслагдаагүй кадр хэрэгтэй; зорилт 15–25. Давхардсан, бүдэг, таслагдсан кадрыг wizard болон CLI автоматаар татгалзана.

**Desktop wizard (санал болгож буй):** Controls → **Камерын дотоод үзүүлэлт → Калибровк wizard…**.
- «Хавтас сонгох» → зурагтай хавтсыг уншиж буланг автоматаар илрүүлнэ, эсвэл «Камер эхлүүлэх» → «Кадр авах»-аар бодит камераас авна (Qt дотор, HighGUI дуудахгүй).
- Нүдний бодит хэмжээг мм-ээр оруулж «Тохируулах ба хадгалах» дарна.
- Кадруудын 25% (дор хаяж 2) нь **holdout validation** болж фитэд орохгүй; үр дүнд `fit_rms_px`, `heldout_p95_px`, `heldout_rms_px`, per-view RMS, `validation_indices`, `calibration_id`, `model: pinhole_radial`, `square_mm` хадгална. Reprojection px нь метрийн 3D алдааны хэмжүүр биш гэдгийг тайланд тэмдэглэнэ.
- `config/camera_intrinsics.yaml` атомикаар бичигдэж, өмнөх файл `.bak` болж хадгалагдана. «Сүүлчийн backup сэргээх» товчоор буцаана.
- Calibration нь `source_id`/`lens` metadata-тай бол өөр source/линз дээр `resolve_intrinsics` fallback болгож, HUD/status-д шалтгааныг харуулна. Нягтрал өөрчлөгдөхөд intrinsics-ийг пикселийн төвийн дүрмээр масштаблана; aspect зөрвөл 60° HFOV fallback бөгөөд `ESTIMATED`.

CLI (зургаас, HighGUIгүй):

```bash
python -m src.calibration.camera_calibrate --images 'data/calibration/*.png' --square-mm 25
```

Анхны `config/camera_intrinsics.yaml` нь 640×480, `fx=fy=600` ойролцоолол (`calibrated: false`) тул өөрийн камерын утгаар солих хүртэл бүх хэмжилт `ESTIMATED` байна. Бичлэгийн үед калибрлалтай ижил харах өнцөг, фокус, тайралтыг хадгална. Desktop-ийн `train_focal_px`-ийн анхны утга `null` (батлагдсан жишиг фокусгүйгээр focal correction хийхгүй).

### Desktop-ийн depth scale (олон цэг)

1. Камераа хэмжихдээ хэрэглэх нягтрал, линз, zoom-оор тогтоож, rigid байрлуулна. Фокус/zoom/тайралт өөрчилбөл дахин калибрлана.
2. Камерын дотоод үзүүлэлтийг wizard-аар бодож, шаардлагатай бол хэвтээ харах өнцгийг оруулна.
3. **Олон цэгийн scale калибровк…** (эсвэл CLI) ашиглана. 0.5 / 1.0 / 1.5 / 2.0 / 2.5 / 3.0 м орчимд бодит target байрлуулж, туузаар хэмжсэн зайг метрээр оруулж дээж нэмнэ. Зарим зайг **validation** гэж тэмдэглэж фитэд оруулахгүй (дор хаяж 3 train, 3 validation; нийт ≥6 бие даасан зай). Нэг байрлалд 30–100 fresh кадрын медианыг ашиглана.
4. UI dialog нь `scale` (`a·Z_raw`) ба `affine` (`a·Z_raw+b`) хоёрыг train дээр Huber IRLS-ээр фит хийж, validation дээр RMSE-ээр харьцуулна. Affine нь зөвхөн validation RMSE-г ≥5% (ба 1e-6 м-ээс дээш) сайжруулж, condition ≤1e6 үед сонгогдоно. Validation нь train-ийн зайны мужаас гадуур бол `extrapolation: true`.
5. Профайл нь source, resolution, model id/hash, `a`, `b`, fit статистик, validation MAE/RMSE/p95/Emax/coverage, usable range, reference uncertainty, огноо, `calibration_id`-тайгаар QSettings профайлд (UI) эсвэл YAML-д (CLI) атомикаар хадгалагдана; хуучин файл `.bak`. UI профайлыг source/resolution/model hash таарвал л автоматаар ачаална.
6. Гүн засах дараалал: `raw depth → focal/model correction → profile (a·z+b) → valid mask → geometry → smoothing`. Scale давхар үржихгүй (UI depth spin нь `a`-г л харуулж, `b` тусдаа хадгална).

CLI-ээр бодит кадр цуглуулах (камер эсвэл видео; `--non-interactive` зөвхөн видео туршилтад):

```bash
# Зай бүрд 30 fresh кадр; 4 дэх зай бүр validation; нэгтгэсэн + түүхий CSV
.venv-desktop/bin/python scripts/capture_scale_samples.py \
  --source 0 --distances 0.5,1.0,1.5,2.0,2.5,3.0 --frames 30 \
  --validation-every 4 --output data/scale_observations.csv \
  --raw-output data/scale_raw_frames.csv

# Fit + holdout validation + YAML профайл
.venv-desktop/bin/python scripts/calibrate_scale.py \
  --observations data/scale_observations.csv --output data/scale_profile.yaml \
  --source camera:0 --resolution 640x480 --model-id depth-anything-v2-metric-indoor-small \
  --reference-uncertainty-m 0.002
```

Хуучин «Мэдэгдэж буй зайгаар калибрлах…» нэг цэгийн горим хэвээр байгаа боловч `validated: false` тул `ESTIMATED` гэж тэмдэглэгдэнэ. Нэг цэгийн scale-ыг зөвхөн хурдан шалгалтад ашиглана.

## Legacy ESP32 ToF (production-д шаардахгүй, default унтраалттай)

> Энэ хэсэг нь зөвхөн хуучин ESP32 ToF туршилтын legacy замд зориулагдсан.
> Үндсэн утасны RGB-only хэмжилтэд ESP32, ToF, LiDAR огт шаардахгүй;
> `fusion.enabled: false`, `serial.enabled: false` нь default. Legacy зам
> `src.app`-ийн хуучин OpenCV цонхтой горимд л `fusion.enabled: true` үед ажиллана.

3.3 В тэжээл, 3.3 В логик дэмждэг бэлэн мэдрэгчийн хавтан сонгоно. I2C (хоёр утаст өгөгдөл дамжуулах шугам)-д нэг мэдрэгч холбоно. Тэжээлийг салгасан үед утсаа холбоно.

| Мэдрэгчийн шон | ESP32-C3 SuperMini | ESP32 DevKit | Зориулалт |
|---|---|---|---|
| `VIN/3V3` | `3V3` | `3V3` | Хавтангийн 3.3 В оролт |
| `GND` | `GND` | `GND` | Нийтлэг газардуулга |
| `SDA` | `GPIO4` | `GPIO21` | Өгөгдөл |
| `SCL` | `GPIO5` | `GPIO22` | Цаг |

Arduino IDE (микроконтроллерын програм бичих орчин)-д Espressif-ийн `esp32` хавтангийн багцыг суулгана. Сонгосон мэдрэгчдээ тааруулж сангийн менежерээс `VL53L1X` (Pololu-ийн нэг бүст мэдрэгчийн сан) эсвэл `SparkFun VL53L5CX Arduino Library` (8×8 бүст мэдрэгчийн сан)-г суулгана. `firmware/esp32_tof_reader/esp32_tof_reader.ino` файлыг нээнэ. `USE_VL53L5CX` нь 0 бол нэг бүст, 1 бол 64 бүст мэдрэгч ажиллана. C3-д `ESP32C3 Dev Module`, шууд USB холболтод `USB CDC On Boot → Enabled`, энгийн DevKit-д `ESP32 Dev Module` сонгож тохирох порт руу бичнэ. Цуваа дэлгэцээр 921600 бодод нэг мөрийн багц ирж байгааг үзээд дэлгэцээ хааж үндсэн програмыг ажиллуулна. Портыг автоматаар танихгүй бол `serial.port`-д төхөөрөмжийн замыг өгнө. [Нэг бүст мэдрэгчийн сан](https://github.com/pololu/vl53l1x-arduino) · [Олон бүст мэдрэгчийн сан](https://github.com/sparkfun/SparkFun_VL53L5CX_Arduino_Library)

OpenSCAD (параметрт биет загварчлах хэрэгсэл)-д `hardware/sensor_mount.scad` файлыг нээнэ. Дэлгэцийн зузаан, зөөлөвчний зай, хавтангийн өргөн, шурагны төв хоорондын зайг өөрийн эд ангид тааруулна. Хавчаарын ирмэг дэлгэцийн хүрээнд тулж, камерын харах талбай чөлөөтэй байна. Хоёр линзийг урагш зэрэгцүүлээд төв хоорондын баруун, доош чиглэлийн зөрүүг метрээр хэмжиж `fusion.dx_m`, `fusion.dy_m`-д оруулна. Анхны 25 мм нь жишээ утга. Хэвлэх файлыг дараах тушаалаар гаргана.

```bash
sudo apt install openscad
openscad -o /tmp/sensor_mount.stl hardware/sensor_mount.scad
```

## Sample медиа ба demo

`assets/samples_manifest.json` нь Wikimedia Commons-оос лицензтэй (CC0 / CC BY /
CC BY-SA) бодит шууд холбоос, зохиогч, лиценз, хэмжээ, MIME болон attribution
мэдээллийг хадгална. Татсан медиа нь `assets/samples/` дотор Git-д орохгүй.

```bash
# Сүлжээний холбоос, MIME, magic byte, license мета өгөгдлийг шалгах
python scripts/fetch_samples.py --validate-only

# Категориор татах
python scripts/fetch_samples.py --category indoor_objects
python scripts/fetch_samples.py --category video_walkthrough

# Загваргүй CI/demo (synthetic) ба бодит загвартай demo
python scripts/generate_demo_media.py --mock
python scripts/generate_demo_media.py
```

`--mock` нь `models/` шаардахгүй бөгөөд `assets/docs/*.png`, 5 MB-аас бага
`ov-m3d-demo.gif`, `assets/docs/demo_manifest.json` болон доорх attribution
хүснэгтийг автоматаар шинэчилнэ. Бодит горимд эхлээд:

```bash
.venv-export/bin/python -m src.models.export_openvino
```

Гадаах sample зураг, бичлэгт объектын хүрээг дүрслэлийн зориулалтаар харуулна. Доторх demo зураг камерын калибрлалын лавлагаа болж ашиглагдахгүй.

`scripts/fetch_samples.py` нь Wikimedia-д зориулсан тодорхой
`User-Agent` илгээж, JPEG/PNG/WebP/MP4/WebM-EBML magic byte-аар HTML алдааны
хуудсыг татгалзана. HTTP 206 `Range` дэмжигдвэл тасалдсан таталтыг
`.part` файлаас үргэлжлүүлнэ.

![OV-M3D demo](assets/docs/ov-m3d-demo.gif)

*`--mock` горимд загваргүй үүсгэсэн demo; бодит sample дээр `python scripts/generate_demo_media.py` ажиллуулна.*

<!-- BEGIN_SAMPLE_ATTRIBUTION -->
| ID | Төрөл | Лиценз | Зохиогч | Эх сурвалж |
|---|---|---|---|---|
| `indoor_laptop_cup` | image | CC BY 2.0 | Shixart1985 | [эх сурвалж](https://commons.wikimedia.org/wiki/File:Woman_enjoying_coffee_while_working_on_laptop_in_cozy_indoor_space_during_daytime.jpg) |
| `indoor_cup_desk` | image | CC BY 2.0 | Shixart1985 | [эх сурвалж](https://commons.wikimedia.org/wiki/File:Coffee_cup_next_to_laptop_on_wooden_table_in_cozy_indoor_workspace_during_daytime.jpg) |
| `outdoor_hk_street` | image | CC0 | DskoShieng KuaomeN | [эх сурвалж](https://commons.wikimedia.org/wiki/File:HK_SYP_Sai_Ying_Pun_Water_Street_n_Queen%27s_Road_West_buildings_July_2025_N13P_03.jpg) |
| `outdoor_capetown_street` | image | CC BY-SA 4.0 | Dietmar Rabich | [эх сурвалж](https://commons.wikimedia.org/wiki/File:Cape_Town_%28ZA%29,_Wale_Street_--_2024_--_3536.jpg) |
| `video_fair_walk` | video | CC BY 2.0 | Natalie Maynor | [эх сурвалж](https://commons.wikimedia.org/wiki/File:Neshoba_County_Fair_%28short_video%29.webm) |
| `benchmark_nyu_depth_v2` | external_dataset | Dataset-specific research terms | NYU Depth V2 | [эх сурвалж](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) |
| `benchmark_tum_rgbd` | external_dataset | Dataset-specific research terms | TUM RGB-D | [эх сурвалж](https://vision.in.tum.de/data/datasets/rgbd-dataset) |
| `benchmark_kitti` | external_dataset | Dataset-specific research terms | KITTI | [эх сурвалж](https://www.cvlibs.net/datasets/kitti/) |
<!-- END_SAMPLE_ATTRIBUTION -->

## Өгөгдөл ба баталгаажуулалт

```bash
QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python -m pytest -q
.venv-desktop/bin/python -m ruff check src tests scripts hooks
QT_QPA_PLATFORM=offscreen .venv-desktop/bin/ov-m3d-desktop --self-test
.venv-desktop/bin/ov-m3d-desktop --diagnose
.venv-desktop/bin/python scripts/check_model_parity.py --runs 10
```

2026-12-17-нд энэ машин дээр бодитоор ажиллуулсан үр дүн (Ubuntu, Python
3.12.16, OpenVINO 2026.1.0, PySide6 6.12.1, Intel Core 5 120U + iGPU):

| Шалгалт | Үр дүн |
|---|---|
| Python тест | **196 passed** (`QT_QPA_PLATFORM=offscreen`, phone RGB-only/profile/pipeline/benchmark тесттэй) |
| Ruff | clean |
| Swift `OVM3DCore` XCTest (Linux Swift 6.1.2) | **94 passed**, 0 failure |
| `ov-m3d-desktop --self-test` | ViewTransform, MainWindow, Detector (CPU), Depth OK |
| Synthetic exact fixture (Python + Swift, `tests/fixtures/metric_fixtures.json`) | X=0.4, Y=0.2, Z=2, R=2.04939 м; W=0.4, H=0.2 м; pair/ruler 1e-9/1e-12 тэнцсэн |
| Camera calibration synthetic 16 view (12 fit + 4 holdout) | Fit RMS ≤0.5 px, holdout p95 ≤1 px |
| Depth model CPU/GPU (same 1280×854 image, OpenVINO, 10 runs) | finite 100%, mean abs diff 2.33 мм, p95 5.78 мм, max 21.8 мм; CPU 519 ms / GPU 116 ms |
| Depth ONNX vs OpenVINO (same input, `.venv` onnxruntime vs `.venv-desktop`) | max abs diff 0.88 мм, mean 0.32 мм |
| Detector CPU vs GPU f32 (640 IR, 10 runs) | ижил 3 илрүүлэлт (`cup`, `phone`, `laptop`), max confidence diff 1.5e-5; CPU 230 ms / GPU 56.9 ms |
| Real webcam `/dev/video0` (HP True Vision HD, 640×480@30, 12 s live pipeline, offscreen) | 288 frame, display 28.9 FPS, source 30 FPS, drop 0, GPU detector/depth, fallback 0; линз хаалттай (mean 1.7) тул объект 0 |
| Real-model UI E2E (`assets/docs/indoor_cup_desk.png`, offscreen) | 3 объект (`cup`, `phone`, `laptop`) `ESTIMATED` + uncertainty, snapshot JSON/PNG бичигдсэн |
| `python -m build` | sdist + wheel OK |
| GitHub CI PR #3 (`50055520475`) | Ubuntu 24.04, Windows, Swift-core бүгд **pass** (196 Python + 94 Swift) |
| Frozen PyInstaller desktop | Локал Linux: **UNVERIFIED** (системийн Python 3.12 static, `libpython3.12.so.1.0` байхгүй). GitHub CI Windows job: build + `--self-test` **pass** (run `50030370725`) |

Хурдны хэмжилт (50 frame, 3 warmup, 3 repeat, `scripts/bench_pipeline.py`,
`assets/docs/indoor_cup_desk.png`; энэ ажиллуулалтын үед систем load average
~9 байсан — өөр хэрэглэгчийн training process CPU ашиглаж байв):

| Detector | Depth | Detector interval | Detector mean / p95 | Depth mean / p95 | Combined median (3 runs) |
|---|---|---:|---:|---:|---:|
| GPU f32 | GPU | 1 | 75.6 / 81.6 ms | 139.3 / 152.4 ms | 5.31 FPS (6.77, 4.97, 5.31) |
| GPU f32 | GPU | 2 | 31.7 / 74.0 ms | 110.8 / 131.5 ms | 7.35 FPS (6.32, 7.37, 7.35) |
| CPU | GPU | 1 | 294.2 / 357.7 ms | 123.1 / 136.8 ms | 3.01 FPS (3.01, 2.82, 3.53) |

Өмнөх тайлангийн 7.01 / 8.17 / 4.43 FPS нь өөр ачаалал багатай үеийн
үр дүн; GPU detector CPU-ээс хурдан гэсэн чанарын дүгнэлт хэвээр. Урт
хугацааны 30 минут, thermal, DroidCam/iPhone USB, ESP32 ToF, бодит
reference-тэй метрийн нарийвчлал (G3–G10) энэ орчинд **UNVERIFIED**;
`MANUAL_CHECKS.md`-ийн 12-р хэсэгт алхам байна.

## Бодит бичлэгээр benchmark: TUM RGB-D (2026-12-17)

### Эх сурвалж, протокол, split

- Үндсэн RGB-D sequence: **TUM RGB-D freiburg1_desk** (CC BY 4.0, Sturm et al. IROS 2012,
  640×480, RGB 613 frame, depth 595 frame, ~20.4 s) — calibration + validation.
- Final holdout: **TUM RGB-D freiburg1_desk2** (ижил лиценз, RGB 640, depth 639,
  ~21.3 s) — өөр бичлэг/өнцөг; fit, threshold, profile сонголтод ашиглаагүй.
- ARKitScenes 3DOD: **NOT_APPLICABLE** — 3DOD ангилалд `cup/phone/laptop` байхгүй,
  нийт 623.4 GB тул татаагүй (manifest-д бүртгэсэн).
- OVM3D-Det demo: зөвхөн visualization reference; reference depth/annotation
  байхгүй тул metric-д ашиглаагүй.
- Challenge: `assets/samples/video/fair_walk.webm` (CC BY 2.0, 184 frame,
  1920×1080@23.976, 7.723 s) — гадаа, өөр гэрэлтүүлэг; supported label-ийн
  annotation байхгүй тул зөвхөн decode/latency/qualitative.
- Бүртгэл: `data/benchmark/video_manifest.json`, `data/benchmark/protocol.json`
  (туршилтын өмнө түгжсэн). Archive SHA-256:
  desk `e983d6830916e66d…`, desk2 `a569e4cb453a3cd9…`.
- RGB-depth timestamp association: max Δt 0.02 s, nearest unique; frame selection
  every 5th associated pair; desk-ийн эхний 70% (82 frame) calibration, сүүлийн
  30% (36 frame, contiguous) validation; desk2-ийн 127 frame бүхэлдээ holdout.
- Reference convention: TUM 16-bit PNG / 5000 = axial Z метр, OpenNI-ээр RGB-д
  pre-registered, 0 = missing; valid reference mask `0.3 ≤ ref ≤ 5.0 м`;
  prediction valid `finite & > 0`; coverage = evaluated / reference-valid pixels.
  Model inference **зөвхөн RGB** авна; Kinect depth нь зөвхөн evaluator/calibration
  fit/visualization-д ашиглагдана.
- TUM intrinsics: fx=517.3, fy=516.5, cx=318.6, cy=255.3; distortion
  `[0.2624,-0.9531,-0.0054,0.0026,1.1633]` (pixelwise depth харьцуулалтад
  undistort хийгээгүй; depth нь raw RGB-д registered).

### Depth нарийвчлал: baseline vs final (holdout desk2, 127 frame)

Calibration fit (desk calibration 82 frame, 32,800 sampled pixel pair):
`scale a=0.66019` (validation RMSE 294.7 мм) ба `affine a=0.787514, b=-0.235202 м`
(validation RMSE 244.0 мм, MAE 183.5 мм, p95 474.8 мм, bias -3.0 мм) хоёроос
validation-д ≥5% сайжирсан **affine** сонгогдсон. `extrapolation: true`,
usable range 0.491–3.884 м; профиль ID `1bb6be846a87e2d9`, модель hash
`876febbac26e…`.

| Holdout desk2 (29,184,389 evaluated pixel, coverage 100%) | Baseline (raw) | Final (affine profile) | Өөрчлөлт |
|---|---:|---:|---:|
| Bias | +535.7 мм | -89.1 мм | |bias| 6.0× бага |
| MAE | 560.5 мм | 207.5 мм | -63% |
| RMSE | 619.4 мм | 305.3 мм | -51% |
| Median abs | 555.4 мм | 142.0 мм | -74% |
| p95 | 981.9 мм | 652.4 мм | -34% |
| Emax | 3091.6 мм | 2742.6 мм | -11% |
| Coverage | 100.0% | 100.0% | ижил (pixel drop хийгээгүй) |

Distance bin (MAE, мм; holdout):

| Reference bin | Baseline | Final | Тэмдэглэл |
|---|---:|---:|---|
| 0.3–0.5 м (n=182,979) | 564.7 | 106.5 | сайжирсан |
| 0.5–1.0 м (n=11,611,196) | 548.3 | 132.6 | сайжирсан |
| 1.0–2.0 м (n=13,346,146) | 558.1 | 201.0 | сайжирсан |
| 2.0–3.0 м (n=3,431,666) | 611.9 | 394.7 | сайжирсан |
| 3.0–5.0 м (n=612,402) | 554.7 | **748.7** | **муудсан — extrapolation** |

3–5 м-д affine профиль хэт засвар хийж байгааг holdout харуулсан; профиль
`extrapolation: true`, usable range 0.49–3.88 м гэж тэмдэглэгдсэн бөгөөд
UI нь энэ мужаас гадуурх хэмжилтийг `STALE/ESTIMATED` биш **ESTIMATED
(extrapolation)** + шалтгаантай болгож, `VALIDATED` болгохгүй. Иймд TUM
holdout дээр 3–5 м-ийн үр дүнг сайжирсан гэж тайлагнахгүй.

### Object ROI proxy (TUM-д annotation байхгүй)

- Holdout desk2: detector зөвхөн `laptop` илрүүлсэн (127 frame-д 45 box,
  9 track, 43 valid measurement). ROI distance error (model vs Kinect ROI
  median): baseline MAE 515.1 мм, p95 860.8 мм → final MAE 208.1 мм,
  p95 494.5 мм. Энэ нь detection accuracy биш, ROI-level proxy.
- Validation desk: 21 box (laptop 17, cup 3, phone 1), 20 valid; final ROI MAE
  195.5 мм. `p30` (production) vs `p50` estimator: validation 195.5 vs 187.6 мм;
  reference нь ROI median байгаа тул энэ харьцуулалт p50-д бага зэрэг тавигддаг;
  бие даасан object annotationгүй тул production default `percentile: 30`-ыг
  өөрчлөөгүй.
- TUM-д `cup/phone/laptop` annotation байхгүй тул detection precision/recall/F1,
  3D IoU/3D AP нь **NOT_APPLICABLE**; z-depth, Euclidean range, bbox median
  depth, физик хэмжээ нь тусдаа хэмжигдэхүүн хэвээр.
- Failure ажиглалт: laptop дээр overlapping 2 box/track (#26, #52) давхардаж
  харагдсан; annotationгүй тул threshold/NMS-ийг сохроор өөрчлөөгүй, regression
  fixture болгон demo frame-д хадгалсан.

### Гүйцэтгэл (бодит TUM видео, OpenVINO, 50 frame, 3 warmup, 3 repeat)

`scripts/bench_pipeline.py --video data/benchmark/video/tum_freiburg1_desk2_rgb_30fps.mp4`
(640 frame, 640×480@30fps TUM RGB-ээс үүсгэсэн local видео; load average
~6.1–7.7, өөр training process ажиллаж байсан):

| Detector | Depth | Detector interval | Detector mean / p95 | Depth mean / p95 | Combined median |
|---|---|---:|---:|---:|---:|
| GPU f32 | GPU | 1 | 65.97 / 78.66 ms | 120.71 / 133.89 ms | **6.08 FPS** (6.19, 6.08, 5.50) |
| GPU f32 | GPU | 2 | 57.48 / 80.17 ms | 121.05 / 149.62 ms | **6.13 FPS** (6.13, 5.96, 6.19) |
| CPU | GPU | 1 | 283.63 / 377.83 ms | 113.76 / 132.61 ms | **3.22 FPS** (3.38, 3.22, 2.86) |

- Depth-only holdout run (GPU): baseline p50 111.9 ms / p95 132.4 ms,
  processed 4.54 FPS; final p50 114.7 ms / p95 129.3 ms, processed 4.10 FPS
  (profile application нь latency-д бараг нөлөөгүй; ялгаа нь load noise).
- Real `MainWindow` offscreen (14.07 s, real worker thread, GPU detector +
  depth, accurate preset, final profile): 420 frame displayed, display 31.2 FPS,
  source 30 FPS, dropped 0, paired measurement 63 frame (4.48 measurement FPS),
  E2E mean 205.0 ms / p95 281.1 ms, frame age 313 ms, RSS peak 531.8 MB,
  first model loaded 0.561 s, first measurement 0.788 s, pause/resume/seek 0/step 1
  ажилласан, thread/close цэвэрлэгдсэн. Оройтсон хэмжилтүүд `STALE` +
  `depth_age_frames`-ээр тэмдэглэгдсэн. Энэ нь offscreen тест; physical display
  биш.
- Challenge `fair_walk.webm`: 184 frame бүрэн decode; GPU/GPU 3 repeat combined
  6.15 / 5.34 / 5.33 FPS (load ~7); 19 sampled frame-д `cup/phone/laptop`
  илрээгүй → detection metric NOT_APPLICABLE.

### Demo болон reproducibility

- `results/demo/ovm3d_reference_demo.mp4`: 1920×540, 10 fps, 127 frame,
  12.7 s, 11 MB; 3 panel (RGB+overlay | predicted depth | GT Kinect depth),
  OpenCV-оор 127/127 frame decode, ffprobe-ээр mpeg4 10/1 fps 12.7 s.
- `results/demo/comparison.png` (4 panel: RGB overlay, predicted, GT,
  absolute error map), `results/demo/preview.gif` (2.1 MB, 43 frame, 640 width).
- `results/benchmark/`: `baseline_metrics.json`, `final_metrics.json`,
  `per_frame.csv`, `per_object.csv`, `baseline_per_frame.csv`,
  `final_per_frame.csv`, `calibration_fit.json`, `final_profile.yaml`,
  `validation_metrics.json`, `benchmark_environment.json`,
  `video_latency_bench.json`, `ui_video_run.json`,
  `challenge_fair_walk.json`, `accuracy_vs_distance.png`,
  `latency_distribution.png`, `temporal_stability.png`, `valid_coverage.png`.
- Дэлгэрэнгүй команд: `benchmark_environment.json`-ийн `reproduce`, эсвэл:

```bash
# 1) TUM татах/задаргаа (manifest-ийн download_instructions-ийг үзнэ)
# 2) Calibration fit (desk calibration+validation; holdout хөндөхгүй)
.venv-desktop/bin/python scripts/rgbd_benchmark.py fit-profile \
  --dataset tum_freiburg1_desk --device GPU \
  --out-profile results/benchmark/final_profile.yaml \
  --out-json results/benchmark/calibration_fit.json
# 3) Baseline ба final (holdout desk2)
.venv-desktop/bin/python scripts/rgbd_benchmark.py run \
  --dataset tum_freiburg1_desk2 --split holdout --device GPU --with-detector GPU \
  --out-json results/benchmark/baseline_metrics.json \
  --out-csv results/benchmark/baseline_per_frame.csv \
  --out-objects results/benchmark/baseline_per_object.csv
.venv-desktop/bin/python scripts/rgbd_benchmark.py run \
  --dataset tum_freiburg1_desk2 --split holdout --device GPU --with-detector GPU \
  --profile results/benchmark/final_profile.yaml \
  --out-json results/benchmark/final_metrics.json \
  --out-csv results/benchmark/final_per_frame.csv \
  --out-objects results/benchmark/final_per_object.csv
# 4) График, demo, UI offscreen шалгалт
.venv-desktop/bin/python scripts/rgbd_benchmark.py plots --dir results/benchmark
.venv-desktop/bin/python scripts/make_demo.py
QT_QPA_PLATFORM=offscreen .venv-desktop/bin/python scripts/ui_video_check.py \
  --video data/benchmark/video/tum_freiburg1_desk2_rgb_30fps.mp4 \
  --profile results/benchmark/final_profile.yaml \
  --out results/benchmark/ui_video_run.json --duration 14
```

**Хязгаарлалт:** TUM Kinect depth нь reference боловч физик ruler ground truth
биш; TUM RGB-D дээрх үр дүн нь HP webcam/iPhone/ESP32-ийн физик калибровкийг
орлохгүй. Физик reference-тэй метрийн нарийвчлал **UNVERIFIED**; 3–5 м-ийн
bin дээр affine профиль муудсан; detection/tracking-ийн annotationгүй
ground truth байхгүй. `scripts/check_model_parity.py` болон туршилтын
дэлгэрэнгүйг `.agent/PLANS.md`, `.agent/REPORT.md`-ээс үзнэ.

`experiments/` хэсэг нь хуучин ground-truth цуглуулах урсгал хэвээр:

Хиймэл жишээ `results/synthetic/` дотор тэмдэглэгээтэй гурван график ба алдааны хүснэгт гаргана. Бодит туршилтад JSON агшнаа хадгалаад доорх тушаалаар файл сонгоно. Програм объектын дугаар, байрлуулалтын нэр, шугамаар хэмжсэн зай ба хэмжээг асууна. Хурдны харьцуулалтад дор хаяж 70 кадртай турших бичлэгээ `data/benchmark.mp4` нэрээр байрлуулна.

```bash
read -rp 'Хадгалсан агшны JSON файлын замыг оруулна уу. ' snapshot
python -m experiments.collect_dataset "$snapshot"
python -m experiments.benchmark_runtime --video data/benchmark.mp4
python -m experiments.evaluate_results
```

`data/measurements.csv` ба `data/benchmark.csv` хүснэгтэд бодит хэмжилт нэмэгдэнэ. Зайг метрээр, өргөн өндрийг сантиметрээр үнэлнэ. MAE (дундаж үнэмлэхүй алдаа), RMSE (дундаж квадрат алдааны язгуур), MAPE (хувиар илэрхийлсэн дундаж үнэмлэхүй алдаа) ба хурдны график `results/` дотор гарна. [Туршилтын журам](docs/04_experiment_protocol.md) · [Тайлангийн маягт](docs/experiment_report.md)

## Утасны RGB-only pipeline ба benchmark (2026-12-17)

### Гар утасны холболтын бодит төлөв (UNVERIFIED)

- `lsusb`-д Apple төхөөрөмж байхгүй, `usbmuxd` inactive, `iproxy`/`idevice_id`
  суугаагүй → iPhone USB-C tunnel **UNVERIFIED**.
- Одоогийн LAN `192.168.0.129/24`; DroidCam-ын өмнөх `192.168.0.224:4747`
  хариу өгөөгүй → Wi-Fi MJPEG live **UNVERIFIED**.
- `/dev/video0` HP True Vision HD Camera байгаа боловч линз хаалттай
  (mean ~1.7) тул объектын бодит туршилтад ашиглаагүй.
- Иймд **бодит утаснаас live frame, бодит physical reference хэмжилт,
  30 минутын run, thermal/device тест хийгдээгүй**. Доорх үр дүн нь
  утсаар бичиж авсан видео биш, харин RGB-only pipeline-ийг батлах
  **offline replay fixture** юм.

### RGB-only баталгаа

- `config/default_config.yaml`: `mode: rgb_only`, `fusion.enabled: false`,
  `serial.enabled: false`. Desktop production нь `src/ui`, `src/models`,
  `src/media`, `src/geometry`, `src/calibration` дотор ESP32/ToF/LiDAR/
  sceneDepth/AVDepthData-г огт импортлохгүй; legacy `src.app` ToF нь зөвхөн
  `fusion.enabled: true` үед л lazy ачаалагдана.
- iOS app (`OVM3DApp/Sources`): `MeasurementPipeline` нь ARKit-ийг зөвхөн
  RGB camera image + intrinsics-д ашиглаж, `depthSource = .monocular`,
  `CoreMLDepthProvider`-ийг л ачаална; `sceneDepth`, `smoothedSceneDepth`,
  `LiDARDepthProvider`, `confidenceMap`, `.lidar` код байхгүй. AVFoundation
  intrinsic matrix delivery-ийн албан ёсны `isCameraIntrinsicMatrixDeliverySupported/Enabled`
  helper (`RGBIntrinsicDelivery.swift`) нэмсэн; **VERIFY-ON-MAC** (Linux дээр
  iOS app compile хийх боломжгүй).
- `tests/test_phone_rgb_only.py` нь эдгээр source/config/contract-ыг шалгаж,
  default `src.app` ToF/SerialReader ачаалахгүйг батална.
- Ганц RGB камераас абсолют масштабыг геометрийн хувьд нэг утгатай тогтоох
  боломжгүй тул metric monocular model + validated phone/scale profile +
  uncertainty шаардана. Утсаны profile нь device_id, lens, zoom, resolution,
  orientation, mirror, transport, intrinsics, calibration_id, model hash,
  usable range-тай; аль нэг нь таарахгүй бол `ESTIMATED` + mismatch шалтгаан.

### Phone replay pipeline үр дүн (offline fixture, phone биш)

`data/phone_benchmark/video/replay_tum_desk2_127f_10fps.mp4` (TUM desk2 RGB,
CC BY 4.0, 127 frame, 640×480@10fps) + `replay_tum_desk2.yaml` fixture profile
(`calibrated: false`, `replay_fixture: true`) + TUM final scale profile-оор
`scripts/phone_rgb_pipeline.py` ажиллуулсан:

| Үзүүлэлт | Үр дүн |
|---|---|
| Frame / алдаа | 127 / 0 |
| Profile compatibility | `true` (replay fixture, calibrated биш → бүх хэмжилт `ESTIMATED`) |
| Detector p50 / p95 | 77.8 / 94.6 ms (GPU, 640 IR) |
| Depth p50 / p95 | 142.0 / 179.9 ms (GPU, 392×518) |
| E2E/frame p50 / p95 | 229.0 / 281.2 ms |
| Processed FPS | 4.01 FPS (127 frame, 31.7 s; host load average ~8.0–8.5; GPU/GPU; replay) |
| Detection | `laptop`: 34, `cup`: 1 (35 measurement, бүгд `ESTIMATED`) |
| `reference_depth_used_in_runtime` | `false` |
| `external_depth_sensor_used` | `false` |
| `phone_recorded` / `live_phone_verified` | `false` / `false` |

Uncertainty calibration (TUM desk2 replay, 127 frame, 1,829,439 sampled pixel;
offline evaluator-ийн reference depth-тэй харьцуулсан):

| Интервал | Nominal | Empirical coverage |
|---|---:|---:|
| Production ±1σ (`sqrt((relative·z)² + validation RMSE²)`) | 68.3% | **78.8%** |
| Production ±2σ | 95.4% | **94.1%** |
| Global validation RMSE ±1σ / ±2σ | 68.3% / 95.4% | 73.5% / 91.0% |
| Relative σ ±1σ / ±2σ | 68.3% / 95.4% | 42.6% / 72.4% |

Хамгийн сүүлийн баримт: `results/phone_benchmark/pixel_error_stats.json`.
Production measurement uncertainty нь validation RMSE-г абсолют загварын
алдаа болгон relative + sampling алдаатай квадрат нийлбэрээр нэгтгэсэн тул
өмнөх relative-only интервалаас илүү бодит coverage өгч байна; гэхдээ энэ
нь TUM desk2 replay дээрх offline хэмжилт бөгөөд утасны физик нарийвчлал
биш.

### Гар утсаар хийх шаардлагатай дараагийн алхмууд (physical, UNVERIFIED)

1. iPhone 15 Pro Max-ыг USB-C-ээр холбож Trust хийх эсвэл DroidCam-ыг LAN-д
   асааж, `scripts/iphone_usb.sh 4747 4747` эсвэл
   `http://<phone-ip>:4747/video`-г холбоно.
2. Утасны нэг линз (жишээ нь rear wide 1x), zoom, resolution, orientation-ыг
   тогтоож, intrinsics-ийг утасны intrinsic metadata эсвэл calibration
   wizard-аар авч `PhoneCameraProfile` YAML үүсгэнэ (schema:
   `data/phone_benchmark/profile_schema.json`; template:
   `config/phone_profile.template.yaml`).
3. `scripts/phone_reference_capture.py`-аар 0.3–3.0 м (боломжтой бол 5 м хүртэл)
   зай бүрд 30–100 fresh frame цуглуулж, calibration/validation session-уудыг
   тусдаа, final holdout-ыг өөр өдөр/гэрэлтүүлэг/өрөөнд авна. Reference
   зайг туузаар хэмжиж, reference instrument/resolution/uncertainty-г бичнэ.
4. `scripts/calibrate_scale.py`-аар phone profile-той холбоотой scale
   профайл фит хийж, `scripts/phone_rgb_pipeline.py`-аар live stream болон
   replay дээр `results/phone_benchmark/`-ийн required файлуудыг үүсгэнэ.
5. Бодит утасны бичлэгээр `results/demo/phone_rgb_only_demo.mp4`-г дахин
   үүсгэнэ; одоогийн demo нь TUM RGB replay fixture бөгөөд title/footer болон
   `pipeline_summary.json`-д `replay_fixture: true`, `phone_recorded: false`
   гэж тодорхой тэмдэглэгдсэн.

### Phone benchmark файлууд

- `data/phone_benchmark/manifest.json`, `protocol.json`, `profile_schema.json`,
  `profiles/replay_tum_desk2.yaml`, `video/replay_tum_desk2_127f_10fps.mp4`.
- `results/phone_benchmark/{baseline_metrics,final_metrics}.json`,
  `per_frame.csv`, `per_trial.csv` (physical holdout = `UNVERIFIED`),
  `per_object.csv`, `environment.json`, `pixel_error_stats.json`,
  `replay/{per_frame,per_object}.csv`, `replay/pipeline_summary.json`,
  `error_vs_distance.png`, `error_distribution.png`,
  `uncertainty_calibration.png`, `latency_fps.png`, `temporal_stability.png`.
- `results/demo/phone_rgb_only_demo.mp4` (1280×536, 10 fps, 127 frame,
  12.7 s, OpenCV-оор 127/127 decode), `phone_rgb_only_screenshot.png`,
  `phone_rgb_only_preview.gif` (1.7 MB).

## Төслийн бүтэц

| Зам | Агуулга |
|---|---|
| `config/` | Үндсэн тохиргоо, камерын дотоод үзүүлэлт |
| `docs/` | Судалгаа, математик, архитектур, туршилт, нийтлэх заавар |
| `src/app.py`, `src/cli.py` | Үндсэн програм ба монгол тусламж |
| `src/calibration/`, `src/geometry/` | Калибровк, олон цэгийн scale профайл, проекц, чанар/uncertainty, шүүлтүүр |
| `src/ui/` | PySide6 desktop, calibration wizard, scale dialog, worker, mapping |
| `scripts/calibrate_scale.py`, `scripts/capture_scale_samples.py` | Олон зайн scale CSV/профайл ба fresh кадр цуглуулалт |
| `scripts/check_model_parity.py` | CPU/GPU model IO, parity, latency |
| `src/calibration/phone_profile.py`, `config/phone_profile.template.yaml` | Утасны RGB profile schema/binding |
| `scripts/phone_rgb_pipeline.py`, `phone_reference_capture.py`, `phone_benchmark.py` | RGB-only phone live/replay, physical reference capture, benchmark artifacts |
| `data/phone_benchmark/`, `results/phone_benchmark/` | Phone manifest/protocol/profile schema, replay fixture, metrics/plots |
| `src/models/` | Хөрвүүлэлт, загварын гүйцэтгэгч, илрүүлэлт, гүн |
| `src/sensor/`, `src/viz/` | Цуваа порт, нэгтгэл, дэлгэц |
| `firmware/`, `hardware/` | Хавтангийн програм ба хэвлэх бэхэлгээ |
| `scripts/`, `requirements.txt` | Суулгалт, ажиллуулалт, хамаарлууд |
| `experiments/`, `tests/` | Өгөгдөл цуглуулах, үнэлэх, автоматаар шалгах |
| `data/`, `results/` | Оролтын хэмжилт ба туршилтын гаралт |

Төслийн кодод AGPL-3.0-only (эх кодыг нээлттэй түгээх лиценз) сонгосон. Гаднаас татах сан, жингийн ашиглах нөхцөл эх үүсвэр тус бүрдээ үйлчилнэ. [Лиценз](LICENSE) · [Судалгааны тойм](docs/01_research_overview.md) · [GitHub дээр байршуулах заавар](docs/05_github_guide.md)
