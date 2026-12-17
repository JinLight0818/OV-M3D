# OV-M3D

> **Desktop-ийн iPhone USB-C кабель, source preset, HUD timing, CPU/GPU
> benchmark:** [README.md-ийн Desktop хэсэг](README.md#ov-m3d-desktop-iphone-usb-c-кабелиар).
> Бүх iPhone/USB замыг physical төхөөрөмж дээр шалгах хүртэл UNVERIFIED гэж үзнэ.


**Open-Vocabulary 3D Spatial Measurement (RGB + ToF Fusion)**<br>
*Монокуляр гүн болон ToF мэдрэгчийн нэгдэлд суурилсан дурын объектын 3D хэмжилт, хяналтын систем*

OpenVINO, OpenCV ба PySide6 дээр ажилладаг, Open-vocabulary объект илрүүлэлт + метрийн monocular depth + optional ToF fusion-оор локал desktop дээр 3D хэмжилт хийдэг offline-first програм.

Вебкам руу аяга, утас хоёрыг харуулж, `cup, phone` гэж оруулна. Програм биет бүрд дугаар оноож, камераас биет хүртэлх шулуун зай, харагдах өргөн ба өндөр, хоёр биетийн хоорондох орон зайн зайг харуулна. Өнгөт дүрсийг дангаар нь ашиглах эсвэл ESP32 (мэдрэгч унших микроконтроллер)-т холбосон ToF (гэрлийн нисэлтийн хугацаагаар зай хэмжих мэдрэгч)-ийн заалтаар гүнийг засах боломжтой.

Координатын эх нь камерын оптик төв. $X$ баруун, $Y$ доош, $Z$ урагш чиглэнэ. Хэмжилтийн цэг нь илэрсэн хүрээний төв цацраг дээр, харагдах гадаргуугийн төлөөлөх гүнд оршино. Налуу биет, халхлагдсан ирмэг, сул илрүүлэлтээс шалтгаалж тооцсон өргөн, өндөр нь шугамаар хэмжсэн хэмжээнээс зөрнө. Дэлгэц дээрх хайрцгийн арын ирмэг нь дүрслэлийн зориулалттай. Шалгалтын самбар зөвхөн калибровк хийхэд хэрэгтэй.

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

### Утасны камер

`Stream URL` талбарт HTTP MJPEG эсвэл RTSP хаяг оруулаад `Connect Stream` дарна. Жишээ хаягуудыг утасны аппын тохиргооноос харна.

```text
http://192.168.1.20:8080/video
rtsp://192.168.1.30:554/live
```

Холболт тасрахад сүүлчийн сайн кадр дэлгэцэд үлдэж, апп автоматаар дахин холбогдоно. Дүрс яг ижил байдалтай 2 секундээс удаан давтагдвал хөлдсөн гэж үзнэ. Нэвтрэх мэдээлэл, URL-ийн query, fragment нь хадгалсан хаяг болон экспортын мета өгөгдөлд орохгүй. Баталгаажуулалттай урсгалын мэдээллийг холбогдохдоо дахин оруулна.

FFmpeg сонголт турших бол програмыг эхлүүлэхийн өмнө `OPENCV_FFMPEG_CAPTURE_OPTIONS='fflags;nobuffer|flags;low_delay'` өгч болно. Утсаар холбохдоо Android 12+ дээр v4l2loopback төхөөрөмж бэлдээд `scrcpy --video-source=camera --camera-size=1280x720 --v4l2-sink=/dev/video10 --no-video-playback --no-audio` ажиллуулж, desktop-д камерын индексийг 10 болгоно. [scrcpy camera](https://github.com/Genymobile/scrcpy/blob/master/doc/camera.md) · [V4L2 sink](https://github.com/Genymobile/scrcpy/blob/master/doc/v4l2.md)

### Intel GPU

Core 5 120U дээр Ubuntu 26.04-ийн `intel-opencl-icd`, `libze-intel-gpu1`, `libze1`, `ocl-icd-libopencl1` багцуудыг хэрэглэх боломжтой. Суулгахдаа `--no-install-recommends` өгнө. Өмнөх `intel-opencl-icd-legacy` багцыг зөвхөн legacy Intel төхөөрөмж ашигладаггүй машин дээр хасна. [Ubuntu Intel Compute Runtime](https://packages.ubuntu.com/source/resolute/libs/intel-compute-runtime)

```bash
sudo usermod -aG render,video "$USER"
# Системээс гараад дахин нэвтэрсний дараа
clinfo -l
ov-m3d-desktop --diagnose
```

Анхны тохиргоонд detector CPU дээр, depth GPU дээр ажиллана. GPU ашиглах боломжгүй үед fallback-ийн шалтгаан log-д, ажиллаж буй төхөөрөмж HUD дээр харагдана. Дахин эхлэхэд OpenVINO өмнө хөрвүүлсэн загварын кэшийг ашиглана. [OpenVINO GPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html)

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
2. Илрүүлэгчийн тогтмол үгсийг дахин кодлох шаардлагагүй. Шинэ үгсийг desktop-д ашиглахын тулд detector-ийг дахин хөрвүүлнэ. Нэмэлт PyTorch backend болон `dynamic_fallback` нь тусдаа экспортын орчинд ажиллана. `onnx` ба `openvino` нь хөрвүүлсэн үгсийг ашиглана. ByteTrack (объектыг кадр дамнуулан дугаарлах арга) хүрээ ба дугаарыг буцаана.
3. `depth_every_n_frames: 4` үед гүнийг дөрвөн кадр тутамд шинэчилнэ; «Нарийвчлалтай хэмжих» профайлд 1 болно. Гүний утгыг хүрээний төвийн өргөн, өндрийн 38 хувиас 30-р хувийн эрэмбээр сонгоно. Параметрийг 50 болговол медиан хэрэглэнэ.
4. Detector болон depth-ийн үр дүнг **ижил frame index**-ээр хослоно; detector-ийн үр дүнг 32 кадрын хязгаарлагдмал cache-д хадгалж, depth удаан ирсэн ч тэр кадрын хослолыг олно. Хослол хоцорсон бол `STALE` ба `depth_age_frames`-ээр тэмдэглэнэ. Frame discontinuity, seek, source/prompt/model change үед cache, tracker, smoother цэвэрлэгдэнэ.
5. Мэдрэгчийн шинэ багцыг тухайн кадртай тулгана. Нэг бүсээр масштаб, 64 бүсээр Huber-robust масштаб ба шилжилтийг олно. Бүсийн `status == 0` хүчинтэй, бусад нь хүчингүй; хангалттай хүчинтэй бүс байхгүй, seq давхардсан/хуучин, эсвэл зай мужнаас гарсан багц татгалзана. Параллакс (хоёр линзний байрлалын зөрүү) болон хавтангийн эргэлтийг тооцно. Коэффициент `max_age_s` (default 2 с)-ээс хуучирвал хэрэглэхгүй.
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

## ESP32 холбох ба бэхлэх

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
| Python тест | **177 passed** (`QT_QPA_PLATFORM=offscreen`) |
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
| GitHub CI PR #1 (`50030370725`) | Ubuntu 24.04, Windows, Swift-core бүгд **pass** |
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

`experiments/` хэсэг нь хуучин ground-truth цуглуулах урсгал хэвээр:

Хиймэл жишээ `results/synthetic/` дотор тэмдэглэгээтэй гурван график ба алдааны хүснэгт гаргана. Бодит туршилтад JSON агшнаа хадгалаад доорх тушаалаар файл сонгоно. Програм объектын дугаар, байрлуулалтын нэр, шугамаар хэмжсэн зай ба хэмжээг асууна. Хурдны харьцуулалтад дор хаяж 70 кадртай турших бичлэгээ `data/benchmark.mp4` нэрээр байрлуулна.

```bash
read -rp 'Хадгалсан агшны JSON файлын замыг оруулна уу. ' snapshot
python -m experiments.collect_dataset "$snapshot"
python -m experiments.benchmark_runtime --video data/benchmark.mp4
python -m experiments.evaluate_results
```

`data/measurements.csv` ба `data/benchmark.csv` хүснэгтэд бодит хэмжилт нэмэгдэнэ. Зайг метрээр, өргөн өндрийг сантиметрээр үнэлнэ. MAE (дундаж үнэмлэхүй алдаа), RMSE (дундаж квадрат алдааны язгуур), MAPE (хувиар илэрхийлсэн дундаж үнэмлэхүй алдаа) ба хурдны график `results/` дотор гарна. [Туршилтын журам](docs/04_experiment_protocol.md) · [Тайлангийн маягт](docs/experiment_report.md)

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
| `src/models/` | Хөрвүүлэлт, загварын гүйцэтгэгч, илрүүлэлт, гүн |
| `src/sensor/`, `src/viz/` | Цуваа порт, нэгтгэл, дэлгэц |
| `firmware/`, `hardware/` | Хавтангийн програм ба хэвлэх бэхэлгээ |
| `scripts/`, `requirements.txt` | Суулгалт, ажиллуулалт, хамаарлууд |
| `experiments/`, `tests/` | Өгөгдөл цуглуулах, үнэлэх, автоматаар шалгах |
| `data/`, `results/` | Оролтын хэмжилт ба туршилтын гаралт |

Төслийн кодод AGPL-3.0-only (эх кодыг нээлттэй түгээх лиценз) сонгосон. Гаднаас татах сан, жингийн ашиглах нөхцөл эх үүсвэр тус бүрдээ үйлчилнэ. [Лиценз](LICENSE) · [Судалгааны тойм](docs/01_research_overview.md) · [GitHub дээр байршуулах заавар](docs/05_github_guide.md)
