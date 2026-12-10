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

ESP32 ToF нэгтгэлийг `src.app`-ийн хуучин OpenCV цонхтой горимоор ашиглана. Уг горимыг болон камераар шууд шахматын калибрлал хийхийг GUI OpenCV бүхий тусдаа орчноос ажиллуулна.

## Тооцооллын урсгал

1. Гажилт зассан нэг кадрыг илрүүлэгч ба гүний загварт зэрэг өгнө. Суурь тохиргоонд илрүүлэгч CPU дээр, гүн Intel GPU дээр ажиллана. Жинг FP16 (16 битийн хөвөгч таслал)-аар шахаж хадгална.
2. Илрүүлэгчийн тогтмол үгсийг дахин кодлох шаардлагагүй. Шинэ үгсийг desktop-д ашиглахын тулд detector-ийг дахин хөрвүүлнэ. Нэмэлт PyTorch backend болон `dynamic_fallback` нь тусдаа экспортын орчинд ажиллана. `onnx` ба `openvino` нь хөрвүүлсэн үгсийг ашиглана. ByteTrack (объектыг кадр дамнуулан дугаарлах арга) хүрээ ба дугаарыг буцаана.
3. `depth_every_n_frames: 2` үед гүнийг хоёр кадр тутамд шинэчилнэ. Хурдан хөдөлгөөн хэмжихэд 1 гэж тохируулна. Гүний утгыг хүрээний төвийн өргөн, өндрийн 38 хувиас 30-р хувийн эрэмбээр сонгоно. Параметрийг 50 болговол медиан хэрэглэнэ.
4. Мэдрэгчийн шинэ багцыг тухайн кадртай тулгана. Нэг бүсээр масштаб, 64 бүсээр масштаб ба шилжилтийг олно. Параллакс (хоёр линзний байрлалын зөрүү) болон хавтангийн эргэлтийг тооцно. Хүчингүй багц ирэхэд сүүлчийн тохируулгыг хадгална.
5. 3D (гурван хэмжээст) координат болон харагдах хэмжээг олж, дугаар бүрд EMA (экспоненциал жинтэй дундаж) эсвэл Kalman Filter (төлөвийн эргэлзээг тооцох шүүлтүүр) хэрэглэнэ. Агшинд хадгалсан зайг шүүсэн координатаас тооцдог. [Урсгалын зураг ба багцын бүтэц](docs/03_system_architecture.md) · [Математик үндэслэл](docs/02_methodology_math.md)

## Камер ба фокус

9×6 **дотоод булантай** буюу 10×7 нүдтэй хавтгай самбар ашиглана. Нэг нүдний талыг миллиметрээр хэмжинэ. Доорх жишээнд 25 мм-ийг ашиглав. Самбарыг дүрсний төв, булан, ойр ба хол зайд, зүүн баруун болон дээш доош өөр өөр налуутай харуулж, байрлал бүрд зай авах товч дарна. Дор хаяж найман байрлал авна. `Q` дарахад үр дүн `config/camera_intrinsics.yaml` файлд бичигдэнэ.

```bash
QT_QPA_PLATFORM=xcb python -m src.calibration.camera_calibrate --camera 0 --square-mm 25
```

Зургаас тооцоход `--images 'data/calibration/*.png'` сонголт өгнө. Анхны файл 640×480 дүрсний ойролцоолол тул өөрийн камерын утгаар солих хүртэл хэмжээг урьдчилсан гэж үзнэ. Бичлэгийн үед калибрлалтай ижил харах өнцөг, фокус, тайралтыг хадгална. Desktop-ийн `train_focal_px`-ийн анхны утга `null` байна. `554.26` px-ийг 640 px жишиг өргөнд ашиглах бол тусдаа хэмжилтээр туршина.

### Desktop-ийн depth scale

1. Камераа хэмжихдээ хэрэглэх нягтрал, линз, zoom-оор тохируулна. Боломжтой бол фокусыг түгжиж, цахим тогтворжуулалтыг унтраана.
2. Камерын дотоод үзүүлэлт бэлэн бол түүнийг хэрэглэнэ. Мэдэж буй хэвтээ өнцгийг **Хэвтээ харах өнцөг** талбарт оруулаад **Тохируулах** дарна.
3. Хавтгай гадаргууг кадрын төвд эгц байрлуулж, камерын линзнээс гадаргуу хүртэлх зайг хэмжинэ.
4. **Мэдэгдэж буй зайгаар калибрлах…** дээр дарж, хөлдөөсөн зураг дахь тэмдэг гадаргуу дээр байгааг шалгана. Зайг метрээр оруулаад **Хадгалах** дарна.

Програм төвийн 7×7 пикселийн медиан гүнээр `depth_scale` тооцож, эх сурвалж болон кадрын нягтралын профайлд хадгална. Өөр нягтрал, линз эсвэл тайралт хэрэглэвэл профайлыг хэмжилтээр дахин шалгана. Тохируулсны дараа өөр хэд хэдэн зайд бодит хэмжүүртэй харьцуулна.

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
python -m pytest -q
python -m experiments.evaluate_results --synthetic
```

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
| `src/calibration/`, `src/geometry/` | Калибровк, проекц, шүүлтүүр |
| `src/models/` | Хөрвүүлэлт, загварын гүйцэтгэгч, илрүүлэлт, гүн |
| `src/sensor/`, `src/viz/` | Цуваа порт, нэгтгэл, дэлгэц |
| `firmware/`, `hardware/` | Хавтангийн програм ба хэвлэх бэхэлгээ |
| `scripts/`, `requirements.txt` | Суулгалт, ажиллуулалт, хамаарлууд |
| `experiments/`, `tests/` | Өгөгдөл цуглуулах, үнэлэх, автоматаар шалгах |
| `data/`, `results/` | Оролтын хэмжилт ба туршилтын гаралт |

Төслийн кодод AGPL-3.0-only (эх кодыг нээлттэй түгээх лиценз) сонгосон. Гаднаас татах сан, жингийн ашиглах нөхцөл эх үүсвэр тус бүрдээ үйлчилнэ. [Лиценз](LICENSE) · [Судалгааны тойм](docs/01_research_overview.md) · [GitHub дээр байршуулах заавар](docs/05_github_guide.md)
