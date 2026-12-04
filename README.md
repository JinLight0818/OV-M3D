# OV-M3D

**Open-Vocabulary 3D Spatial Measurement (RGB + ToF Fusion)**<br>
*Монокуляр гүн болон ToF мэдрэгчийн нэгдэлд суурилсан дурын объектын 3D хэмжилт, хяналтын систем*

OpenVINO, OpenCV ба PySide6 дээр ажилладаг, Open-vocabulary объект илрүүлэлт + метрийн monocular depth + optional ToF fusion-оор локал desktop дээр 3D хэмжилт хийдэг offline-first програм.

Вебкам руу аяга, утас хоёрыг харуулж, `cup, phone` гэж оруулна. Програм биет бүрд дугаар оноож, камераас биет хүртэлх шулуун зай, харагдах өргөн ба өндөр, хоёр биетийн хоорондох орон зайн зайг харуулна. Өнгөт дүрсийг дангаар нь ашиглах эсвэл ESP32 (мэдрэгч унших микроконтроллер)-т холбосон ToF (гэрлийн нисэлтийн хугацаагаар зай хэмжих мэдрэгч)-ийн заалтаар гүнийг засах боломжтой.

Координатын эх нь камерын оптик төв. $X$ баруун, $Y$ доош, $Z$ урагш чиглэнэ. Хэмжилтийн цэг нь илэрсэн хүрээний төв цацраг дээр, харагдах гадаргуугийн төлөөлөх гүнд оршино. Налуу биет, халхлагдсан ирмэг, сул илрүүлэлтээс шалтгаалж тооцсон өргөн, өндөр нь шугамаар хэмжсэн хэмжээнээс зөрнө. Дэлгэц дээрх хайрцгийн арын ирмэг нь дүрслэлийн зориулалттай. Шалгалтын самбар зөвхөн калибровк хийхэд хэрэгтэй.

## Суулгах ба эхний ажиллуулалт

Зорилтот орчин нь Ubuntu 26.04 LTS (урт хугацааны дэмжлэгтэй систем), Intel Core 5 120U, 16 ГБ санах ой, Intel-ийн нэгдсэн графиктай зөөврийн компьютер. GNOME Wayland (цонхны орчин) дээр ажиллуулах скрипт XWayland (X11 цонх ажиллуулах давхарга)-ийг сонгодог. Командуудыг төслийн үндсээс ажиллуулна.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[desktop,dev]"
python -m src.models.export_openvino
python scripts/fetch_samples.py --category indoor_objects
ov-m3d-desktop
python -m pytest -q
```

Эсвэл Ubuntu дээр бүрэн орчин үүсгэхэд:

```bash
bash scripts/setup_ubuntu.sh
source .venv/bin/activate
python -m src.models.export_openvino
python -m src.ui.main_window
```

`pip install -e ".[desktop,dev]"` нь PySide6-Essentials, тестийн pytest-ийг нэмнэ.
`pip install -e ".[packaging]"` нь PyInstaller-ийг нэмнэ. Python 3.12-ыг зөвлөнө.
Анхны суулгалт ба жин хөрвүүлэлтэд сүлжээ шаардлагатай. Хөрвүүлэгч
YOLO-World-v2-S (текстээр нэрлэсэн биет илрүүлэгч)-ийн `yolov8s-worldv2.pt`
болон Depth Anything V2 Metric Indoor Small (дотор орчны гүнийг метрээр
таамаглах жижиг загвар)-ийг татна. Ангиллаа `config/default_config.yaml`
дотор сонгоод хөрвүүлнэ. `models/` хавтсанд тогтмол үгсийн жагсаалт, ONNX
(загвар солилцох хэлбэр), OpenVINO IR (Intel-ийн гүйцэтгэгчийн завсрын
дүрслэл)-ийн `.xml` бүтэц ба `.bin` жин гарна.
[Илрүүлэгчийн заавар](https://docs.ultralytics.com/models/yolo-world/) ·
[Метрийн гүний жин](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)

### IP camera / HTTP MJPEG / RTSP

Desktop програм дээр `Stream URL` талбарт утасны камерын урсгалыг оруулна:

```text
http://192.168.1.20:8080/video
rtsp://192.168.1.30:554/live
```

`Connect Stream` дарсны дараа OpenCV FFMPEG backend, 5 секундын open/read
timeout-оор холбогдоно. Stream дээр вебкамын калибровк хэрэглэхгүй:
`apply_undistort=False`, `apply_calibration=False`, эхний кадрын хэмжээнээс
60° FOV-оор `fx, fy, cx, cy` автоматаар тооцогдоно. Амжилттай URL нь
`QSettings`-д хадгалагдаж, дараагийн удаа талбарт бэлэн харагдана.

Linux дээр PySide6-тай нэг процесст Qt plugin мөргөлдөхөөс сэргийлж
`opencv-python`-ийн оронд `opencv-python-headless` ашигладаг.

### Desktop self-test ба packaging

```bash
# GUI/config/ViewTransform/Runtime-ийг offscreen горимд шалгах
python -m src.ui.main_window --self-test
ov-m3d-desktop --self-test

# PyInstaller one-dir (fixed-vocab, torchгүй)
python scripts/build_desktop.py --dry-run
python scripts/build_desktop.py --self-test

# Dynamic prompt fallback-тай бүрэн build (том)
python scripts/build_desktop.py --full --self-test
```

`build_desktop.py` нь `config/`, `assets/docs/`, локал `models/`-ийг
executable-ийн хажууд хуулна; Windows/Linux дээр `os.pathsep`-ийг ашиглана.
`models/` байхгүй бол тодорхой анхааруулга өгөөд үргэлжлүүлнэ; self-test
модельгүй үед Runtime dummy inference-ийг алгасаад exit 0 буцаана.

Камер, цуваа порт эсвэл график төхөөрөмжид эрх хүрэлцэхгүй бол дараах тушаалаар хэрэглэгчээ харгалзах бүлэгт нэмээд системээс гарч дахин нэвтэрнэ. `clinfo -l` нь OpenCL (график төхөөрөмжид тооцоолол ажиллуулах орчин)-ийн төхөөрөмжийг жагсаана. Desktop UI дээр Depth төхөөрөмжийг `AUTO`, `CPU`, `GPU`-аас сонгоно; Intel iGPU/OpenCL ажиллахгүй бол OpenVINO автоматаар CPU руу шилжиж, HUD дээр бодит төхөөрөмж харагдана. [Intel-ийн тохиргоо](https://docs.openvino.ai/2024/get-started/configurations/configurations-intel-gpu.html)

```bash
sudo usermod -aG render,video,dialout "$USER"
clinfo -l
```

Бичлэг ашиглах бол desktop програмаас **Видео** товчоор нээнэ. Өмнөх бичлэгт одоо залгаатай мэдрэгчийн шинэ заалтыг холихоос сэргийлж дан камераар боловсруулна.

## Дэлгэц ба удирдлага

| Товч | Үйлдэл |
|---|---|
| `M` | Дан камер ба камер–мэдрэгчийн горимыг ээлжлүүлнэ. Хүчинтэй тааруулалт бүрдээгүй эсвэл холбоо тасарсан үед дэлгэцэд «Дан камер» харагдана. |
| `P` | Терминалд ангиллуудыг таслалаар зааглаж оруулна. Жишээ нь `cup, phone, laptop`. |
| `S` | Нэг кадрын зураг, бодит горим, объектын координат, хэмжээ, хосын зайг `data/snapshots/` дотор ижил нэртэй PNG (зураг), JSON (бүтэцтэй бичвэр) файлаар хадгална. |
| `Q` | Дүрс авалт, цуваа порт болон цонхыг хаана. |

Үндсэн дүрсэн дээрх хоёр объектын төв 0.30 м-ээс ойртоход тэдгээрийн холбоос улаан болно. Баруун дээд талд Inferno (гүнийг ялгах өнгөний хуваарь), доод талд BEV (дээрээс харсан зураг), харах өнцөг, гүний төхөөрөмж, боловсруулалтын хурд харагдана.

## Тооцооллын урсгал

1. Гажилт зассан нэг кадрыг илрүүлэгч ба гүний загварт зэрэг өгнө. Суурь тохиргоонд илрүүлэгч CPU дээр, гүн Intel GPU дээр ажиллана. Жинг FP16 (16 битийн хөвөгч таслал)-аар шахаж хадгална.
2. Илрүүлэгчийн тогтмол үгсийг дахин кодлох шаардлагагүй. Шинэ үг өгөхөд `dynamic_fallback: true` сонголтоор PyTorch CPU руу шилжиж, идэвхтэй үгсийн векторыг санах ойд барина. `backend: pytorch` нь шууд энэ горимыг сонгоно. `onnx` ба `openvino` нь хөрвүүлсэн үгсийг ашиглана. ByteTrack (объектыг кадр дамнуулан дугаарлах арга) хүрээ ба дугаарыг буцаана.
3. `depth_every_n_frames: 2` үед гүнийг хоёр кадр тутамд шинэчилнэ. Хурдан хөдөлгөөн хэмжихэд 1 гэж тохируулна. Гүний утгыг хүрээний төвийн өргөн, өндрийн 38 хувиас 30-р хувийн эрэмбээр сонгоно. Параметрийг 50 болговол медиан хэрэглэнэ.
4. Мэдрэгчийн шинэ багцыг тухайн кадртай тулгана. Нэг бүсээр масштаб, 64 бүсээр масштаб ба шилжилтийг олно. Параллакс (хоёр линзний байрлалын зөрүү) болон хавтангийн эргэлтийг тооцно. Хүчингүй багц ирэхэд сүүлчийн тохируулгыг хадгална.
5. 3D (гурван хэмжээст) координат болон харагдах хэмжээг олж, дугаар бүрд EMA (экспоненциал жинтэй дундаж) эсвэл Kalman Filter (төлөвийн эргэлзээг тооцох шүүлтүүр) хэрэглэнэ. Агшинд хадгалсан зайг шүүсэн координатаас тооцдог. [Урсгалын зураг ба багцын бүтэц](docs/03_system_architecture.md) · [Математик үндэслэл](docs/02_methodology_math.md)

## Камер ба фокус

9×6 **дотоод булантай** буюу 10×7 нүдтэй хавтгай самбар ашиглана. Нэг нүдний талыг миллиметрээр хэмжинэ. Доорх жишээнд 25 мм-ийг ашиглав. Самбарыг дүрсний төв, булан, ойр ба хол зайд, зүүн баруун болон дээш доош өөр өөр налуутай харуулж, байрлал бүрд зай авах товч дарна. Дор хаяж найман байрлал авна. `Q` дарахад үр дүн `config/camera_intrinsics.yaml` файлд бичигдэнэ.

```bash
QT_QPA_PLATFORM=xcb python -m src.calibration.camera_calibrate --camera 0 --square-mm 25
```

Зургаас тооцоход `--images 'data/calibration/*.png'` сонголт өгнө. Анхны файл 640×480 дүрсний ойролцоолол тул өөрийн камерын утгаар солих хүртэл хэмжээг урьдчилсан гэж үзнэ. Бичлэгийн үед калибровктой ижил харах өнцөг, фокус, тайралтыг хадгална. `train_focal_px` нь `focal_reference_width` өргөнд дүйцэх жишиг фокус. Утга тогтоогоогүй бол `null` хэвээр үлдээнэ. Фокусыг үнэлгээний сорьцоос тусдаа мэдэгдэж буй зайгаар тааруулна.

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
python -m src.models.export_openvino
```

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

Хиймэл жишээ `results/synthetic/` дотор тэмдэглэгээтэй гурван график ба алдааны хүснэгт гаргана. Бодит туршилтад `S` товчоор агшин авч, доорх тушаалаар файл сонгоно. Програм объектын дугаар, байрлуулалтын нэр, шугамаар хэмжсэн зай ба хэмжээг асууна. Хурдны харьцуулалтад дор хаяж 70 кадртай турших бичлэгээ `data/benchmark.mp4` нэрээр байрлуулна.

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
