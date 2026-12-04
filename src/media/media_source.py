"""Локал зураг, видео болон USB камерын нэгдсэн эх сурвалж."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, radians, tan
from pathlib import Path
import sys
import time
from typing import ClassVar

import cv2
import numpy as np

IMAGE_SUFFIXES = frozenset((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
VIDEO_SUFFIXES = frozenset((".mp4", ".avi", ".mov", ".mkv"))
ASPECT_TOLERANCE = 0.01
DEFAULT_HFOV_DEG = 60.0


class MediaError(RuntimeError):
    """Медиа файл, кодек эсвэл төхөөрөмжийн алдаа."""


class IntrinsicsError(ValueError):
    """Калибровк ба кадрын хэмжээг тохируулах боломжгүй үеийн алдаа."""


@dataclass(frozen=True)
class CameraIntrinsics:
    """Камерын пикселээр өгсөн загвар; геометрийн модулиас хамааралгүй."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    calibrated: bool = False
    distortion: tuple[float, ...] = ()
    origin: str = "fallback"

    def __post_init__(self):
        if not all(map(isfinite, (self.fx, self.fy, self.cx, self.cy))):
            raise ValueError("Камерын дотоод үзүүлэлт төгсгөлөг байна.")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Камерын фокусын урт эерэг байна.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Кадрын өргөн ба өндөр эерэг байна.")
        if len(self.distortion) not in (0, 4, 5, 8, 12, 14):
            raise ValueError("Гажилтын коэффициентийн тоо буруу байна.")
        if not all(map(isfinite, self.distortion)):
            raise ValueError("Гажилтын коэффициент төгсгөлөг байна.")
        if self.origin not in ("calibration", "fallback"):
            raise ValueError("Дотоод үзүүлэлтийн эх сурвалж буруу байна.")


@dataclass(frozen=True)
class Frame:
    """Нэг кадр; discontinuity нь tracker/гүний төлөвийг цэвэрлэх дохио."""

    bgr: np.ndarray
    index: int
    timestamp_s: float
    discontinuity: bool = False


def _fallback_intrinsics(width: int, height: int, hfov_deg: float) -> CameraIntrinsics:
    fx = width / (2 * tan(radians(hfov_deg) / 2))
    return CameraIntrinsics(fx, fx, width / 2, height / 2, width, height,
                            False, (), "fallback")


def resolve_intrinsics(calibration, width: int, height: int, *,
                       apply_calibration: bool = True,
                       hfov_deg: float = DEFAULT_HFOV_DEG,
                       allow_fallback: bool = True) -> CameraIntrinsics:
    """Калибровкиг кадрын хэмжээнд тохируулна; таарахгүй бол FOV сонгоно.

    Калибровкин aspect ratio кадртай таарвал fx, fy, cx, cy-г нэг жигд
    масштабаар (пикселийн төвийн дүрмээр) шилжүүлнэ. Гаднаас орж ирсэн
    зураг, видео эсвэл aspect зөрсөн камерт 60° хэвтээ FOV-оос fx = fy,
    cx = width / 2, cy = height / 2 гэж тооцно.
    """
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width <= 0:
        raise ValueError("Кадрын өргөн эерэг бүхэл тоо байна.")
    if isinstance(height, bool) or not isinstance(height, (int, np.integer)) or height <= 0:
        raise ValueError("Кадрын өндөр эерэг бүхэл тоо байна.")
    width, height = int(width), int(height)
    try:
        hfov_deg = float(hfov_deg)
    except (TypeError, ValueError):
        raise ValueError("Хэвтээ харах өнцөг тоо байна.") from None
    if not isfinite(hfov_deg) or not 0 < hfov_deg < 180:
        raise ValueError("Хэвтээ харах өнцөг 0-180 хооронд байна.")

    fallback = _fallback_intrinsics(width, height, hfov_deg)

    def unavailable(reason):
        if allow_fallback:
            return fallback
        raise IntrinsicsError(reason)

    if not apply_calibration or calibration is None:
        return unavailable("Калибровк идэвхгүй бөгөөд fallback хориотой.")
    if not isinstance(calibration, Mapping):
        return unavailable("Калибровкын файл уншигдахгүй байна.")
    try:
        calibrated_width = float(calibration["width"])
        calibrated_height = float(calibration["height"])
        fx = float(calibration["fx"])
        fy = float(calibration["fy"])
        cx = float(calibration["cx"])
        cy = float(calibration["cy"])
        distortion = tuple(float(value) for value in calibration.get("distortion", ()))
    except (KeyError, TypeError, ValueError):
        return unavailable("Калибровкын талбар дутуу эсвэл буруу байна.")
    if (not all(map(isfinite, (calibrated_width, calibrated_height, fx, fy, cx, cy)))
            or calibrated_width <= 0 or calibrated_height <= 0 or fx <= 0 or fy <= 0):
        return unavailable("Калибровкын утга сөрөг эсвэл төгсгөлгүй байна.")
    if not all(map(isfinite, distortion)):
        return unavailable("Калибровкын гажилт буруу байна.")
    if len(distortion) not in (0, 4, 5, 8, 12, 14):
        return unavailable("Калибровкын гажилтын коэффициентийн тоо буруу байна.")

    target_aspect = width / height
    calibrated_aspect = calibrated_width / calibrated_height
    if abs(target_aspect - calibrated_aspect) / calibrated_aspect > ASPECT_TOLERANCE:
        return unavailable("Калибровкын aspect ratio кадртай таарахгүй байна.")

    sx = width / calibrated_width
    sy = height / calibrated_height
    uniform = (sx + sy) / 2
    return CameraIntrinsics(
        fx * uniform,
        fy * uniform,
        (cx + 0.5) * sx - 0.5,
        (cy + 0.5) * sy - 0.5,
        width,
        height,
        bool(calibration.get("calibrated", False)),
        distortion,
        "calibration",
    )


def read_image(path) -> np.ndarray:
    """Зургийг EXIF эргүүлэлттэй нь 3 сувагтай BGR болгон уншина."""
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise MediaError(f"Зургийг уншиж чадсангүй. {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim != 3 or image.shape[2] not in (3, 4):
        raise MediaError(f"Зургийн сувгийн тоо буруу байна. {path}")
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(image)


class MediaSource(ABC):
    """Зураг, видео, камерын нийтлэг интерфейс."""

    kind: ClassVar[str] = "unknown"
    is_live: ClassVar[bool] = False

    def __init__(self, *, apply_undistort: bool = False,
                 apply_calibration: bool = False, calibration=None,
                 hfov_deg: float = DEFAULT_HFOV_DEG):
        self.apply_undistort = bool(apply_undistort)
        self.apply_calibration = bool(apply_calibration)
        self.calibration = calibration
        self.hfov_deg = float(hfov_deg)
        self.intrinsics: CameraIntrinsics | None = None
        self.fps: float | None = None
        self.frame_count: int | None = None
        self._opened = False
        self._current_index = -1
        self._discontinuity = True
        self._maps = None
        self._map_shape = None

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def undistort_active(self) -> bool:
        return self.apply_undistort and self._maps is not None

    def set_undistort(self, enabled: bool):
        """UI toggle; дараагийн кадрт хэрэгжинэ."""
        self.apply_undistort = bool(enabled)

    def set_calibration(self, calibration, *, apply_calibration: bool | None = None):
        """Калибровк солих; дараагийн кадрт map дахин байгуулна."""
        self.calibration = calibration
        if apply_calibration is not None:
            self.apply_calibration = bool(apply_calibration)
        self._invalidate_intrinsics()

    @abstractmethod
    def open(self):
        """Эх сурвалжийг нээх; бэлэн болмогц буцаана."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Дараагийн кадрыг буцаах; төгсгөлд None."""

    @abstractmethod
    def seek(self, index: int) -> Frame | None:
        """Кадрын дугаар руу шилжиж, discontinuity=True кадр буцаах."""

    @abstractmethod
    def release(self):
        """Камер, файл, видео бичигчийг чөлөөлөх."""

    def step(self, delta: int) -> Frame | None:
        """Одоогийн кадраас харьцангуй алхаж, discontinuity=True буцаана."""
        if isinstance(delta, bool) or not isinstance(delta, (int, np.integer)):
            raise ValueError("Алхам бүхэл тоо байна.")
        base = self._current_index if self._current_index >= 0 else 0
        return self.seek(base + int(delta))

    def _require_open(self):
        if not self._opened:
            raise MediaError("Эх сурвалж нээгдээгүй байна.")

    def _consume_discontinuity(self) -> bool:
        value = self._discontinuity
        self._discontinuity = False
        return value

    def _invalidate_intrinsics(self):
        self.intrinsics = None
        self._maps = None
        self._map_shape = None

    def _build_maps(self):
        if self.intrinsics is None or not self.intrinsics.distortion:
            return None
        k = self.intrinsics
        matrix = np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], dtype=float)
        return cv2.initUndistortRectifyMap(
            matrix, np.asarray(k.distortion, dtype=float), None, matrix,
            (k.width, k.height), cv2.CV_16SC2,
        )

    def _prepare(self, bgr, index: int, timestamp_s: float, discontinuity: bool) -> Frame:
        self._require_open()
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise MediaError("Кадр 3 сувагтай BGR байх ёстой.")
        height, width = bgr.shape[:2]
        if self.intrinsics is None or self._map_shape != (height, width):
            self.intrinsics = resolve_intrinsics(
                self.calibration, width, height,
                apply_calibration=self.apply_calibration,
                hfov_deg=self.hfov_deg,
            )
            self._map_shape = (height, width)
            self._maps = self._build_maps()
        if self.apply_undistort and self._maps is not None:
            bgr = cv2.remap(bgr, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        return Frame(np.ascontiguousarray(bgr), index, float(timestamp_s), bool(discontinuity))


class ImageSource(MediaSource):
    """Нэг зураг; эхний кадр үргэлж discontinuity=True."""

    kind = "image"

    def __init__(self, path, *, apply_undistort: bool = False,
                 apply_calibration: bool = False, calibration=None,
                 hfov_deg: float = DEFAULT_HFOV_DEG):
        super().__init__(apply_undistort=apply_undistort,
                         apply_calibration=apply_calibration,
                         calibration=calibration, hfov_deg=hfov_deg)
        self.path = Path(path)
        self._image = None
        self._served = False

    def open(self):
        if not self.path.is_file():
            raise MediaError(f"Зураг олдсонгүй. {self.path}")
        self._image = read_image(self.path)
        self.fps = None
        self.frame_count = 1
        self._served = False
        self._current_index = -1
        self._opened = True
        self._discontinuity = True
        self._invalidate_intrinsics()

    def read(self) -> Frame | None:
        self._require_open()
        if self._served:
            return None
        self._served = True
        self._current_index = 0
        return self._prepare(self._image.copy(), 0, 0.0, self._consume_discontinuity())

    def seek(self, index: int) -> Frame | None:
        self._require_open()
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise ValueError("Кадрын дугаар бүхэл тоо байна.")
        if index != 0:
            return None
        self._served = False
        self._current_index = -1
        self._discontinuity = True
        return self.read()

    def release(self):
        self._image = None
        self._served = False
        self._opened = False
        self._current_index = -1
        self._invalidate_intrinsics()


class VideoSource(MediaSource):
    """Видео файл; seek/step нь дараагийн кадр дээр discontinuity өгнө."""

    kind = "video"

    def __init__(self, path, *, apply_undistort: bool = False,
                 apply_calibration: bool = False, calibration=None,
                 hfov_deg: float = DEFAULT_HFOV_DEG):
        super().__init__(apply_undistort=apply_undistort,
                         apply_calibration=apply_calibration,
                         calibration=calibration, hfov_deg=hfov_deg)
        self.path = Path(path)
        self._capture = None
        self._position = 0

    def _open_capture(self):
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            capture.release()
            raise MediaError(f"Видеог нээж чадсангүй. {self.path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if isfinite(fps) and fps > 0 else 30.0
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        self.frame_count = int(round(count)) if isfinite(count) and count > 0 else None
        self._capture = capture

    def _reopen(self):
        if self._capture is not None:
            self._capture.release()
        self._open_capture()
        self._position = 0
        self._current_index = -1

    def open(self):
        if not self.path.is_file():
            raise MediaError(f"Видео олдсонгүй. {self.path}")
        if self._opened:
            self.release()
        self._open_capture()
        self._position = 0
        self._current_index = -1
        self._opened = True
        self._discontinuity = True
        self._invalidate_intrinsics()

    def _read_raw(self):
        ok, frame = self._capture.read()
        return frame if ok else None

    def read(self) -> Frame | None:
        self._require_open()
        if self.frame_count is not None and self._position >= self.frame_count:
            return None
        frame = self._read_raw()
        if frame is None:
            return None
        index = self._position
        self._position += 1
        self._current_index = index
        timestamp = index / self.fps if self.fps else 0.0
        return self._prepare(frame, index, timestamp, self._consume_discontinuity())

    def seek(self, index: int) -> Frame | None:
        self._require_open()
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise ValueError("Кадрын дугаар бүхэл тоо байна.")
        target = int(index)
        if target < 0 or (self.frame_count is not None and target >= self.frame_count):
            return None
        if target < self._position:
            self._reopen()
        elif target > self._position:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, target)
            actual = max(0, int(round(self._capture.get(cv2.CAP_PROP_POS_FRAMES))))
            if actual > target:
                self._reopen()
            else:
                self._position = actual
        while self._position < target:
            if self._read_raw() is None:
                return None
            self._position += 1
        self._discontinuity = True
        return self.read()

    def release(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._opened = False
        self._position = 0
        self._current_index = -1
        self._invalidate_intrinsics()


STREAM_SCHEMES = ("http://", "https://", "rtsp://", "rtsps://")


class CameraSource(MediaSource):
    """USB камер эсвэл IP camera/HTTP MJPEG/RTSP сүлжээний урсгал."""

    kind = "camera"
    is_live = True

    def __init__(self, index: int | str = 0, width: int | None = None,
                 height: int | None = None, *, apply_undistort: bool | None = None,
                 apply_calibration: bool | None = None, calibration=None,
                 hfov_deg: float = DEFAULT_HFOV_DEG):
        if isinstance(index, str):
            stream_url = index.strip()
            if not stream_url.lower().startswith(STREAM_SCHEMES):
                raise MediaError(
                    "Stream URL нь http://, https://, rtsp:// эсвэл rtsps:// байна.")
            self.is_stream = True
            self.index = stream_url
            if apply_undistort is None:
                apply_undistort = False
            if apply_calibration is None:
                apply_calibration = False
        else:
            if (isinstance(index, bool)
                    or not isinstance(index, (int, np.integer)) or index < 0):
                raise ValueError("Камерын дугаар сөрөг бус бүхэл тоо байна.")
            self.is_stream = False
            self.index = int(index)
            if apply_undistort is None:
                apply_undistort = True
            if apply_calibration is None:
                apply_calibration = True
        if width is not None and int(width) <= 0:
            raise ValueError("Камерын өргөн эерэг байна.")
        if height is not None and int(height) <= 0:
            raise ValueError("Камерын өндөр эерэг байна.")
        super().__init__(apply_undistort=bool(apply_undistort),
                         apply_calibration=bool(apply_calibration),
                         calibration=calibration, hfov_deg=hfov_deg)
        self.width = int(width) if width is not None else None
        self.height = int(height) if height is not None else None
        self._capture = None
        self._started_at = 0.0

    @staticmethod
    def _set_stream_timeouts(capture):
        for name, value in (("CAP_PROP_OPEN_TIMEOUT_MSEC", 5000),
                            ("CAP_PROP_READ_TIMEOUT_MSEC", 5000)):
            prop = getattr(cv2, name, None)
            if prop is not None:
                try:
                    capture.set(prop, value)
                except Exception:
                    pass

    def _open_stream(self):
        capture = cv2.VideoCapture()
        self._set_stream_timeouts(capture)
        try:
            opened = bool(capture.open(self.index, cv2.CAP_FFMPEG))
        except Exception:
            opened = False
        if not opened or not capture.isOpened():
            capture.release()
            raise MediaError(f"Сүлжээний камерт холбогдсонгүй: {self.index}")
        return capture

    def open(self):
        if self._opened:
            self.release()
        if self.is_stream:
            capture = self._open_stream()
        else:
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            capture = cv2.VideoCapture(self.index, backend)
            if not capture.isOpened() and backend != cv2.CAP_ANY:
                capture.release()
                capture = cv2.VideoCapture(self.index)
            if not capture.isOpened():
                capture.release()
                raise MediaError(f"Камерыг нээж чадсангүй. index={self.index}")
        if self.width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if isfinite(fps) and fps > 0 else None
        self.frame_count = None
        self._capture = capture
        self._started_at = time.monotonic()
        self._current_index = -1
        self._opened = True
        self._discontinuity = True
        self._invalidate_intrinsics()

    def read(self) -> Frame | None:
        self._require_open()
        try:
            ok, frame = self._capture.read()
        except Exception as exc:
            if self.is_stream:
                raise MediaError(f"Сүлжээний урсгал тасарлаа: {self.index}") from exc
            return None
        if not ok:
            if self.is_stream:
                raise MediaError(f"Сүлжээний урсгал хаагдлаа: {self.index}")
            return None
        self._current_index += 1
        return self._prepare(frame, self._current_index,
                             time.monotonic() - self._started_at,
                             self._consume_discontinuity())

    def seek(self, index: int) -> Frame | None:
        raise MediaError("Амьд камерт seek/step хийх боломжгүй.")

    def step(self, delta: int) -> Frame | None:
        raise MediaError("Амьд камерт seek/step хийх боломжгүй.")

    def set_resolution(self, width: int, height: int):
        """Камерын нягтралыг солих; дараагийн кадрт intrinsics дахин тооцогдоно."""
        if width <= 0 or height <= 0:
            raise ValueError("Камерын нягтрал эерэг байна.")
        self.width, self.height = int(width), int(height)
        if self._capture is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._invalidate_intrinsics()

    def release(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._opened = False
        self._current_index = -1
        self._invalidate_intrinsics()


def open_media_source(source, **kwargs):
    """int/URL/зам эх сурвалжийг тохирох MediaSource болгоно."""
    if isinstance(source, bool):
        raise MediaError("Эх сурвалж int, URL эсвэл файлын зам байна.")
    if isinstance(source, (int, np.integer)):
        return CameraSource(int(source), **kwargs)
    if isinstance(source, (str, Path)):
        text = str(source)
        if text.lower().startswith(STREAM_SCHEMES):
            return CameraSource(text, **kwargs)
        path = Path(text)
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            return ImageSource(path, **kwargs)
        if suffix in VIDEO_SUFFIXES:
            return VideoSource(path, **kwargs)
        raise MediaError(f"Дэмжигдэхгүй эх сурвалж: {source}")
    raise MediaError(f"Дэмжигдэхгүй эх сурвалж: {source}")
