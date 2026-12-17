"""Зураг, видео, USB болон сүлжээний камерын нэгдсэн эх сурвалж."""

import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite, radians, tan
from pathlib import Path
from random import uniform
from typing import ClassVar
from urllib.parse import urlsplit, urlunsplit
from zlib import crc32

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
    capture_ms: float = 0.0
    captured_at: float = field(default_factory=time.monotonic)


def _fallback_intrinsics(width: int, height: int, hfov_deg: float) -> CameraIntrinsics:
    fx = width / (2 * tan(radians(hfov_deg) / 2))
    return CameraIntrinsics(fx, fx, width / 2, height / 2, width, height,
                            False, (), "fallback")


def resolve_intrinsics(calibration, width: int, height: int, *,
                       apply_calibration: bool = True,
                       hfov_deg: float = DEFAULT_HFOV_DEG,
                       allow_fallback: bool = True,
                       source_id: str | None = None,
                       lens: str | None = None,
                       zoom: float | None = None,
                       orientation: str | None = None,
                       mirror: bool | None = None) -> CameraIntrinsics:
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

    # Profile нь source/lens/zoom/orientation/mirror-т холбогдсон бол
    # өөр тохиргоо дээр чимээгүй хэрэглэхгүй.
    for name, actual, key in (("source", source_id, "source_id"),
                              ("lens", lens, "lens"),
                              ("orientation", orientation, "orientation")):
        expected = calibration.get(key)
        if expected and actual is not None and str(expected) != str(actual):
            return unavailable(
                f"Калибровкын {name} таарахгүй ({actual} != {expected}).")
    expected_zoom = calibration.get("zoom")
    if expected_zoom is not None and zoom is not None:
        try:
            differs = abs(float(zoom) - float(expected_zoom)) > 1e-6
        except (TypeError, ValueError):
            differs = True
        if differs:
            return unavailable(
                f"Калибровкын zoom таарахгүй ({zoom} != {expected_zoom}).")
    if (calibration.get("mirror") is not None and mirror is not None
            and bool(calibration.get("mirror")) != bool(mirror)):
        return unavailable(
            f"Калибровкын mirror таарахгүй ({mirror} != {calibration.get('mirror')}).")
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
        base = max(self._current_index, 0)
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

    def _prepare(self, bgr, index: int, timestamp_s: float, discontinuity: bool,
                 *, capture_ms: float = 0.0, captured_at: float | None = None) -> Frame:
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
        return Frame(
            np.ascontiguousarray(bgr), index, float(timestamp_s), bool(discontinuity),
            float(capture_ms),
            time.monotonic() if captured_at is None else float(captured_at),
        )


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
        self.frame_count = round(count) if isfinite(count) and count > 0 else None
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
            actual = max(0, round(self._capture.get(cv2.CAP_PROP_POS_FRAMES)))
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
STREAM_OPEN_TIMEOUT_MS = 5000
STREAM_READ_TIMEOUT_MS = 2500
STREAM_RECONNECT_DELAYS = (0.5, 1.0, 2.0, 4.0, 8.0, 10.0)
STREAM_FREEZE_SECONDS = 2.0


def _split_stream_url(url: str):
    try:
        parts = urlsplit(url)
        if (url.lower().startswith(STREAM_SCHEMES) and parts.hostname
                and (parts.port is None or parts.port > 0)
                and not any(char.isspace() or ord(char) < 32 for char in url)):
            return parts
    except ValueError:
        pass
    raise MediaError("Сүлжээний камерын URL нь http(s) эсвэл rtsp(s) хаяг байна.")


def redact_stream_url(url: str) -> str:
    """Хадгалах URL-ээс нэвтрэх мэдээлэл, query болон fragment-ийг хасна."""
    try:
        parts = _split_stream_url(url)
    except MediaError:
        return ""
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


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
            _split_stream_url(stream_url)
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
        self._stream_condition = threading.Condition()
        self._stream_stop = threading.Event()
        self._stream_thread = None
        self._stream_frame = None
        self._stream_state = None

    @property
    def stream_state(self) -> str | None:
        with self._stream_condition:
            return self._stream_state

    def _stream_loop(self):
        """FFmpeg-ийн бүх дуудлагыг нэг thread дээр хийж, шинэ кадрыг дарж бичнэ."""
        capture = None
        seq = -1
        retry = 0
        frozen_fingerprint = None
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_READ_TIMEOUT_MS,
        ]
        while not self._stream_stop.is_set():
            reason = "reconnecting"
            try:
                capture = cv2.VideoCapture(self.index, cv2.CAP_FFMPEG, params)
                if capture.isOpened():
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    connected_at = last_received = last_changed = time.monotonic()
                    failures = 0
                    fingerprint = frozen_fingerprint
                    while not self._stream_stop.is_set():
                        read_started = time.monotonic()
                        ok, frame = capture.read()
                        now = time.monotonic()
                        read_ms = (now - read_started) * 1000.0
                        if self._stream_stop.is_set():
                            break
                        if not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                            failures += 1
                            if failures >= 3 or now - last_received >= STREAM_READ_TIMEOUT_MS / 1000:
                                break
                            self._stream_stop.wait(0.05)
                            continue
                        last_received = now
                        failures = 0
                        frame = np.ascontiguousarray(frame)
                        signature = (frame.shape, crc32(frame))
                        if signature != fingerprint:
                            fingerprint, last_changed = signature, now
                            frozen_fingerprint = None
                            if now - connected_at >= STREAM_FREEZE_SECONDS:
                                retry = 0
                        elif now - last_changed >= STREAM_FREEZE_SECONDS:
                            reason = "frozen"
                            frozen_fingerprint = fingerprint
                            break
                        if frozen_fingerprint is None:
                            seq += 1
                            with self._stream_condition:
                                self._stream_frame = (
                                    frame, seq, now - self._started_at, read_ms, now
                                )
                                self._stream_state = "live"
                                self.fps = float(fps) if isfinite(fps) and fps > 0 else None
                                self._stream_condition.notify_all()
            except (cv2.error, OSError):
                # Backend exceptions can contain the URL and its credentials.
                pass
            finally:
                if capture is not None:
                    capture.release()
                    capture = None
            if self._stream_stop.is_set():
                break
            with self._stream_condition:
                self._stream_state = reason
                self._stream_condition.notify_all()
            delay = STREAM_RECONNECT_DELAYS[retry]
            retry = min(retry + 1, len(STREAM_RECONNECT_DELAYS) - 1)
            self._stream_stop.wait(min(STREAM_RECONNECT_DELAYS[-1], uniform(0.9, 1.1) * delay))

    def _read_stream(self) -> Frame | None:
        with self._stream_condition:
            self._stream_condition.wait_for(
                lambda: self._stream_frame is not None or self._stream_stop.is_set(),
                timeout=0.1,
            )
            data = self._stream_frame
            self._stream_frame = None
        if data is None:
            return None
        frame, self._current_index, timestamp, capture_ms, captured_at = data
        resized = self._map_shape is not None and self._map_shape != frame.shape[:2]
        return self._prepare(
            frame, self._current_index, timestamp,
            self._consume_discontinuity() or resized,
            capture_ms=capture_ms, captured_at=captured_at,
        )

    def open(self):
        if self._opened:
            self.release()
        if self.is_stream:
            self.fps = None
            self._stream_stop.clear()
            self._stream_state = "connecting"
            self._start_frames()
            self._stream_thread = threading.Thread(target=self._stream_loop,
                                                   name="ov-m3d-stream-reader")
            self._stream_thread.start()
            return
        if sys.platform == "win32":
            backend = cv2.CAP_DSHOW
        elif sys.platform.startswith("linux"):
            backend = cv2.CAP_V4L2
        else:
            backend = cv2.CAP_ANY
        capture = cv2.VideoCapture(self.index, backend)
        if not capture.isOpened() and backend == cv2.CAP_DSHOW:
            capture.release()
            capture = cv2.VideoCapture(self.index)
        if not capture.isOpened():
            capture.release()
            raise MediaError(f"Камерыг нээж чадсангүй. index={self.index}")
        if backend == cv2.CAP_V4L2:
            # V4L2-д MJPG-г эхлээд хүсэхгүй бол ихэнх UVC камер YUYV-ээр
            # bandwidth хэтрүүлж, frame rate унадаг.
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if self.width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if isfinite(fps) and fps > 0 else None
        self._capture = capture
        self._start_frames()

    def _start_frames(self):
        self.frame_count = None
        self._started_at = time.monotonic()
        self._current_index = -1
        self._opened = True
        self._discontinuity = True
        self._invalidate_intrinsics()

    def read(self) -> Frame | None:
        self._require_open()
        if self.is_stream:
            return self._read_stream()
        try:
            ok, frame = self._capture.read()
        except Exception:
            return None
        if not ok:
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
        if self._stream_thread is not None:
            self._stream_stop.set()
            with self._stream_condition:
                self._stream_condition.notify_all()
            self._stream_thread.join()
            self._stream_thread = None
            with self._stream_condition:
                self._stream_frame = None
                self._stream_state = None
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
