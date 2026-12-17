"""ToF (гэрлийн нисэлтийн хугацаагаар зай хэмжих) өгөгдлийг уншиж гүнийг засна."""

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.geometry.spatial_3d import Intrinsics

LOG = logging.getLogger(__name__)
MAX_LINE = 2048
SEQ_WRAP_MARGIN = 0x0000FFFF
SEQ_ROLLOVER_BELOW = 0xF0000000


@dataclass(frozen=True)
class Packet:
    sensor: str
    seq: int
    t_ms: int
    mm: tuple[int, ...]
    status: tuple[int, ...]
    received_at: float


def parse_packet(line: bytes, received_at: float) -> Packet:
    """Хувилбар, урт, бүхэл тоон талбаруудыг төхөөрөмжийн зурвастай тулгана."""
    if len(line) > MAX_LINE:
        raise ValueError("Мэдрэгчийн мөр хэт урт байна.")
    obj = json.loads(line)
    if not isinstance(obj, dict) or type(obj.get("v")) is not int or obj["v"] != 1:
        raise ValueError("Мэдрэгчийн багцын хувилбар танигдсангүй.")
    sensor = obj.get("sensor")
    if sensor not in ("VL53L1X", "VL53L5CX"):
        raise ValueError("Мэдрэгчийн нэр буруу байна.")
    count = 1 if sensor == "VL53L1X" else 64
    for field in ("seq", "t_ms"):
        if type(obj.get(field)) is not int or not 0 <= obj[field] <= 0xffffffff:
            raise ValueError("Багцын дугаар эсвэл хугацаа буруу байна.")
    for field, lower, upper in (("mm", -32768, 65535), ("status", 0, 255)):
        values = obj.get(field)
        if not isinstance(values, list) or len(values) != count:
            raise ValueError("Мэдрэгчийн бүсийн тоо буруу байна.")
        if any(type(n) is not int or not lower <= n <= upper for n in values):
            raise ValueError("Мэдрэгчийн утга зөвшөөрсөн мужаас гарлаа.")
    return Packet(sensor, obj["seq"], obj["t_ms"], tuple(obj["mm"]), tuple(obj["status"]), received_at)


class SerialReader:
    """USB Serial (цуваа холболт)-ийн сүүлийн багцуудыг тусдаа урсгалд хадгална."""

    def __init__(self, port=None, baud=921600, max_age_s=0.25):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("Багцын зөвшөөрөх нас эерэг байна.")
        self.port, self.baud, self.max_age_s = port, baud, max_age_s
        self._queue = deque(maxlen=256)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.invalid_packets = 0

    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._read, name="esp32-tof", daemon=True)
            self._thread.start()
        return self

    def _read(self):
        try:
            import serial
            from serial.tools import list_ports
        except ImportError:
            LOG.info("Цуваа холболтын сан суулгаагүй тул дан камераар ажиллана.")
            return
        try:
            port = self.port
            if not port or port == "auto":
                candidates = sorted(p.device for p in list_ports.comports()
                                    if p.vid in (0x303a, 0x10c4, 0x1a86, 0x0403))
                if len(candidates) != 1:
                    LOG.info("Мэдрэгчийн оролтыг тохиргоонд зааж болно. Дан камераар ажиллана.")
                    return
                port = candidates[0]
            with serial.Serial(port, self.baud, timeout=0.15) as stream:
                while not self._stop.is_set():
                    line = stream.read_until(b"\n", MAX_LINE + 1)
                    if not line.endswith(b"\n"):
                        continue
                    try:
                        packet = parse_packet(line, time.monotonic())
                    except (ValueError, UnicodeError, RecursionError):
                        self.invalid_packets += 1
                        continue
                    with self._lock:
                        self._queue.append(packet)
        except (OSError, ValueError, serial.SerialException):
            LOG.info("Мэдрэгчийн холболт олдсонгүй эсвэл тасарлаа. Дан камераар ажиллана.")
        finally:
            with self._lock:
                self._queue.clear()

    def latest(self, at=None) -> Packet | None:
        """Камерын кадр ирэх агшинд хамгийн ойр, зөвшөөрсөн хугацаан дахь багцыг авна."""
        at = time.monotonic() if at is None else at
        with self._lock:
            if not self._queue:
                return None
            nearest = min(reversed(self._queue), key=lambda pkt: abs(pkt.received_at - at))
        return nearest if abs(nearest.received_at - at) <= self.max_age_s else None

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None


def _robust_affine(x: np.ndarray, y: np.ndarray):
    """Huber IRLS-ээр y = a*x + b; condition ба residual RMS-ийг буцаана."""
    design = np.column_stack((x, np.ones(len(x))))
    weights = np.ones(len(x), dtype=np.float64)
    coeffs = None
    for _ in range(30):
        sw = np.sqrt(weights)
        coeffs, _, rank, singular = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
        if rank < 2:
            return None
        a, b = float(coeffs[0]), float(coeffs[1])
        residual = y - (a * x + b)
        scale = float(np.median(np.abs(residual))) * 1.4826
        if scale <= 1e-12:
            scale = max(1e-6, 0.01 * float(np.median(y)))
        delta = 1.345 * scale
        absolute = np.abs(residual)
        next_weights = np.ones_like(absolute)
        mask = absolute > delta
        next_weights[mask] = delta / absolute[mask]
        if np.max(np.abs(next_weights - weights)) < 1e-9:
            weights = next_weights
            break
        weights = next_weights
    if coeffs is None:
        return None
    a, b = float(coeffs[0]), float(coeffs[1])
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
    residual = y - (a * x + b)
    # Outlier-уудыг Huber жингээр дарахгүйгээр шууд RMS авбал нэг бүсийн алдаа
    # бүх фитийг муу мэт харуулдаг тул жинтэй RMS-ийг хадгална.
    weighted_rms = float(np.sqrt(np.sum(weights * residual ** 2) / np.sum(weights)))
    return a, b, condition, weighted_rms


class ToFFusion:
    """Зэрэгцээ оптик тэнхлэгтэй бэхэлгээнд тохируулгын сүүлийн утгыг хадгална."""

    def __init__(self, dx_m=0.0, dy_m=0.0, hfov_deg=45.0, vfov_deg=45.0,
                 rotation_deg=0, min_zones=6, min_spread_m=0.05,
                 max_age_s=2.0, min_range_m=0.02, max_range_m=4.0):
        if not 0 < hfov_deg < 180 or not 0 < vfov_deg < 180:
            raise ValueError("Мэдрэгчийн харах өнцөг буруу байна.")
        if not 2 <= min_zones <= 64 or not min_spread_m > 0:
            raise ValueError("Бүсийн тоо эсвэл гүний доод хэлбэлзэл буруу байна.")
        if not all(map(math.isfinite, (dx_m, dy_m, rotation_deg, min_spread_m))):
            raise ValueError("Бэхэлгээний тохиргоог шалгана уу.")
        if not (math.isfinite(min_range_m) and math.isfinite(max_range_m)
                and 0 < min_range_m < max_range_m):
            raise ValueError("Мэдрэгчийн хүчинтэй зайны муж буруу байна.")
        if max_age_s is not None and (not math.isfinite(max_age_s) or max_age_s <= 0):
            raise ValueError("Коэффициентийн насны хязгаар эерэг байна.")
        self.dx_m, self.dy_m = dx_m, dy_m
        # Пикселийн координатад эерэг эргэлт цагийн зүүний дагуу байна.
        theta = math.radians(rotation_deg)
        grid = (np.arange(8) + 0.5) / 4 - 1
        x, y = np.meshgrid(grid * math.tan(math.radians(hfov_deg / 2)),
                           grid * math.tan(math.radians(vfov_deg / 2)))
        self.rays_x = (x * math.cos(theta) - y * math.sin(theta)).ravel()
        self.rays_y = (x * math.sin(theta) + y * math.cos(theta)).ravel()
        self.min_zones = min_zones
        self.min_spread_m = min_spread_m
        self.max_age_s = max_age_s
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.scale, self.shift = 1.0, 0.0
        self.calibrated = False
        self.residual_rms_m = 0.0
        self.condition_number = 1.0
        self.valid_zones = 0
        self.total_zones = 0
        self.last_update_at = None
        self._last_packet = None
        self._last_seq = {}
        self.last_reject_reason = ""

    def _reject(self, reason: str) -> bool:
        self.last_reject_reason = reason
        return False

    def coefficient_age_s(self, now=None) -> float | None:
        if self.last_update_at is None:
            return None
        now = time.monotonic() if now is None else float(now)
        return max(0.0, now - self.last_update_at)

    def is_stale(self, now=None) -> bool:
        if not self.calibrated:
            return True
        if self.max_age_s is None:
            return False
        age = self.coefficient_age_s(now)
        return age is None or age > self.max_age_s

    def update(self, depth: np.ndarray, packet: Packet | None, k: Intrinsics,
               *, now=None) -> bool:
        """Хүчинтэй бүсийг ашиглаж scale/affine-г шинэчилнэ; хуучин коэффициентийг хадгална."""
        if packet is None:
            return self._reject("пакет байхгүй")
        if packet.sensor not in ("VL53L1X", "VL53L5CX"):
            return self._reject("мэдрэгчийн нэр буруу")
        identity = (packet.sensor, packet.seq, packet.t_ms)
        if identity == self._last_packet:
            return self._reject("давхардсан пакет")
        previous_seq = self._last_seq.get(packet.sensor)
        if previous_seq is not None:
            wrapped = (previous_seq >= SEQ_ROLLOVER_BELOW
                       and packet.seq <= SEQ_WRAP_MARGIN)
            if not wrapped and packet.seq <= previous_seq:
                return self._reject("хуучин эсвэл дараалал алдсан seq")
        single = packet.sensor == "VL53L1X"
        if single:
            if packet.status[0] != 0:
                return self._reject("VL53L1X status хүчингүй")
            valid_zone = np.array([True])
        else:
            status = np.asarray(packet.status)
            valid_zone = status == 0
        target_all = np.asarray(packet.mm, dtype=float) / 1000
        in_range = ((target_all >= self.min_range_m) & (target_all <= self.max_range_m)
                    & np.isfinite(target_all))
        valid_zone = valid_zone & in_range
        valid_count = int(np.sum(valid_zone))
        self.total_zones = len(packet.mm)
        if single:
            if valid_count != 1:
                return self._reject("VL53L1X зай хүчинтэй мужаас гадуур")
        elif valid_count < self.min_zones:
            return self._reject(f"хүчинтэй бүс хүрэлцэхгүй ({valid_count} < {self.min_zones})")
        # Олон бүсийн мэдрэгчийн дотоод програм тэнхлэгт буулгасан гүнийг өгдөг.
        rx, ry = (0.0, 0.0) if single else (self.rays_x, self.rays_y)
        target = target_all[valid_zone]
        if single:
            rx, ry = 0.0, 0.0
        else:
            rx, ry = rx[valid_zone], ry[valid_zone]
        u = np.rint(k.cx + k.fx * (rx + self.dx_m / target)).astype(int)
        v = np.rint(k.cy + k.fy * (ry + self.dy_m / target)).astype(int)
        height, width = depth.shape
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        ai = depth[v[inside], u[inside]]
        target = target[inside]
        finite = np.isfinite(ai) & (ai > 0)
        ai, target = ai[finite].astype(np.float64), target[finite]
        if single:
            if not ai.size:
                return self._reject("ROI-д хүчинтэй гүн алга")
            scale, shift, condition, residual = (
                float(target[0] / ai[0]), 0.0, 1.0, 0.0)
            used_zones = 1
        else:
            if len(ai) < self.min_zones:
                return self._reject(f"гүнтэй давхцсан бүс хүрэлцэхгүй ({len(ai)})")
            if np.ptp(ai) < self.min_spread_m or np.ptp(target) < self.min_spread_m:
                return self._reject("бүсүүдийн гүний тархалт хангалтгүй")
            fit = _robust_affine(ai, target)
            if fit is None:
                return self._reject("affine fit зэрэггүй")
            scale, shift, condition, residual = fit
            used_zones = len(ai)
        if (not math.isfinite(scale) or scale <= 0 or not math.isfinite(shift)
                or not math.isfinite(residual) or not math.isfinite(condition)):
            return self._reject("коэффициент хүчинтэй биш")
        self.scale, self.shift = float(scale), float(shift)
        self.residual_rms_m = float(residual)
        self.condition_number = float(condition)
        self.valid_zones = used_zones
        self.last_update_at = time.monotonic() if now is None else float(now)
        self.calibrated, self._last_packet = True, identity
        self._last_seq[packet.sensor] = packet.seq
        self.last_reject_reason = ""
        return True

    def apply(self, depth: np.ndarray, *, now=None, allow_stale: bool = False) -> np.ndarray:
        raw = np.asarray(depth, dtype=np.float32)
        if self.calibrated and not self.is_stale(now):
            result = raw * self.scale + self.shift
            valid = np.isfinite(result) & np.isfinite(raw) & (raw > 0) & (result > 0)
            return np.where(valid, result, np.nan)
        if allow_stale and self.calibrated:
            result = raw * self.scale + self.shift
            valid = np.isfinite(result) & np.isfinite(raw) & (raw > 0) & (result > 0)
            return np.where(valid, result, np.nan)
        # Хуучирсан эсвэл калибровкгүй коэффициент хэрэглэхгүй: raw гүнийг буцаана.
        return np.where(np.isfinite(raw) & (raw > 0), raw, np.nan).astype(np.float32)

    def reset(self):
        self.calibrated = False
        self.scale, self.shift = 1.0, 0.0
        self.last_update_at = None
        self._last_packet = None
        self._last_seq.clear()
