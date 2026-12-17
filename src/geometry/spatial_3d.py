"""Камерын гажилт зассан дүрс ба метрээр өгөгдсөн тэнхлэгийн гүнээс хэмжээс олно."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import ceil, floor, hypot, isfinite, sqrt

import numpy as np

STATUS_VALIDATED = "VALIDATED"
STATUS_ESTIMATED = "ESTIMATED"
STATUS_STALE = "STALE"
STATUS_INVALID = "INVALID"
STATUS_UNVERIFIED = "UNVERIFIED"
MEASUREMENT_STATUSES = (
    STATUS_VALIDATED,
    STATUS_ESTIMATED,
    STATUS_STALE,
    STATUS_INVALID,
    STATUS_UNVERIFIED,
)


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole Camera Model (нүхэн камерын загвар)-ийн пикселээр өгөгдсөн тогтмолууд."""

    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if not all(map(isfinite, (self.fx, self.fy, self.cx, self.cy))) or min(self.fx, self.fy) <= 0:
            raise ValueError("Камерын фокусын урт эерэг, бүх тогтмол төгсгөлөг байна.")


@dataclass(frozen=True)
class MeasurementQuality:
    """Хэмжилтийн хүчинтэй байдал, түүврийн тархалт ба тооцоолсон uncertainty."""

    status: str
    reason: str
    valid_ratio: float
    sample_count: int
    spread_m: float
    uncertainty_m: float
    uncertainty_width_cm: float = 0.0
    uncertainty_height_cm: float = 0.0
    source: str = "monocular_depth"


@dataclass(frozen=True)
class Measurement:
    x: float
    y: float
    z: float
    distance_m: float
    width_cm: float
    height_cm: float


@dataclass(frozen=True)
class PointMeasurement:
    """Гүний зураг дээрх нэг пикселийн 3D байрлал."""

    u: float
    v: float
    x: float
    y: float
    z: float
    distance_m: float


@dataclass(frozen=True)
class PointPair:
    """Хэрэглэгчийн сонгосон A, B цэгийн 3D зай ба тэнхлэгийн зөрүү."""

    a: PointMeasurement
    b: PointMeasurement
    distance_m: float
    delta_x_m: float
    delta_y_m: float
    delta_z_m: float
    distance_uncertainty_m: float = 0.0
    status: str = STATUS_ESTIMATED
    reason: str = ""


def back_project(u: float, v: float, z: float, k: Intrinsics) -> tuple[float, float, float]:
    """Камерын төвөөс баруун, доош, урагш чиглэсэн координатыг метрээр олно."""
    return (u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z


def distance_3d(first: Measurement, second: Measurement) -> float:
    return hypot(first.x - second.x, first.y - second.y, first.z - second.z)


def _quality_status(calibrated: bool, profile_validated: bool,
                    in_range: bool = True) -> tuple[str, str]:
    if not calibrated:
        return STATUS_ESTIMATED, "Камерын калибровк хийгээгүй (fallback intrinsics)"
    if not profile_validated:
        return STATUS_ESTIMATED, "Гүний scale profile бие даасан validation-гүй"
    if not in_range:
        return STATUS_ESTIMATED, "Гүн профайлын хүчинтэй мужнаас гадуур (extrapolation)"
    return STATUS_VALIDATED, "Калибровк ба бие даасан validation хангагдсан"


def _range_contains(usable_range_m, z: float) -> bool:
    if usable_range_m is None:
        return True
    if len(usable_range_m) != 2:
        raise ValueError("Хүчинтэй муж (доод, дээд) хоёр тоо байна.")
    low, high = float(usable_range_m[0]), float(usable_range_m[1])
    if not (isfinite(low) and isfinite(high) and 0 < low <= high):
        raise ValueError("Хүчинтэй муж эерэг, өсөх эрэмбэтэй байна.")
    return low <= z <= high


def _sample_stats(region: np.ndarray, percentile: float):
    """Хүчинтэй пикселийн тоо, харьцаа, percentile ба robust тархалтыг буцаана."""
    total = int(region.size)
    if total == 0:
        return None
    valid = np.isfinite(region) & (region > 0)
    samples = region[valid]
    count = int(samples.size)
    if not count:
        return None
    z = float(np.percentile(samples, percentile))
    median = float(np.median(samples))
    mad = float(np.median(np.abs(samples - median)))
    spread = 1.4826 * mad
    # Түүврийн дундаж стандарт алдаа; MAD=0 үед 0 хэвээр (хуурамч floor нэмэхгүй).
    standard_error = spread / sqrt(count)
    return {
        "z": z,
        "count": count,
        "valid_ratio": count / total,
        "spread_m": spread,
        "standard_error_m": standard_error,
        "total": total,
    }


def _min_samples_for(total: int) -> int:
    """ROI хэмжээнээс хамаарах хамгийн бага бие даасан түүврийн тоо."""
    return max(4, min(64, ceil(0.02 * total)))


def measure_object_detailed(depth: np.ndarray, box: Sequence[float], k: Intrinsics,
                            fraction: float = 0.38, percentile: float = 30, *,
                            min_valid_ratio: float = 0.5,
                            min_samples: int | None = None,
                            calibrated: bool = False,
                            profile_validated: bool = False,
                            relative_uncertainty: float = 0.0,
                            model_uncertainty_m: float = 0.0,
                            usable_range_m=None
                            ) -> tuple[Measurement, MeasurementQuality] | None:
    """Хүрээний төв хэсгийн гүнээс хэмжээ, чанарын үзүүлэлтийг хамт олно.

    Нэг хүчинтэй пиксел эсвэл ROI-ийн талаас бага хүчинтэй хэсэг хэмжилт
    болохгүй. ``relative_uncertainty`` нь калибровкын профайлаас ирсэн
    харьцангуй (1σ) тодорхойгүй байдал; түүврийн тархалттай квадрат нийлбэрээр
    нэгтгэнэ.
    """
    if depth.ndim != 2 or not 0 < fraction <= 1 or not 0 <= percentile <= 100:
        raise ValueError("Гүний зураг, түүврийн хувь эсвэл хувийн эрэмбэ буруу байна.")
    if not 0 < min_valid_ratio <= 1:
        raise ValueError("Хүчинтэй пикселийн доод харьцаа 0-1 хооронд байна.")
    if not isfinite(relative_uncertainty) or relative_uncertainty < 0:
        raise ValueError("Харьцангуй тодорхойгүй байдал сөрөг бус төгсгөлөг тоо байна.")
    if not isfinite(model_uncertainty_m) or model_uncertainty_m < 0:
        raise ValueError("Загварын тодорхойгүй байдал сөрөг бус төгсгөлөг тоо байна.")
    if min_samples is not None and (
            isinstance(min_samples, bool) or not isinstance(min_samples, (int, np.integer))
            or min_samples < 1):
        raise ValueError("Хамгийн бага түүврийн тоо эерэг бүхэл тоо байна.")
    height, width = depth.shape
    x1, y1, x2, y2 = box
    if not all(map(isfinite, box)):
        return None
    x1, x2 = max(x1, 0), min(x2, width)
    y1, y2 = max(y1, 0), min(y2, height)
    if x2 <= x1 or y2 <= y1:
        return None
    du, dv = x2 - x1, y2 - y1
    u, v = (x1 + x2) / 2, (y1 + y2) / 2
    region = depth[floor(v - dv * fraction / 2):ceil(v + dv * fraction / 2),
                   floor(u - du * fraction / 2):ceil(u + du * fraction / 2)]
    stats = _sample_stats(region, percentile)
    if stats is None:
        return None
    required = _min_samples_for(stats["total"]) if min_samples is None else int(min_samples)
    if stats["valid_ratio"] < min_valid_ratio or stats["count"] < required:
        return None
    z = stats["z"]
    x, y, _ = back_project(u, v, z, k)
    radial = hypot(x, y, z)
    # Нийлмэл 1σ: харьцангуй profile алдаа + бие даасан validation-аас гарсан
    # абсолют загварын алдаа + түүврийн стандарт алдаа.
    sigma_z = sqrt((relative_uncertainty * z) ** 2 + model_uncertainty_m ** 2
                   + stats["standard_error_m"] ** 2)
    # Jacobian: X=(u-cx)z/fx, Y=(v-cy)z/fy, R=sqrt(X^2+Y^2+Z^2).
    jac_r = z / radial if radial > 0 else 1.0
    sigma_r = abs(jac_r) * sigma_z
    width_cm = 100 * du * z / k.fx
    height_cm = 100 * dv * z / k.fy
    in_range = _range_contains(usable_range_m, z)
    status, reason = _quality_status(calibrated, profile_validated, in_range)
    quality = MeasurementQuality(
        status=status,
        reason=reason,
        valid_ratio=float(stats["valid_ratio"]),
        sample_count=int(stats["count"]),
        spread_m=float(stats["spread_m"]),
        uncertainty_m=float(sigma_r),
        uncertainty_width_cm=float(100 * du * sigma_z / k.fx),
        uncertainty_height_cm=float(100 * dv * sigma_z / k.fy),
    )
    return Measurement(x, y, z, radial, width_cm, height_cm), quality


def measure_object(depth: np.ndarray, box: Sequence[float], k: Intrinsics,
                   fraction: float = 0.38, percentile: float = 30) -> Measurement | None:
    """Хүрээний төв хэсгийн гүнийг ашиглан урд хавтгайд харагдах хэмжээг олно."""
    result = measure_object_detailed(depth, box, k, fraction, percentile)
    return None if result is None else result[0]


def _point(value, name):
    try:
        u, v = (float(item) for item in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} цэг (u, v) хос тоо байна.") from None
    if not (isfinite(u) and isfinite(v)):
        raise ValueError(f"{name} цэгийн координат төгсгөлөг байна.")
    return u, v


def _point_depth_stats(depth: np.ndarray, u: float, v: float, radius: int = 3,
                       percentile: float = 50, min_valid: float = 0.5):
    if depth.ndim != 2:
        raise ValueError("Гүний зураг хоёр хэмжээст байна.")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("Гүн түүврийн радиус сөрөг бус бүхэл тоо байна.")
    if not 0 <= percentile <= 100:
        raise ValueError("Гүний хувийн эрэмбэ 0-100 хооронд байна.")
    if not 0 <= min_valid <= 1:
        raise ValueError("Хүчинтэй пикселийн харьцаа 0-1 хооронд байна.")
    u, v = _point((u, v), "Гүний")
    height, width = depth.shape
    x, y = round(u), round(v)
    if not (0 <= x < width and 0 <= y < height):
        return None
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    patch = depth[y0:y1, x0:x1]
    stats = _sample_stats(patch, percentile)
    if stats is None or stats["valid_ratio"] < min_valid:
        return None
    if not isfinite(stats["z"]) or stats["z"] <= 0:
        return None
    return stats


def sample_point_depth(depth: np.ndarray, u: float, v: float, radius: int = 3,
                       percentile: float = 50, min_valid: float = 0.5) -> float | None:
    """Нэг пикселийн орчмын хүчинтэй гүний медианыг метрээр буцаана."""
    stats = _point_depth_stats(depth, u, v, radius, percentile, min_valid)
    return None if stats is None else stats["z"]


def measure_points_detailed(depth: np.ndarray, first, second, k: Intrinsics, radius: int = 3,
                            percentile: float = 50, min_valid: float = 0.5, *,
                            calibrated: bool = False,
                            profile_validated: bool = False,
                            relative_uncertainty: float = 0.0,
                            model_uncertainty_m: float = 0.0,
                            usable_range_m=None) -> PointPair | None:
    """A, B цэгийн 3D зайг тодорхойгүй байдалтай нь хамт олно."""
    if not isfinite(relative_uncertainty) or relative_uncertainty < 0:
        raise ValueError("Харьцангуй тодорхойгүй байдал сөрөг бус төгсгөлөг тоо байна.")
    if not isfinite(model_uncertainty_m) or model_uncertainty_m < 0:
        raise ValueError("Загварын тодорхойгүй байдал сөрөг бус төгсгөлөг тоо байна.")
    u1, v1 = _point(first, "A")
    u2, v2 = _point(second, "B")
    s1 = _point_depth_stats(depth, u1, v1, radius, percentile, min_valid)
    s2 = _point_depth_stats(depth, u2, v2, radius, percentile, min_valid)
    if s1 is None or s2 is None:
        return None
    z1, z2 = s1["z"], s2["z"]
    x1, y1, _ = back_project(u1, v1, z1, k)
    x2, y2, _ = back_project(u2, v2, z2, k)
    a = PointMeasurement(u1, v1, x1, y1, z1, hypot(x1, y1, z1))
    b = PointMeasurement(u2, v2, x2, y2, z2, hypot(x2, y2, z2))
    dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
    distance = hypot(dx, dy, dz)
    sigma1 = sqrt((relative_uncertainty * z1) ** 2 + model_uncertainty_m ** 2
                  + s1["standard_error_m"] ** 2)
    sigma2 = sqrt((relative_uncertainty * z2) ** 2 + model_uncertainty_m ** 2
                  + s2["standard_error_m"] ** 2)
    if distance > 0:
        unit_x, unit_y, unit_z = dx / distance, dy / distance, dz / distance
        # dA/dz1 = ((u1-cx)/fx, (v1-cy)/fy, 1); dB/dz2 ижил.
        g1 = unit_x * (u1 - k.cx) / k.fx + unit_y * (v1 - k.cy) / k.fy + unit_z
        g2 = unit_x * (u2 - k.cx) / k.fx + unit_y * (v2 - k.cy) / k.fy + unit_z
        distance_sigma = hypot(g1 * sigma1, g2 * sigma2)
    else:
        distance_sigma = hypot(sigma1, sigma2)
    in_range = (_range_contains(usable_range_m, z1)
                and _range_contains(usable_range_m, z2))
    status, reason = _quality_status(calibrated, profile_validated, in_range)
    return PointPair(
        a, b, distance, dx, dy, dz,
        distance_uncertainty_m=float(distance_sigma),
        status=status, reason=reason,
    )


def measure_points(depth: np.ndarray, first, second, k: Intrinsics, radius: int = 3,
                   percentile: float = 50, min_valid: float = 0.5) -> PointPair | None:
    """A, B пикселийг гүнээр 3D цэг болгож, хоорондын зайг метрээр олно."""
    return measure_points_detailed(depth, first, second, k, radius, percentile, min_valid)


def closest_surface_distance(depth: np.ndarray, box_a: Sequence[float],
                             box_b: Sequence[float], k: Intrinsics,
                             fraction: float = 0.5, max_points: int = 2000) -> float | None:
    """Хоёр хайрцгийн харагдах 3D гадаргуугийн хамгийн ойр зай (метр)."""
    if depth.ndim != 2 or not 0 < fraction <= 1 or max_points < 1:
        raise ValueError("Гүний зураг, ROI хэсэг эсвэл цэгийн хязгаар буруу байна.")
    height, width = depth.shape
    clouds = []
    for box in (box_a, box_b):
        if len(box) != 4 or not all(map(isfinite, box)):
            return None
        x1, y1, x2, y2 = box
        x1, x2 = max(0, floor(x1)), min(width, ceil(x2))
        y1, y2 = max(0, floor(y1)), min(height, ceil(y2))
        if x2 <= x1 or y2 <= y1:
            return None
        cu, cv = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = (x2 - x1) * fraction / 2, (y2 - y1) * fraction / 2
        rx0, rx1 = max(x1, floor(cu - hw)), min(x2, ceil(cu + hw))
        ry0, ry1 = max(y1, floor(cv - hh)), min(y2, ceil(cv + hh))
        patch = depth[ry0:ry1, rx0:rx1]
        yy, xx = np.nonzero(np.isfinite(patch) & (patch > 0))
        if not xx.size:
            return None
        z = patch[yy, xx].astype(np.float64)
        u = xx.astype(np.float64) + rx0
        v = yy.astype(np.float64) + ry0
        points = np.column_stack(((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z))
        if points.shape[0] > max_points:
            step = np.linspace(0, points.shape[0] - 1, max_points).astype(int)
            points = points[step]
        clouds.append(points)
    first, second = clouds
    best = float("inf")
    for start in range(0, first.shape[0], 256):
        chunk = first[start:start + 256]
        diff = chunk[:, None, :] - second[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        local = float(np.sqrt(d2.min()))
        best = min(best, local)
    return best if isfinite(best) else None


class TrackSmoother:
    """Объект тус бүрийн координат, хэмжээг метрээр жигдрүүлж, зайг дахин олно."""

    def __init__(self, method="ema", alpha=0.35, process_noise=0.001, measurement_noise=0.02):
        if method not in ("ema", "kalman") or not 0 < alpha <= 1:
            raise ValueError("Шүүлтүүрийн арга эсвэл жин буруу байна.")
        if not isfinite(process_noise) or process_noise < 0 or not isfinite(measurement_noise) or measurement_noise <= 0:
            raise ValueError("Дуу чимээний дисперсийг шалгана уу.")
        self.method = method
        self.alpha = alpha
        self.q = process_noise
        self.r = measurement_noise
        self._states = {}

    def update(self, track_id: int, measurement: Measurement) -> Measurement:
        current = np.array([measurement.x, measurement.y, measurement.z,
                            measurement.width_cm / 100, measurement.height_cm / 100])
        variance = self.r
        if track_id in self._states:
            previous, old_variance = self._states[track_id]
            gain = self.alpha
            if self.method == "kalman":
                # Тогтмол төлөвийн загварт таван үл хамаарах тэнхлэг ижил дисперстэй.
                predicted_variance = old_variance + self.q
                gain = predicted_variance / (predicted_variance + self.r)
                variance = (1 - gain) * predicted_variance
            current = previous + gain * (current - previous)
        self._states[track_id] = (current, variance)
        x, y, z, width, height = map(float, current)
        return Measurement(x, y, z, hypot(x, y, z), width * 100, height * 100)

    def retain(self, live_ids: Iterable[int]):
        for key in self._states.keys() - set(live_ids):
            del self._states[key]

    def clear(self):
        self._states.clear()

    def reset(self):
        """Эх сурвалж солигдоход бүх мөрдөлтийн төлөвийг цэвэрлэнэ."""
        self.clear()
