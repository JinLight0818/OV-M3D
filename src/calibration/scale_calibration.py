"""Олон зайн хэмжилтээр гүний scale/affine профайл тохируулж, holdout-оор шалгана."""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from json import dumps
from math import isfinite, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

PROFILE_VERSION = 1
MIN_TRAIN = 3
MIN_VALIDATION = 3
VALIDATION_IMPROVEMENT = 0.05
MAX_AFFINE_CONDITION = 1e6


@dataclass(frozen=True)
class ScaleObservation:
    """Нэг fresh frame буюу нэг зайны түүврийн (raw, reference) хос."""

    raw_m: float
    reference_m: float
    weight: float = 1.0
    reference_uncertainty_m: float = 0.0
    label: str = ""
    split: str = "train"

    def __post_init__(self):
        values = (self.raw_m, self.reference_m, self.weight, self.reference_uncertainty_m)
        if not all(isinstance(value, (int, float)) and isfinite(value) for value in values):
            raise ValueError("Калибровкын ажиглалтын тоо төгсгөлөг байна.")
        if self.raw_m <= 0 or self.reference_m <= 0:
            raise ValueError("Raw болон reference зай эерэг байна.")
        if self.weight <= 0 or self.reference_uncertainty_m < 0:
            raise ValueError("Жин эерэг, reference тодорхойгүй байдал сөрөг бус байна.")
        if self.split not in ("train", "validation"):
            raise ValueError("Ажиглалтын split нь train эсвэл validation байна.")


@dataclass(frozen=True)
class FitResult:
    model: str
    method: str
    a: float
    b: float
    condition_number: float
    train_count: int
    residual_rms_m: float
    residual_mae_m: float
    residual_max_m: float
    residual_max_relative_pct: float

    def predict(self, raw_m: float) -> float:
        return self.a * float(raw_m) + self.b


@dataclass(frozen=True)
class ValidationMetrics:
    count: int
    bias_m: float
    mae_m: float
    rmse_m: float
    median_abs_m: float
    p95_abs_m: float
    max_abs_m: float
    max_relative_pct: float
    coverage: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ScaleCalibrationResult:
    fit: FitResult
    validation: ValidationMetrics
    candidates: dict
    extrapolation: bool
    usable_range_m: tuple[float, float]
    validated: bool
    reason: str


@dataclass(frozen=True)
class ScaleProfile:
    profile_version: int
    calibration_id: str
    created_at_utc: str
    source: str
    lens: str
    resolution: str
    model_id: str
    model_hash: str
    method: str
    model: str
    scale: float
    shift_m: float
    condition_number: float
    train_count: int
    validation_count: int
    train_residual_rms_m: float
    validation: dict
    usable_range_m: tuple[float, float]
    extrapolation: bool
    reference_uncertainty_m: float
    validated: bool
    reason: str
    metadata: dict = field(default_factory=dict)

    def predict(self, raw_m):
        return np.asarray(raw_m, dtype=np.float64) * self.scale + self.shift_m

    def apply(self, raw_depth):
        """Raw depth-д профайлыг хэрэглэж, сөрөг/NaN утгыг NaN болгоно."""
        raw = np.asarray(raw_depth, dtype=np.float64)
        corrected = raw * self.scale + self.shift_m
        valid = np.isfinite(corrected) & np.isfinite(raw) & (raw > 0) & (corrected > 0)
        return np.where(valid, corrected, np.nan).astype(np.float32)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["usable_range_m"] = [float(self.usable_range_m[0]), float(self.usable_range_m[1])]
        return data

    @classmethod
    def from_dict(cls, data) -> "ScaleProfile":
        if not isinstance(data, dict):
            raise ValueError("Профайлын өгөгдөл толь бичиг байна.")
        if data.get("profile_version") != PROFILE_VERSION:
            raise ValueError("Профайлын хувилбар танигдсангүй.")
        try:
            scale = float(data["scale"])
            shift = float(data["shift_m"])
            usable = tuple(float(value) for value in data["usable_range_m"])
            validation = dict(data["validation"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Профайлын заавал байх талбар дутуу эсвэл буруу байна.") from None
        if len(usable) != 2 or not (isfinite(scale) and scale > 0 and isfinite(shift)):
            raise ValueError("Профайлын scale эерэг, shift төгсгөлөг байна.")
        if not all(isfinite(value) for value in usable):
            raise ValueError("Профайлын хүчинтэй муж төгсгөлөг байна.")
        return cls(
            profile_version=PROFILE_VERSION,
            calibration_id=str(data.get("calibration_id", "")),
            created_at_utc=str(data.get("created_at_utc", "")),
            source=str(data.get("source", "")),
            lens=str(data.get("lens", "")),
            resolution=str(data.get("resolution", "")),
            model_id=str(data.get("model_id", "")),
            model_hash=str(data.get("model_hash", "")),
            method=str(data.get("method", "")),
            model=str(data.get("model", "scale")),
            scale=scale,
            shift_m=shift,
            condition_number=float(data.get("condition_number", 1.0)),
            train_count=int(data.get("train_count", 0)),
            validation_count=int(data.get("validation_count", 0)),
            train_residual_rms_m=float(data.get("train_residual_rms_m", 0.0)),
            validation=validation,
            usable_range_m=(usable[0], usable[1]),
            extrapolation=bool(data.get("extrapolation", False)),
            reference_uncertainty_m=float(data.get("reference_uncertainty_m", 0.0)),
            validated=bool(data.get("validated", False)),
            reason=str(data.get("reason", "")),
            metadata=dict(data.get("metadata", {}) or {}),
        )


def _split_observations(observations):
    items = list(observations)
    for item in items:
        if not isinstance(item, ScaleObservation):
            raise ValueError("Бүх ажиглалт ScaleObservation байна.")
    train = [item for item in items if item.split == "train"]
    validation = [item for item in items if item.split == "validation"]
    if len(train) < MIN_TRAIN:
        raise ValueError(f"Калибровк хийхэд дор хаяж {MIN_TRAIN} train ажиглалт хэрэгтэй.")
    if len(validation) < MIN_VALIDATION:
        raise ValueError(
            f"Бие даасан validation-д дор хаяж {MIN_VALIDATION} ажиглалт хэрэгтэй.")
    return train, validation


def _base_weights(observations) -> np.ndarray:
    weights = []
    for item in observations:
        sigma2 = item.reference_uncertainty_m ** 2
        weights.append(item.weight / sigma2 if sigma2 > 0 else item.weight)
    weights = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Ажиглалтын жин эерэг төгсгөлөг байна.")
    return weights / np.mean(weights)


def _solve(raw, reference, weights, affine: bool):
    x = np.asarray(raw, dtype=np.float64)
    y = np.asarray(reference, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if affine:
        design = np.column_stack((x, np.ones_like(x)))
        sw = np.sqrt(w)
        coeffs, _, rank, singular = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)
        if rank < 2:
            raise ValueError("Affine fit-ийн матриц бүрэн зэрэгтэй биш байна.")
        a, b = float(coeffs[0]), float(coeffs[1])
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
    else:
        denom = float(np.sum(w * x * x))
        if denom <= 0:
            raise ValueError("Scale fit-ийн хуваагч тэг байна.")
        a = float(np.sum(w * x * y) / denom)
        b = 0.0
        condition = 1.0
    return a, b, condition


def _huber_weights(raw, reference, base, a, b, affine: bool) -> np.ndarray:
    residual = reference - (a * raw + b)
    scale = float(np.median(np.abs(residual))) * 1.4826
    if scale <= 1e-12:
        scale = max(1e-6, 0.005 * float(np.median(reference)))
    delta = 1.345 * scale
    factor = np.ones_like(residual)
    mask = np.abs(residual) > delta
    factor[mask] = delta / np.abs(residual[mask])
    return base * factor


def fit_observations(observations, *, model: str = "scale", method: str = "huber") -> FitResult:
    """Бүх өгөгдсөн ажиглалтад scale эсвэл affine-г robust байдлаар тохируулна."""
    items = list(observations)
    if not items:
        raise ValueError("Fit хийх ажиглалт хоосон байна.")
    if model not in ("scale", "affine"):
        raise ValueError("Загварын төрөл scale эсвэл affine байна.")
    if method not in ("weighted_ls", "huber", "median_ratio"):
        raise ValueError("Fit арга weighted_ls, huber эсвэл median_ratio байна.")
    raw = np.asarray([item.raw_m for item in items], dtype=np.float64)
    reference = np.asarray([item.reference_m for item in items], dtype=np.float64)
    base = _base_weights(items)
    affine = model == "affine"
    if method == "median_ratio" and not affine:
        a = float(np.median(reference / raw))
        b, condition = 0.0, 1.0
    elif method == "median_ratio":
        a, b, condition = _solve(raw, reference, base, True)
    else:
        a, b, condition = _solve(raw, reference, base, affine)
        if method == "huber":
            for _ in range(50):
                robust = _huber_weights(raw, reference, base, a, b, affine)
                next_a, next_b, condition = _solve(raw, reference, robust, affine)
                if abs(next_a - a) < 1e-12 and abs(next_b - b) < 1e-12:
                    a, b = next_a, next_b
                    break
                a, b = next_a, next_b
    if not (isfinite(a) and a > 0 and isfinite(b) and isfinite(condition)):
        raise ValueError("Фитийн коэффициент хүчинтэй биш байна.")
    residual = reference - (a * raw + b)
    absolute = np.abs(residual)
    relative = absolute / reference * 100.0
    return FitResult(
        model=model,
        method=method,
        a=float(a),
        b=float(b),
        condition_number=float(condition),
        train_count=len(items),
        residual_rms_m=float(sqrt(float(np.mean(residual ** 2)))),
        residual_mae_m=float(np.mean(absolute)),
        residual_max_m=float(np.max(absolute)),
        residual_max_relative_pct=float(np.max(relative)),
    )


def evaluate_fit(fit: FitResult, observations) -> ValidationMetrics:
    items = list(observations)
    if not items:
        raise ValueError("Validation ажиглалт хоосон байна.")
    raw = np.asarray([item.raw_m for item in items], dtype=np.float64)
    reference = np.asarray([item.reference_m for item in items], dtype=np.float64)
    predicted = fit.a * raw + fit.b
    valid = np.isfinite(predicted) & (predicted > 0)
    coverage = float(np.mean(valid))
    if not np.any(valid):
        return ValidationMetrics(len(items), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    error = predicted[valid] - reference[valid]
    absolute = np.abs(error)
    relative = absolute / reference[valid] * 100.0
    return ValidationMetrics(
        count=int(np.sum(valid)),
        bias_m=float(np.mean(error)),
        mae_m=float(np.mean(absolute)),
        rmse_m=float(sqrt(float(np.mean(error ** 2)))),
        median_abs_m=float(np.median(absolute)),
        p95_abs_m=float(np.percentile(absolute, 95)),
        max_abs_m=float(np.max(absolute)),
        max_relative_pct=float(np.max(relative)),
        coverage=coverage,
    )


def calibrate_scale(observations, *, method: str = "huber",
                    include_affine: bool = True,
                    validation_improvement: float = VALIDATION_IMPROVEMENT
                    ) -> ScaleCalibrationResult:
    """Train-д фит хийж, тусдаа validation дээр scale/affine-г харьцуулна."""
    train, validation = _split_observations(observations)
    scale_fit = fit_observations(train, model="scale", method=method)
    scale_metrics = evaluate_fit(scale_fit, validation)
    candidates = {
        "scale": {"fit": scale_fit, "validation": scale_metrics},
    }
    chosen = scale_fit
    chosen_metrics = scale_metrics
    if include_affine:
        try:
            affine_fit = fit_observations(train, model="affine", method=method)
        except ValueError:
            affine_fit = None
        if affine_fit is not None and affine_fit.condition_number <= MAX_AFFINE_CONDITION:
            affine_metrics = evaluate_fit(affine_fit, validation)
            candidates["affine"] = {"fit": affine_fit, "validation": affine_metrics}
            meaningful_gain = (
                scale_metrics.rmse_m > 1e-6
                and affine_metrics.rmse_m <= scale_metrics.rmse_m * (1.0 - validation_improvement)
            )
            if meaningful_gain:
                chosen, chosen_metrics = affine_fit, affine_metrics
    train_ref = [item.reference_m for item in train]
    usable = (min(train_ref), max(train_ref))
    extrapolation = any(
        item.reference_m < usable[0] or item.reference_m > usable[1]
        for item in validation
    )
    reason_parts = [
        f"{chosen.model} ({chosen.method}) сонгогдлоо",
        f"validation n={chosen_metrics.count}, RMSE={chosen_metrics.rmse_m * 1000:.1f} мм",
    ]
    if extrapolation:
        reason_parts.append("validation хэсэг нь train-ийн хүчинтэй мужаас гадуур (extrapolation)")
    if chosen.model == "scale" and "affine" in candidates:
        reason_parts.append("affine нь validation-д 5%-иас дээш сайжраагүй")
    return ScaleCalibrationResult(
        fit=chosen,
        validation=chosen_metrics,
        candidates=candidates,
        extrapolation=extrapolation,
        usable_range_m=usable,
        validated=chosen_metrics.coverage >= 0.95 and chosen_metrics.count >= MIN_VALIDATION,
        reason="; ".join(reason_parts),
    )


def build_profile(result: ScaleCalibrationResult, *, source: str = "", lens: str = "",
                  resolution: str = "", model_id: str = "", model_hash: str = "",
                  reference_uncertainty_m: float = 0.0,
                  metadata: dict | None = None) -> ScaleProfile:
    """Calibration үр дүнг source/model-д холбосон versioned профайл болгоно."""
    if not isfinite(reference_uncertainty_m) or reference_uncertainty_m < 0:
        raise ValueError("Reference тодорхойгүй байдал сөрөг бус байна.")
    fit = result.fit
    identity = {
        "source": source, "lens": lens, "resolution": resolution,
        "model_id": model_id, "model_hash": model_hash,
        "scale": fit.a, "shift_m": fit.b, "train_count": fit.train_count,
    }
    calibration_id = sha256(dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return ScaleProfile(
        profile_version=PROFILE_VERSION,
        calibration_id=calibration_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        source=str(source),
        lens=str(lens),
        resolution=str(resolution),
        model_id=str(model_id),
        model_hash=str(model_hash),
        method=fit.method,
        model=fit.model,
        scale=fit.a,
        shift_m=fit.b,
        condition_number=fit.condition_number,
        train_count=fit.train_count,
        validation_count=result.validation.count,
        train_residual_rms_m=fit.residual_rms_m,
        validation=result.validation.to_dict(),
        usable_range_m=result.usable_range_m,
        extrapolation=result.extrapolation,
        reference_uncertainty_m=float(reference_uncertainty_m),
        validated=bool(result.validated),
        reason=result.reason,
        metadata=dict(metadata or {}),
    )


def relative_uncertainty(profile: ScaleProfile) -> float:
    """Профайлын validation-аас харьцангуй 1σ орчмын утга гаргана (байхгүй бол 0)."""
    validation = profile.validation or {}
    rmse = float(validation.get("rmse_m", 0.0) or 0.0)
    if not isfinite(rmse) or rmse <= 0:
        return 0.0
    low, high = profile.usable_range_m
    span = (low + high) / 2 if high > low > 0 else max(high, 1e-9)
    return min(1.0, rmse / span)


def profile_compatibility(profile: ScaleProfile, *, source: str | None = None,
                          resolution: str | None = None,
                          model_hash: str | None = None) -> tuple[bool, str]:
    """Профайл тухайн source/хэмжээ/загварт хамаарах эсэхийг шалгана."""
    checks = (
        ("source", source, profile.source),
        ("resolution", resolution, profile.resolution),
        ("model_hash", model_hash, profile.model_hash),
    )
    for name, actual, expected in checks:
        if expected and actual is not None and str(actual) != str(expected):
            return False, f"{name} таарахгүй ({actual} != {expected})"
    if profile.extrapolation:
        return True, "профайл extrapolation-тэй"
    return True, "тохирно"


def save_profile(path, profile: ScaleProfile, *, backup: bool = True) -> Path:
    """Профайлыг атомикаар хадгалж, хуучин файлыг .bak болгон хадгална."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(profile.to_dict(), sort_keys=False, allow_unicode=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(payload)
        temp_path = Path(tmp.name)
    try:
        if backup and path.exists():
            backup_path = path.with_name(path.name + ".bak")
            backup_tmp = path.with_name(path.name + ".bak.tmp")
            backup_tmp.write_bytes(path.read_bytes())
            backup_tmp.replace(backup_path)
        temp_path.replace(path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def load_profile(path) -> ScaleProfile:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Профайлыг уншиж чадсангүй: {exc}") from None
    return ScaleProfile.from_dict(data)
