"""Утасны RGB камерын профайл: intrinsics, lens/zoom/orientation binding, atomic хадгалалт."""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from json import dumps
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

PROFILE_VERSION = 1
ORIENTATIONS = ("portrait", "portrait_upside_down", "landscape_left", "landscape_right")
TRANSPORTS = ("wifi_mjpeg", "usb_tunnel", "replay", "local_camera")


@dataclass(frozen=True)
class PhoneCameraProfile:
    """Нэг утасны нэг линз/zoom/хэмжээ/ориентацийн RGB profile."""

    profile_version: int
    profile_id: str
    created_at_utc: str
    device_id: str
    lens: str
    zoom: float
    resolution: tuple[int, int]
    orientation: str
    mirror: bool
    transport: str
    intrinsics: dict
    calibration_id: str
    square_mm: float | None
    validated: bool
    valid_working_range_m: tuple[float, float] | None
    model_id: str
    model_hash: str
    notes: str = ""
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["resolution"] = [int(self.resolution[0]), int(self.resolution[1])]
        data["valid_working_range_m"] = (
            None if self.valid_working_range_m is None
            else [float(self.valid_working_range_m[0]), float(self.valid_working_range_m[1])]
        )
        return data

    @classmethod
    def from_dict(cls, data) -> "PhoneCameraProfile":
        if not isinstance(data, dict):
            raise ValueError("Утасны профайл толь бичиг байна.")
        if data.get("profile_version") != PROFILE_VERSION:
            raise ValueError("Утасны профайлын хувилбар танигдсангүй.")
        try:
            resolution = tuple(int(value) for value in data["resolution"])
            intrinsics = dict(data["intrinsics"])
            zoom = float(data.get("zoom", 1.0))
        except (KeyError, TypeError, ValueError):
            raise ValueError("Утасны профайлын заавал байх талбар дутуу эсвэл буруу байна.") from None
        if len(resolution) != 2 or min(resolution) <= 0:
            raise ValueError("Утасны профайлын нягтрал эерэг хоёр тоо байна.")
        if not isfinite(zoom) or zoom <= 0:
            raise ValueError("Утасны профайлын zoom эерэг төгсгөлөг тоо байна.")
        orientation = str(data.get("orientation", "landscape_right"))
        if orientation not in ORIENTATIONS:
            raise ValueError("Утасны профайлын orientation танигдсангүй.")
        transport = str(data.get("transport", "replay"))
        if transport not in TRANSPORTS:
            raise ValueError("Утасны профайлын transport танигдсангүй.")
        working = data.get("valid_working_range_m")
        if working is not None:
            if len(working) != 2:
                raise ValueError("Хүчинтэй ажлын муж хоёр тоо байна.")
            working = (float(working[0]), float(working[1]))
            if not (isfinite(working[0]) and isfinite(working[1])
                    and 0 < working[0] <= working[1]):
                raise ValueError("Хүчинтэй ажлын муж эерэг, өсөх эрэмбэтэй байна.")
        square = data.get("square_mm")
        if square is not None:
            square = float(square)
            if not isfinite(square) or square <= 0:
                raise ValueError("Калибровкын square_mm эерэг байна.")
        return cls(
            profile_version=PROFILE_VERSION,
            profile_id=str(data.get("profile_id", "")),
            created_at_utc=str(data.get("created_at_utc", "")),
            device_id=str(data.get("device_id", "")),
            lens=str(data.get("lens", "")),
            zoom=zoom,
            resolution=(resolution[0], resolution[1]),
            orientation=orientation,
            mirror=bool(data.get("mirror", False)),
            transport=transport,
            intrinsics=intrinsics,
            calibration_id=str(data.get("calibration_id", "")),
            square_mm=square,
            validated=bool(data.get("validated", False)),
            valid_working_range_m=working,
            model_id=str(data.get("model_id", "")),
            model_hash=str(data.get("model_hash", "")),
            notes=str(data.get("notes", "")),
            provenance=dict(data.get("provenance", {}) or {}),
        )


def _canonical(payload) -> str:
    return sha256(dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def from_calibration(calibration: dict, *, device_id: str, lens: str, zoom: float = 1.0,
                     resolution=None, orientation: str = "landscape_right",
                     mirror: bool = False, transport: str = "wifi_mjpeg",
                     model_id: str = "", model_hash: str = "",
                     valid_working_range_m=None, reference_uncertainty_m: float | None = None,
                     notes: str = "", provenance: dict | None = None) -> PhoneCameraProfile:
    """Calibration YAML-аас утасны profile үүсгэж, бүх binding-ийг хэшлэнэ."""
    if not isinstance(calibration, dict):
        raise ValueError("Калибровк толь бичиг байна.")
    if not str(device_id).strip() or not str(lens).strip():
        raise ValueError("device_id болон lens хоосон байж болохгүй.")
    if orientation not in ORIENTATIONS:
        raise ValueError("orientation portrait/landscape утгын нэг байна.")
    if transport not in TRANSPORTS:
        raise ValueError("transport утга буруу байна.")
    if not isfinite(float(zoom)) or float(zoom) <= 0:
        raise ValueError("zoom эерэг тоо байна.")
    try:
        width = int(calibration["width"])
        height = int(calibration["height"])
        fx = float(calibration["fx"])
        fy = float(calibration["fy"])
        cx = float(calibration["cx"])
        cy = float(calibration["cy"])
        distortion = [float(value) for value in calibration.get("distortion", ())]
    except (KeyError, TypeError, ValueError):
        raise ValueError("Калибровкын intrinsics талбар дутуу байна.") from None
    if resolution is None:
        resolution = (width, height)
    else:
        resolution = (int(resolution[0]), int(resolution[1]))
    if resolution != (width, height):
        raise ValueError("Профайлын resolution калибровкын хэмжээтэй таарахгүй байна.")
    if not (isfinite(fx) and isfinite(fy) and isfinite(cx) and isfinite(cy)
            and fx > 0 and fy > 0 and width > 0 and height > 0):
        raise ValueError("Калибровкын intrinsics хүчинтэй биш байна.")
    if not all(isfinite(value) for value in distortion):
        raise ValueError("Калибровкын distortion хүчинтэй биш байна.")
    if reference_uncertainty_m is not None and (
            not isfinite(float(reference_uncertainty_m)) or float(reference_uncertainty_m) < 0):
        raise ValueError("Reference uncertainty сөрөг бус тоо байна.")
    intrinsics = {
        "model": str(calibration.get("model", "pinhole_radial")),
        "width": width, "height": height,
        "fx": fx, "fy": fy, "cx": cx, "cy": cy, "distortion": distortion,
        "calibrated": bool(calibration.get("calibrated", False)),
    }
    calibration_id = str(calibration.get("calibration_id") or _canonical(intrinsics)[:16])
    working = None
    if valid_working_range_m is not None:
        working = (float(valid_working_range_m[0]), float(valid_working_range_m[1]))
        if not (isfinite(working[0]) and isfinite(working[1]) and 0 < working[0] <= working[1]):
            raise ValueError("valid_working_range_m эерэг, өсөх эрэмбэтэй байна.")
    binding = {
        "device_id": str(device_id), "lens": str(lens), "zoom": float(zoom),
        "resolution": list(resolution), "orientation": orientation, "mirror": bool(mirror),
        "transport": transport, "intrinsics": intrinsics, "calibration_id": calibration_id,
        "model_id": str(model_id), "model_hash": str(model_hash),
    }
    metadata = dict(provenance or {})
    if reference_uncertainty_m is not None:
        metadata["reference_uncertainty_m"] = float(reference_uncertainty_m)
    return PhoneCameraProfile(
        profile_version=PROFILE_VERSION,
        profile_id=_canonical(binding)[:16],
        created_at_utc=datetime.now(UTC).isoformat(),
        device_id=str(device_id),
        lens=str(lens),
        zoom=float(zoom),
        resolution=resolution,
        orientation=orientation,
        mirror=bool(mirror),
        transport=transport,
        intrinsics=intrinsics,
        calibration_id=calibration_id,
        square_mm=(None if calibration.get("square_mm") is None
                   else float(calibration["square_mm"])),
        validated=bool(calibration.get("calibrated", False)),
        valid_working_range_m=working,
        model_id=str(model_id),
        model_hash=str(model_hash),
        notes=str(notes),
        provenance=metadata,
    )


def compatible(profile: PhoneCameraProfile, *, device_id=None, lens=None, zoom=None,
               resolution=None, orientation=None, mirror=None,
               model_hash=None) -> tuple[bool, str]:
    """Runtime source нь профайлын device/lens/zoom/geometry-той таарч байгааг шалгана."""
    checks = (
        ("device_id", device_id, profile.device_id),
        ("lens", lens, profile.lens),
        ("orientation", orientation, profile.orientation),
        ("mirror", mirror, profile.mirror),
        ("model_hash", model_hash, profile.model_hash),
    )
    for name, actual, expected in checks:
        if actual is None or expected in (None, ""):
            continue
        if name == "mirror":
            if bool(actual) != bool(expected):
                return False, f"{name} таарахгүй ({actual} != {expected})"
        elif str(actual) != str(expected):
            return False, f"{name} таарахгүй ({actual} != {expected})"
    if zoom is not None and abs(float(zoom) - profile.zoom) > 1e-6:
        return False, f"zoom таарахгүй ({zoom} != {profile.zoom})"
    if resolution is not None:
        actual_resolution = (int(resolution[0]), int(resolution[1]))
        if actual_resolution != profile.resolution:
            return False, f"resolution таарахгүй ({actual_resolution} != {profile.resolution})"
    return True, "тохирно"


def calibration_dict(profile: PhoneCameraProfile) -> dict:
    """resolve_intrinsics-д өгөх metadata-тай calibration толь бичиг."""
    data = dict(profile.intrinsics)
    data.update({
        "calibration_id": profile.calibration_id,
        "source_id": profile.device_id,
        "lens": profile.lens,
        "zoom": profile.zoom,
        "orientation": profile.orientation,
        "mirror": profile.mirror,
    })
    if profile.square_mm is not None:
        data["square_mm"] = profile.square_mm
    return data


def save_profile(path, profile: PhoneCameraProfile, *, backup: bool = True) -> Path:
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


def load_profile(path) -> PhoneCameraProfile:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Утасны профайлыг уншиж чадсангүй: {exc}") from None
    return PhoneCameraProfile.from_dict(data)
