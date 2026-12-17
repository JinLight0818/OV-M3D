"""Depth Anything V2 (нэг дүрсээс метрээр гүн таамаглах загвар)."""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .runtime import Runtime

PREPROCESSING_ID = "letterbox_center_resize_cubic_replicate_rgb_imagenet"
OUTPUT_CONVENTION = "axial_depth_estimated"


def relative_focal_scale(config, fx, width):
    """Ижил өргөнд шилжүүлсэн камер ба жишиг фокусын харьцаа."""
    train_focal = config.get("train_focal_px")
    if train_focal is None:
        return 1.0
    train_focal = float(train_focal)
    reference_width = float(config.get("focal_reference_width", 640))
    if (not np.isfinite(train_focal) or train_focal <= 0
            or not np.isfinite(reference_width) or reference_width <= 0):
        raise ValueError("Фокусын урт ба жишиг дүрсний өргөн эерэг байна.")
    if fx is None:
        return 1.0
    fx = float(fx)
    if not np.isfinite(fx) or fx <= 0 or float(width) <= 0:
        raise ValueError("Камерын фокус ба дүрсний өргөн эерэг байна.")
    return fx * reference_width / (float(width) * train_focal)


def _file_sha256(path) -> str | None:
    try:
        target = Path(path)
        if not target.is_file():
            return None
        digest = sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def model_metadata(config, input_size=None) -> dict:
    """Гүний загварын гаралтын гэрээ, preprocessing болон файлын hash-ийг бүртгэнэ."""
    height, width = input_size or input_size_from_config(config)
    backend = str(config.get("backend", "openvino"))
    ir_path = config.get("ir_path")
    onnx_path = config.get("onnx_path")
    hash_value = None
    if backend in ("openvino", "onnx") and ir_path:
        hash_value = _file_sha256(ir_path)
        if backend == "openvino":
            bin_path = Path(str(ir_path)).with_suffix(".bin")
            bin_hash = _file_sha256(bin_path)
            if hash_value and bin_hash:
                hash_value = sha256((hash_value + bin_hash).encode("ascii")).hexdigest()
    if hash_value is None and onnx_path:
        hash_value = _file_sha256(onnx_path)
    train_focal = config.get("train_focal_px")
    return {
        "profile_version": int(config.get("profile_version", 1)),
        "backend": backend,
        "model_id": str(config.get("hf_model") or ir_path or onnx_path or ""),
        "model_hash": hash_value,
        "input_size": [int(width), int(height)],
        "preprocessing_id": PREPROCESSING_ID,
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "units": "m",
        "output_convention": OUTPUT_CONVENTION,
        "metric": bool(config.get("metric", True)),
        "train_focal_px": None if train_focal is None else float(train_focal),
        "focal_reference_width": float(config.get("focal_reference_width", 640)),
        "depth_scale": float(config.get("depth_scale", 1.0)),
    }


def input_size_from_config(config):
    return input_size(config)


def input_size(config):
    height = int(config.get("input_height", 392))
    width = int(config.get("input_width", 518))
    if min(height, width) <= 0 or height % 14 or width % 14:
        raise ValueError("Гүний загварын оролтын хоёр хэмжээ 14-т хуваагдах эерэг тоо байна.")
    return height, width


def load_metric_model(config):
    from transformers import AutoModelForDepthEstimation

    model = AutoModelForDepthEstimation.from_pretrained(config["hf_model"]).eval().to("cpu")
    if getattr(model.config, "depth_estimation_type", None) != "metric":
        raise ValueError("Сонгосон загвар метрийн нэгжээр гүн гаргадаг байх шаардлагатай.")
    return model


class DepthEstimator:
    def __init__(self, config):
        self.height, self.width = input_size(config)
        self.every = int(config.get("depth_every_n_frames", 2))
        if self.every < 1:
            raise ValueError("Гүн бодох кадрын алхам нэгээс бага байж болохгүй.")
        self.train_focal = config.get("train_focal_px")
        self.reference_width = float(config.get("focal_reference_width", 640))
        if (self.train_focal is not None
                and (not np.isfinite(self.train_focal) or self.train_focal <= 0
                     or self.reference_width <= 0)):
            raise ValueError("Фокусын урт ба жишиг дүрсний өргөн эерэг байна.")
        try:
            self.depth_scale = float(config.get("depth_scale", 1.0))
        except (TypeError, ValueError):
            raise ValueError("Гүний засах коэффициент тоо байна.") from None
        if not np.isfinite(self.depth_scale) or self.depth_scale <= 0:
            raise ValueError("Гүний засах коэффициент эерэг, төгсгөлөг байна.")
        self.runtime = None
        if config["backend"] == "pytorch":
            self.model = load_metric_model(config)
        elif config["backend"] in ("onnx", "openvino"):
            self.runtime = Runtime(config)
            if self.runtime.shape != (1, 3, self.height, self.width):
                raise ValueError("Гүний загварын оролтын хэмжээ өөр байна. Загварыг дахин хөрвүүлнэ үү.")
        else:
            raise ValueError("Гүний горим openvino, onnx эсвэл pytorch байна.")
        self.previous = None
        self.raw_depth = None
        self.last_frame_index = None
        self.last_fx = None
        self._focal_config = config.copy()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self.metadata = model_metadata(config, (self.height, self.width))
        if not isinstance(self.metadata["profile_version"], int) or self.metadata["profile_version"] < 1:
            raise ValueError("Гүний профайлын хувилбар эерэг бүхэл тоо байна.")

    @property
    def model_hash(self):
        return self.metadata.get("model_hash")

    @property
    def device(self):
        return self.runtime.device if self.runtime else "CPU"

    @property
    def fallback_reason(self):
        return getattr(self.runtime, "fallback_reason", "") if self.runtime else ""

    def set_frame_interval(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("Гүний кадрын алхам бүхэл тоо байна.")
        if not 1 <= int(value) <= 10:
            raise ValueError("Гүний кадрын алхам 1–10 хооронд байна.")
        value = int(value)
        if value != self.every:
            self.every = value
            self.raw_depth = None
            self.previous = None
            self.last_frame_index = None

    def reset(self):
        """Эх сурвалж солигдоход өмнөх гүнийг дахин ашиглахгүй."""
        self.previous = None
        self.raw_depth = None
        self.last_frame_index = None
        self.last_fx = None

    def estimate(self, frame, frame_index, fx):
        """Завсрын кадрт өмнөх гүнийг өгнө. Буцаасан массивыг өөрчлөхгүй хэрэглэнэ."""
        depth = self.estimate_raw(frame, frame_index)
        if self.previous is None or self.last_fx != fx:
            factor = relative_focal_scale(self._focal_config, fx, depth.shape[1])
            scaled = depth * (factor * self.depth_scale)
            scaled[~np.isfinite(scaled) | (scaled <= 0)] = np.nan
            self.previous = scaled
            self.last_fx = fx
        return self.previous

    def estimate_raw(self, frame, frame_index):
        """Камерын фокус болон масштабыг ашиглаагүй гүний зураглал."""
        height, width = frame.shape[:2]
        if (self.raw_depth is not None
                and self.raw_depth.shape == (height, width)
                and 0 <= frame_index - self.last_frame_index < self.every):
            return self.raw_depth

        scale = min(self.width / width, self.height / height)
        rw, rh = max(1, round(scale * width)), max(1, round(scale * height))
        dx, dy = self.width - rw, self.height - rh
        left, top = dx // 2, dy // 2
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.copyMakeBorder(resized, top, dy - top, left, dx - left, cv2.BORDER_REPLICATE)[:, :, ::-1]
        rgb = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        if self.runtime:
            output = self.runtime(tensor)
        else:
            import torch

            with torch.inference_mode():
                output = self.model(pixel_values=torch.from_numpy(tensor)).predicted_depth.numpy()
        depth = np.squeeze(output)
        if depth.shape != (self.height, self.width):
            raise ValueError("Гүний зураглалын хэлбэр загварын оролттой таарахгүй байна.")
        depth = cv2.resize(depth[top:top + rh, left:left + rw], (width, height), interpolation=cv2.INTER_LINEAR)
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        self.raw_depth = depth
        self.previous = None
        self.last_frame_index = frame_index
        return depth
