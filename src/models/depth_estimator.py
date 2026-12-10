"""Depth Anything V2 (нэг дүрсээс метрээр гүн таамаглах загвар)."""

import cv2
import numpy as np

from .runtime import Runtime


def relative_focal_scale(config, fx, width):
    """Ижил өргөнд шилжүүлсэн камер ба жишиг фокусын харьцаа."""
    train_focal = config.get("train_focal_px")
    if train_focal is None:
        return 1.0
    return float(fx) * float(config.get("focal_reference_width", 640)) / (
        width * float(train_focal))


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
