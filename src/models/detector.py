"""YOLO-World (үгээр заасан объект таних загвар) ба ByteTrack (олон объект мөрдөх арга)."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .bytetrack import ByteTrack
from .runtime import Runtime


@dataclass(frozen=True)
class Detection:
    track_id: int
    label: str
    box: tuple[float, float, float, float]
    confidence: float


def vocabulary(words):
    if isinstance(words, str) or not all(isinstance(word, str) for word in words):
        raise ValueError("Ангиллыг үгийн жагсаалтаар өгнө.")
    names = tuple(dict.fromkeys(word.strip() for word in words if word.strip()))
    if not names:
        raise ValueError("Дор хаяж нэг ангилал оруулна уу.")
    return names


class Detector:
    def __init__(self, config):
        self.config = config
        self.backend = config["backend"]
        self.device = "CPU"
        self.size = int(config.get("image_size", 640))
        self.confidence = float(config.get("confidence", 0.1))
        self.downscale = 1.0
        self.set_downscale(config.get("downscale", 1.0))
        self.fixed = ()
        self.runtime = None
        self.dynamic = None
        self.dynamic_names = ()
        self.prompts = ()
        if self.backend in ("openvino", "onnx"):
            if str(config.get("device", "CPU")).upper() != "CPU":
                raise ValueError("Объект танигчийг CPU төхөөрөмжөөр ажиллуулна.")
            self.runtime = Runtime(config)
            if self.runtime.shape != (1, 3, self.size, self.size):
                raise ValueError("Танигчийн оролтын хэмжээ тохиргооноос зөрлөө. Загварыг дахин хөрвүүлнэ үү.")
            key = "ir_path" if self.backend == "openvino" else "onnx_path"
            names_path = Path(config[key]).with_suffix(".labels.json")
            self.fixed = vocabulary(json.loads(names_path.read_text(encoding="utf-8")))
        elif self.backend != "pytorch":
            raise ValueError("Танигчийн горим openvino, onnx эсвэл pytorch байна.")
        self.tracker = ByteTrack()
        self.set_prompts(config["prompts"])

    @property
    def device_label(self):
        """UI-д харуулах бодит гүйцэтгэгч; detector нь үргэлж CPU дээр ажиллана."""
        if self.backend == "openvino":
            runtime_device = getattr(self.runtime, "device", "CPU") if self.runtime else "CPU"
            if not isinstance(runtime_device, str) or not runtime_device:
                runtime_device = "CPU"
            return f"{runtime_device} (OpenVINO)"
        if self.backend == "onnx":
            return "CPU (ONNX)"
        return "CPU (PyTorch)"

    @property
    def fallback_reason(self):
        return getattr(self.runtime, "fallback_reason", "") if self.runtime else ""

    def set_downscale(self, value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError("Detector-ийн жижигрүүлэлт тоо байна.") from None
        if not np.isfinite(value) or not 0.25 <= value <= 1.0:
            raise ValueError("Detector-ийн жижигрүүлэлт 0.25–1.0 хооронд байна.")
        self.downscale = value

    def set_prompts(self, words):
        names = vocabulary(words)
        if names == self.prompts:
            return
        use_fixed = self.runtime is not None and set(names).issubset(self.fixed)
        if not use_fixed and names != self.dynamic_names:
            if self.runtime is not None and not self.config.get("dynamic_fallback", True):
                raise ValueError(
                    "Энэ ангилал хөрвүүлсэн загварт байхгүй. "
                    "Тусдаа [export] орчинд detector загвараа дахин хөрвүүлнэ үү."
                )
            if self.dynamic is None:
                try:
                    from ultralytics import YOLOWorld
                except ModuleNotFoundError as exc:
                    raise RuntimeError(
                        "Шинэ ангилалд зориулж OpenVINO загвараа тусдаа [export] орчинд дахин хөрвүүлнэ үү. "
                        "PyTorch горимд [export] хамаарал шаардлагатай."
                    ) from exc
                self.dynamic = YOLOWorld(str(self.config["weights"]))
                self.dynamic.model.eval().to("cpu")
            self.dynamic.set_classes(list(names))
            self.dynamic_names = names
        self.names = self.fixed if use_fixed else names
        self.use_fixed = use_fixed
        self.active_indices = np.array([self.names.index(word) for word in names], dtype=int)
        self.prompts = names
        self.tracker.reset()

    def reset(self):
        """Эх сурвалж эсвэл кадрын байрлал солигдоход мөрдөлтийн түүхийг цэвэрлэнэ."""
        self.tracker.reset()

    def detect(self, frame, track=True):
        """Илрүүлсэн хүрээг буцаана. Дан зурагт ``track=False`` ашиглана."""
        source_height, source_width = frame.shape[:2]
        if self.downscale < 1.0:
            frame = cv2.resize(
                frame,
                (max(1, round(source_width * self.downscale)),
                 max(1, round(source_height * self.downscale))),
                interpolation=cv2.INTER_AREA,
            )
        height, width = frame.shape[:2]
        scale = min(self.size / width, self.size / height)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.size - rw) // 2, (self.size - rh) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[top:top + rh, left:left + rw] = cv2.resize(frame, (rw, rh))
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        if self.use_fixed:
            output = self.runtime(tensor)
        else:
            import torch

            with torch.inference_mode():
                output = self.dynamic.model(torch.from_numpy(tensor))[0].numpy()

        # Сүлжээ төв, өргөн, өндөр болон ангилал бүрийн магадлалыг өгнө.
        rows = output[0].T
        if rows.shape[1] != 4 + len(self.names):
            raise ValueError("Танигчийн гаралт ангиллын жагсаалттай таарахгүй байна.")
        scores = rows[:, 4:][:, self.active_indices]
        labels = np.argmax(scores, axis=1)
        conf = scores[np.arange(len(labels)), labels]
        mask = np.isfinite(conf) & (conf >= self.confidence)
        xywh = rows[mask, :4].copy()
        conf, labels = conf[mask], labels[mask]
        xywh[:, :2] -= xywh[:, 2:] / 2
        selected = []
        for label in np.unique(labels):
            group = np.flatnonzero(labels == label)
            keep = cv2.dnn.NMSBoxes(xywh[group].tolist(), conf[group].tolist(), 0.0, 0.45)
            selected.extend(group[np.asarray(keep, dtype=int).ravel()])
        selected = np.asarray(selected, dtype=int)
        boxes = xywh[selected].copy()
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) * width / rw, 0, width)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) * height / rh, 0, height)
        if self.downscale < 1.0:
            boxes[:, [0, 2]] *= source_width / width
            boxes[:, [1, 3]] *= source_height / height
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, source_width)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, source_height)
        det = np.column_stack((boxes, conf[selected], labels[selected])).astype(np.float32)
        det = det[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
        if not track:
            return [
                Detection(index + 1, self.prompts[int(row[5])],
                          tuple(map(float, row[:4])), float(row[4]))
                for index, row in enumerate(det)
            ]
        tracks = self.tracker.update(det)
        return [
            Detection(int(row[4]), self.prompts[int(row[6])], tuple(map(float, row[:4])), float(row[5]))
            for row in tracks
        ]
