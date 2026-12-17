"""Интерактив кадрын canvas: 4 дүрслэлийн горим, hover, ruler, BEV overlay."""

from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from src.geometry.spatial_3d import PointPair, measure_points, sample_point_depth
from src.ui.mapping import (
    ViewTransform,
    side_by_side_hit_test,
    side_by_side_transform,
)
from src.viz.hud_and_bev import render_bev, render_frame

VISUAL_MODES = ("RGB + Overlay", "Depth Colormap", "Side-by-Side", "Alpha Blend")
MEASUREMENT_MODES = ("Object", "Ruler", "Both")


@dataclass(frozen=True)
class RulerPoint:
    u: float
    v: float
    side: str = "rgb"


@dataclass
class RulerMeasurement:
    a: RulerPoint
    b: RulerPoint
    pair: PointPair
    frame_index: int


class Viewport(QWidget):
    object_selected = Signal(int)
    ruler_changed = Signal()
    status_message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._frame = None
        self._depth = None
        self._objects = []
        self._pairs = []
        self._frame_index = -1
        self._frame_age = 0
        self._k = None
        self._fps = 0.0
        self._device = "CPU"
        self._threshold = 0.3
        self._fusion = False
        self._mode = VISUAL_MODES[0]
        self._show_bev = False
        self._alpha = 0.45
        self._depth_min = 0.3
        self._depth_max = 4.0
        self._measurement_mode = "Object"
        self._selected_track_id = None
        self._ruler = []
        self._pending = None
        self._hover = None
        self._transform = None
        self._canvas = None
        self._pan_last = None
        self._source_w = 0
        self._source_h = 0
        self._timing_hud = None

    # ---- public state ---------------------------------------------------
    @property
    def transform(self) -> ViewTransform | None:
        return self._transform

    @property
    def canvas(self):
        return self._canvas

    @property
    def ruler_measurements(self):
        return tuple(self._ruler)

    @property
    def selected_track_id(self):
        return self._selected_track_id

    @property
    def mode(self):
        return self._mode

    def set_scene(self, frame, depth, objects, pairs, frame_index, k,
                  fps=0.0, device="CPU", threshold=0.3, *, frame_age=0):
        old_index = self._frame_index
        self._frame = None if frame is None else frame.copy()
        self._depth = depth
        self._objects = list(objects or [])
        self._pairs = list(pairs or [])
        self._frame_index = int(frame_index)
        self._frame_age = max(0, int(frame_age))
        self._k = k
        self._fps = float(fps)
        self._device = str(device)
        self._threshold = float(threshold)
        if self._frame is not None:
            self._source_h, self._source_w = self._frame.shape[:2]
        if old_index != self._frame_index:
            self._pending = None
        if self._selected_track_id not in {obj["track_id"] for obj in self._objects}:
            self._selected_track_id = None
        self._rebuild()

    def set_frame_age(self, frame_age):
        age = max(0, int(frame_age))
        if age != self._frame_age:
            self._frame_age = age
            self.update()

    def set_mode(self, mode):
        if mode in VISUAL_MODES and mode != self._mode:
            self._mode = mode
            self._pending = None
            self._rebuild()

    def set_show_bev(self, enabled):
        self._show_bev = bool(enabled)
        self.update()

    def set_timing(self, *, source_fps=None, frame_age_ms=None, dropped=0,
                   capture_ms=None, detector_ms=None, depth_ms=None,
                   measure_ms=None, render_ms=None, end_to_end_ms=None,
                   detector_device="", depth_device="", fallback_reason="",
                   detector_fps=None, display_fps=None):
        self._timing_hud = {
            "source_fps": source_fps,
            "frame_age_ms": frame_age_ms,
            "dropped": int(dropped),
            "capture_ms": capture_ms,
            "detector_ms": detector_ms,
            "depth_ms": depth_ms,
            "measure_ms": measure_ms,
            "render_ms": render_ms,
            "end_to_end_ms": end_to_end_ms,
            "detector_device": str(detector_device or ""),
            "depth_device": str(depth_device or ""),
            "fallback_reason": str(fallback_reason or ""),
            "detector_fps": detector_fps,
            "display_fps": display_fps,
        }
        self.update()

    def set_alpha(self, alpha):
        self._alpha = min(1.0, max(0.0, float(alpha) / 100.0))
        if self._mode == "Alpha Blend":
            self._rebuild()

    def set_depth_range(self, low, high):
        low, high = float(low), float(high)
        if low >= high:
            return
        self._depth_min, self._depth_max = low, high
        self._rebuild()

    def set_measurement_mode(self, mode):
        if mode in MEASUREMENT_MODES:
            self._measurement_mode = mode
            self._pending = None
            self.update()

    def set_selected_object(self, track_id):
        self._selected_track_id = None if track_id is None else int(track_id)
        self._rebuild()

    def set_fusion_mode(self, fusion):
        self._fusion = bool(fusion)
        self.update()

    def clear_ruler(self):
        self._ruler.clear()
        self._pending = None
        self.ruler_changed.emit()
        self.update()

    def undo_ruler(self):
        self._pending = None
        if self._ruler:
            self._ruler.pop()
            self.ruler_changed.emit()
            self.update()

    # ---- rendering ------------------------------------------------------
    def _depth_colormap(self):
        if self._depth is None or self._frame is None:
            h, w = (1, 1) if self._frame is None else self._frame.shape[:2]
            return np.full((h, w, 3), 42, np.uint8)
        depth = self._depth
        if depth.shape[:2] != self._frame.shape[:2]:
            depth = cv2.resize(depth, (self._source_w, self._source_h),
                               interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(depth) & (depth > 0)
        span = max(1e-6, self._depth_max - self._depth_min)
        safe = np.nan_to_num(depth, nan=self._depth_max, posinf=self._depth_max,
                             neginf=self._depth_min)
        normalized = np.clip((safe - self._depth_min) / span, 0, 1)
        colored = cv2.applyColorMap(np.uint8(255 * (1 - normalized)), cv2.COLORMAP_INFERNO)
        colored[~valid] = (42, 42, 42)
        return colored

    def _rebuild(self):
        if self._frame is None:
            self._canvas = None
            self.update()
            return
        _h, _w = self._frame.shape[:2]
        if self._k is not None:
            rgb = render_frame(self._frame, self._k, self._objects, self._pairs,
                               self._threshold)
        else:
            rgb = self._frame.copy()
        for obj in self._objects:
            if obj["track_id"] == self._selected_track_id:
                x1, y1, x2, y2 = (round(value) for value in obj["box"])
                cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 255, 255), 2)
        depth = self._depth_colormap()
        if self._mode == "Depth Colormap":
            canvas = depth
        elif self._mode == "Side-by-Side":
            canvas = np.hstack((rgb, depth))
        elif self._mode == "Alpha Blend":
            canvas = cv2.addWeighted(rgb, 1 - self._alpha, depth, self._alpha, 0)
        else:
            canvas = rgb
        old = self._transform
        self._canvas = np.ascontiguousarray(canvas)
        same = old is not None and old.image_w == self._canvas.shape[1] \
            and old.image_h == self._canvas.shape[0]
        zoom = old.zoom if same else 1.0
        pan_x = old.pan_x if same else 0.0
        pan_y = old.pan_y if same else 0.0
        canvas_h, canvas_w = self._canvas.shape[:2]
        if self._mode == "Side-by-Side":
            self._transform = side_by_side_transform(
                self._source_w, self._source_h,
                max(0, self.width()), max(0, self.height()),
                zoom=zoom, pan_x=pan_x, pan_y=pan_y,
            )
        else:
            self._transform = ViewTransform(
                canvas_w, canvas_h, max(0, self.width()), max(0, self.height()),
                zoom, pan_x, pan_y,
            )
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b1117"))
        if self._canvas is None or self._transform is None:
            painter.setPen(QColor("#8fa6b2"))
            painter.setFont(QFont("DejaVu Sans", 12))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "Зураг, видео эсвэл камер нээнэ үү")
            painter.end()
            return
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        rect = self._transform.image_rect_in_widget()
        if rect[2] > 0 and rect[3] > 0:
            image = QImage(self._canvas.data, self._canvas.shape[1], self._canvas.shape[0],
                           self._canvas.strides[0], QImage.Format.Format_BGR888).copy()
            painter.drawImage(QRectF(*rect), image)
        if self._show_bev:
            self._paint_bev(painter)
        self._paint_timing(painter)
        self._paint_ruler(painter)
        self._paint_hover(painter)
        if self._frame_age:
            painter.setFont(QFont("DejaVu Sans", 10))
            notice = f"Дүрсний хоцролт: {self._frame_age} кадр"
            box = painter.fontMetrics().boundingRect(notice).adjusted(-7, -4, 7, 4)
            box.moveLeft(8)
            box.moveBottom(self.height() - 8)
            painter.fillRect(box, QColor(11, 17, 23, 220))
            painter.setPen(QColor("#e3ebef"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, notice)
        painter.end()

    def _paint_bev(self, painter):
        if self._k is None:
            return
        bev = render_bev(self._k, self._objects, "fusion" if getattr(self, "_fusion", False)
                         else "mono", self._fps, self._device, self._depth_max,
                         self._source_w, size=(240, 200))
        target_w = min(260, max(120, self.width() // 4))
        target_h = int(target_w * bev.shape[0] / bev.shape[1])
        x = self.width() - target_w - 10
        y = self.height() - target_h - 10
        image = QImage(bev.data, bev.shape[1], bev.shape[0], bev.strides[0],
                       QImage.Format.Format_BGR888).copy()
        painter.setOpacity(0.92)
        painter.drawImage(QRectF(x, y, target_w, target_h), image)
        painter.setOpacity(1.0)

    def _canvas_point(self, point: RulerPoint):
        if self._transform is None:
            return None
        x = point.u
        if self._mode == "Side-by-Side" and point.side == "depth":
            x += self._source_w
        return self._transform.image_to_widget(x, point.v)

    def _paint_ruler(self, painter):
        if self._transform is None:
            return
        painter.setFont(QFont("DejaVu Sans", 10))
        for measurement in self._ruler:
            current = measurement.frame_index == self._frame_index
            color = QColor("#ffd24a") if current else QColor(135, 145, 150, 170)
            pen = QPen(color, 2 if current else 1, Qt.DashLine if not current else Qt.SolidLine)
            painter.setPen(pen)
            a = self._canvas_point(measurement.a)
            b = self._canvas_point(measurement.b)
            if a is None or b is None:
                continue
            painter.drawLine(QPointF(*a), QPointF(*b))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(*a), 4, 4)
            painter.drawEllipse(QPointF(*b), 4, 4)
            painter.drawText(QPointF(a[0] - 14, a[1] - 6), "A")
            painter.drawText(QPointF(b[0] + 6, b[1] - 6), "B")
            text = f"{measurement.pair.distance_m * 100:.0f} см"
            if not current:
                text += f"  #{measurement.frame_index}"
            painter.drawText(QPointF((a[0] + b[0]) / 2 + 6, (a[1] + b[1]) / 2 - 6), text)
        if self._pending is not None:
            point = self._canvas_point(self._pending)
            if point is not None:
                painter.setPen(QPen(QColor("#ffd24a"), 2))
                painter.setBrush(QColor("#ffd24a"))
                painter.drawEllipse(QPointF(*point), 4, 4)
                painter.drawText(QPointF(point[0] + 6, point[1] - 6), "A")

    def _paint_timing(self, painter):
        if self._timing_hud is None:
            return
        data = self._timing_hud

        def value(key):
            item = data.get(key)
            return "—" if item is None else f"{float(item):.1f}"

        source = data.get("source_fps")
        source_text = "—" if source is None else f"{float(source):.1f}"
        detector_fps = data.get("detector_fps")
        detector_text = "—" if detector_fps is None else f"{float(detector_fps):.1f}"
        display_fps = data.get("display_fps")
        display_text = "—" if display_fps is None else f"{float(display_fps):.1f}"
        age = data.get("frame_age_ms")
        age_text = "—" if age is None else f"{float(age):.0f}"
        lines = [
            f"Эх {source_text} fps · frame age {age_text} ms · drop {data.get('dropped', 0)}",
            f"Detector {detector_text} FPS · Display {display_text} FPS",
            (f"capture {value('capture_ms')} · detector {value('detector_ms')} · "
            f"depth {value('depth_ms')} ms"),
            (f"measure {value('measure_ms')} · render {value('render_ms')} · "
            f"E2E {value('end_to_end_ms')} ms"),
            (f"Detector: {data.get('detector_device') or '—'} · "
            f"Depth: {data.get('depth_device') or '—'}"),
        ]
        reason = data.get("fallback_reason")
        if reason:
            lines.append(f"GPU→CPU: {reason[:110]}")
        painter.setFont(QFont("DejaVu Sans", 9))
        metrics = painter.fontMetrics()
        width = max(metrics.horizontalAdvance(line) for line in lines) + 16
        height = len(lines) * 15 + 8
        x = max(8.0, self.width() - width - 8)
        y = 8.0
        painter.fillRect(QRectF(x, y, width, height), QColor(11, 17, 23, 218))
        painter.setPen(QColor("#d7e5ea"))
        for index, line in enumerate(lines):
            color = QColor("#ff9c62") if line.startswith("GPU→CPU") else QColor("#d7e5ea")
            painter.setPen(color)
            painter.drawText(QPointF(x + 8, y + 16 + index * 15), line)

    def _paint_hover(self, painter):
        if self._hover is None:
            return
        u, v, z, side = self._hover
        value = "Z=--" if z is None else f"Z={z:.2f} м"
        text = f"({u:.1f}, {v:.1f})  {value}"
        if side == "depth":
            text += "  depth"
        painter.setFont(QFont("DejaVu Sans", 9))
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 12
        painter.fillRect(QRectF(10, 10, width, 22), QColor(15, 25, 32, 220))
        painter.setPen(QColor("#c7f4e8"))
        painter.drawText(QPointF(16, 25), text)

    # ---- hit testing ----------------------------------------------------
    def _hit(self, position):
        if self._canvas is None or self._transform is None:
            return None
        x, y = float(position.x()), float(position.y())
        if self._mode == "Side-by-Side":
            hit = side_by_side_hit_test(self._transform, x, y, self._source_w)
            if hit is None:
                return None
            side, u, v = hit
            return u, v, side
        point = self._transform.widget_to_image(x, y)
        if point is None:
            return None
        return point[0], point[1], "rgb"

    def _object_at(self, u, v):
        for obj in reversed(self._objects):
            x1, y1, x2, y2 = obj["box"]
            if x1 <= u <= x2 and y1 <= v <= y2:
                return int(obj["track_id"])
        return None

    def _sample(self, u, v):
        if self._depth is None or self._k is None:
            return None
        return sample_point_depth(self._depth, u, v, radius=3)

    # ---- interaction ----------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._pan_last = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() == Qt.RightButton:
            if self._measurement_mode in ("Ruler", "Both"):
                self._pending = None
                self.update()
            return
        if event.button() != Qt.LeftButton:
            return
        hit = self._hit(event.position())
        if hit is None:
            return
        u, v, side = hit
        selected = self._object_at(u, v) if side == "rgb" else None
        if self._measurement_mode in ("Object", "Both") and selected is not None:
            self._selected_track_id = selected
            self.object_selected.emit(selected)
            self._rebuild()
            return
        if self._measurement_mode == "Object":
            self._selected_track_id = selected
            self.object_selected.emit(selected if selected is not None else -1)
            self._rebuild()
            return
        z = self._sample(u, v)
        if z is None:
            self.status_message.emit("Гүн хүчингүй тул хэмжилт хийгдсэнгүй.")
            return
        point = RulerPoint(u, v, side)
        if self._pending is None:
            self._pending = point
            self.status_message.emit("A цэг тэмдэглэгдлээ. B цэгийг сонгоно уу.")
            self.update()
            return
        pair = measure_points(self._depth, (self._pending.u, self._pending.v),
                              (u, v), self._k, radius=3)
        if pair is None:
            self.status_message.emit("B цэгийн гүн хүчингүй байна.")
            return
        self._ruler.append(RulerMeasurement(self._pending, point, pair, self._frame_index))
        self._pending = None
        self.ruler_changed.emit()
        self.status_message.emit(f"A → B: {pair.distance_m:.2f} м")
        self.update()

    def mouseMoveEvent(self, event):
        if self._pan_last is not None and event.buttons() & Qt.MiddleButton:
            delta = event.position() - self._pan_last
            self._pan_last = event.position()
            if self._transform is not None:
                self._transform = self._transform.pan_by(delta.x(), delta.y())
            self.update()
            return
        hit = self._hit(event.position())
        if hit is None:
            self._hover = None
        else:
            u, v, side = hit
            self._hover = (u, v, self._sample(u, v), side)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._pan_last is not None:
            self._pan_last = None
            self.setCursor(Qt.ArrowCursor)
            return

    def wheelEvent(self, event):
        if self._transform is None:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self._transform = self._transform.zoom_at(
            self._transform.zoom * factor, event.position().x(), event.position().y())
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and self._transform is not None:
            self._transform = self._transform.fit()
            self.update()

    def resizeEvent(self, event):
        if self._transform is not None:
            self._transform = ViewTransform(
                self._transform.image_w, self._transform.image_h,
                max(0, self.width()), max(0, self.height()),
                self._transform.zoom, self._transform.pan_x, self._transform.pan_y)
        super().resizeEvent(event)

    def leaveEvent(self, event):
        self._hover = None
        self.update()
        super().leaveEvent(event)
