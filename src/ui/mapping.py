"""Кадр ба виджетийн хоорондын яг координатын зураглал; Qt-оос хамааралгүй."""

from dataclasses import dataclass, replace
from math import isfinite

MIN_ZOOM = 0.1
MAX_ZOOM = 10.0


@dataclass(frozen=True)
class ViewTransform:
    """Letterbox, zoom, pan-ийг нэг эх сурвалжаас тооцно.

    ``image_w``, ``image_h`` нь дэлгэцэнд зурах canvas-ийн хэмжээ. Энгийн
    горимд энэ нь кадрын хэмжээ, Side-by-Side горимд ``2 * orig_w`` байна.
    """

    image_w: int
    image_h: int
    view_w: int
    view_h: int
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0

    def __post_init__(self):
        if self.image_w <= 0 or self.image_h <= 0:
            raise ValueError("Дүрсийн өргөн ба өндөр эерэг байна.")
        if not all(map(isfinite, (self.zoom, self.pan_x, self.pan_y))) or self.zoom <= 0:
            raise ValueError("Zoom эерэг, pan төгсгөлөг байна.")

    @property
    def scale(self) -> float:
        """Нэг эх пиксель хэдэн widget пиксел болохыг буцаана."""
        if self.view_w <= 0 or self.view_h <= 0:
            return 0.0
        return min(self.view_w / self.image_w, self.view_h / self.image_h) * self.zoom

    def image_rect_in_widget(self) -> tuple[float, float, float, float]:
        """``(ox, oy, drawn_w, drawn_h)``; paintEvent ба hit-test-ийн нэг эх сурвалж."""
        if self.view_w <= 0 or self.view_h <= 0:
            return 0.0, 0.0, 0.0, 0.0
        scale = self.scale
        drawn_w = self.image_w * scale
        drawn_h = self.image_h * scale
        return ((self.view_w - drawn_w) / 2 + self.pan_x,
                (self.view_h - drawn_h) / 2 + self.pan_y,
                drawn_w, drawn_h)

    def image_to_widget(self, x: float, y: float) -> tuple[float, float] | None:
        """Эх дүрсийн координатыг widget координат руу шилжүүлнэ."""
        ox, oy, drawn_w, drawn_h = self.image_rect_in_widget()
        if drawn_w <= 0 or drawn_h <= 0:
            return None
        return ox + x / self.image_w * drawn_w, oy + y / self.image_h * drawn_h

    def widget_to_image(self, x: float, y: float) -> tuple[float, float] | None:
        """Widget координатыг эх дүрсийн пиксел руу шилжүүлнэ; гадна бол None."""
        ox, oy, drawn_w, drawn_h = self.image_rect_in_widget()
        if drawn_w <= 0 or drawn_h <= 0:
            return None
        u = (x - ox) / drawn_w * self.image_w
        v = (y - oy) / drawn_h * self.image_h
        if 0 <= u < self.image_w and 0 <= v < self.image_h:
            return u, v
        return None

    def fit(self) -> "ViewTransform":
        """Дүрсийг бүтнээр нь төвд байрлуулна."""
        return replace(self, zoom=1.0, pan_x=0.0, pan_y=0.0)

    def zoom_at(self, new_zoom: float, cursor_x: float, cursor_y: float) -> "ViewTransform":
        """Курсорын доорх эх пикселийг хөдөлгөхгүйгээр zoom хийнэ."""
        try:
            zoom = float(new_zoom)
            cursor_x, cursor_y = float(cursor_x), float(cursor_y)
        except (TypeError, ValueError):
            raise ValueError("Zoom ба курсорын координат тоо байна.") from None
        if not all(map(isfinite, (zoom, cursor_x, cursor_y))):
            raise ValueError("Zoom ба курсорын координат төгсгөлөг байна.")
        zoom = min(max(zoom, MIN_ZOOM), MAX_ZOOM)
        if self.view_w <= 0 or self.view_h <= 0:
            return replace(self, zoom=zoom, pan_x=0.0, pan_y=0.0)

        ox, oy, drawn_w, _ = self.image_rect_in_widget()
        scale = drawn_w / self.image_w
        image_x = (cursor_x - ox) / scale
        image_y = (cursor_y - oy) / scale
        base = min(self.view_w / self.image_w, self.view_h / self.image_h)
        new_scale = base * zoom
        pan_x = cursor_x - image_x * new_scale - (self.view_w - self.image_w * new_scale) / 2
        pan_y = cursor_y - image_y * new_scale - (self.view_h - self.image_h * new_scale) / 2
        return replace(self, zoom=zoom, pan_x=pan_x, pan_y=pan_y).clamped()

    def pan_by(self, dx: float, dy: float) -> "ViewTransform":
        """Pan-ийг харьцангуй шилжүүлж, хязгаарт бариулна."""
        try:
            dx, dy = float(dx), float(dy)
        except (TypeError, ValueError):
            raise ValueError("Pan-ийн шилжилт тоо байна.") from None
        if not all(map(isfinite, (dx, dy))):
            raise ValueError("Pan-ийн шилжилт төгсгөлөг байна.")
        return replace(self, pan_x=self.pan_x + dx, pan_y=self.pan_y + dy).clamped()

    def clamped(self) -> "ViewTransform":
        """Дүрсийн тэнхлэг бүрийн 10%-ийг viewport дотор барина."""
        if self.view_w <= 0 or self.view_h <= 0:
            return self
        _, _, drawn_w, drawn_h = self.image_rect_in_widget()
        pan_x = self.pan_x
        pan_y = self.pan_y
        if drawn_w <= self.view_w:
            pan_x = 0.0
        else:
            base = (self.view_w - drawn_w) / 2
            pan_x = min(max(pan_x, -0.9 * drawn_w - base),
                        self.view_w - 0.1 * drawn_w - base)
        if drawn_h <= self.view_h:
            pan_y = 0.0
        else:
            base = (self.view_h - drawn_h) / 2
            pan_y = min(max(pan_y, -0.9 * drawn_h - base),
                        self.view_h - 0.1 * drawn_h - base)
        return replace(self, pan_x=pan_x, pan_y=pan_y)

    def visible_fraction(self) -> tuple[float, float]:
        """Дүрсийн viewport доторх өргөн, өндрийн харьцаа."""
        ox, oy, drawn_w, drawn_h = self.image_rect_in_widget()
        if drawn_w <= 0 or drawn_h <= 0:
            return 0.0, 0.0
        left = max(0.0, ox)
        top = max(0.0, oy)
        right = min(float(self.view_w), ox + drawn_w)
        bottom = min(float(self.view_h), oy + drawn_h)
        return (min(1.0, max(0.0, right - left) / drawn_w),
                min(1.0, max(0.0, bottom - top) / drawn_h))


def _dpr(value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("DPR тоо байна.") from None
    if not isfinite(value) or value <= 0:
        raise ValueError("DPR эерэг, төгсгөлөг байна.")
    return value


def logical_to_device(value: float, dpr: float) -> float:
    """Qt-ийн логик координатыг физик (device) пиксел болгоно."""
    return float(value) * _dpr(dpr)


def device_to_logical(value: float, dpr: float) -> float:
    """Физик пикселийг Qt-ийн логик координат болгоно."""
    return float(value) / _dpr(dpr)


def widget_to_image_at_dpr(view: ViewTransform, x: float, y: float,
                           dpr: float) -> tuple[float, float] | None:
    """Device пикселийн mouse координатыг эх дүрсийн пиксел болгоно."""
    return view.widget_to_image(device_to_logical(x, dpr),
                                device_to_logical(y, dpr))


def side_by_side_transform(source_w: int, source_h: int,
                           view_w: int, view_h: int, *,
                           zoom: float = 1.0, pan_x: float = 0.0,
                           pan_y: float = 0.0) -> ViewTransform:
    """RGB | Depth canvas-ийн ViewTransform (өргөн нь 2 * source_w)."""
    if source_w <= 0 or source_h <= 0:
        raise ValueError("Эх дүрсийн хэмжээ эерэг байна.")
    return ViewTransform(2 * source_w, source_h, view_w, view_h,
                         zoom, pan_x, pan_y)


def side_by_side_hit_test(view: ViewTransform, x: float, y: float,
                          source_w: int) -> tuple[str, float, float] | None:
    """Side-by-side canvas дээрх цэгийг (тал, u, v) болгоно."""
    if source_w <= 0:
        raise ValueError("Эх дүрсийн өргөн эерэг байна.")
    if view.image_w != 2 * source_w:
        raise ValueError("ViewTransform нь side-by-side canvas биш байна.")
    point = view.widget_to_image(x, y)
    if point is None:
        return None
    u, v = point
    if u < source_w:
        return "rgb", u, v
    return "depth", u - source_w, v
