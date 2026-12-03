"""ViewTransform-ийн letterbox, zoom, pan, clamp, DPR ба side-by-side зураглал."""

import ast
import math
from pathlib import Path

import pytest

from src.ui import mapping as mapping_module
from src.ui.mapping import (
    MAX_ZOOM,
    MIN_ZOOM,
    ViewTransform,
    device_to_logical,
    logical_to_device,
    side_by_side_hit_test,
    side_by_side_transform,
    widget_to_image_at_dpr,
)


def test_identity_mapping_and_round_trip():
    view = ViewTransform(200, 100, 400, 200)
    assert view.scale == pytest.approx(2)
    assert view.image_rect_in_widget() == pytest.approx((0, 0, 400, 200))
    assert view.image_to_widget(50, 25) == pytest.approx((100, 50))
    assert view.widget_to_image(100, 50) == pytest.approx((50, 25))
    assert view.widget_to_image(-1, 50) is None
    assert view.widget_to_image(100, 200) is None


def test_letterbox_mapping():
    view = ViewTransform(200, 100, 400, 400)
    assert view.image_rect_in_widget() == pytest.approx((0, 100, 400, 200))
    assert view.widget_to_image(0, 100) == pytest.approx((0, 0))
    assert view.widget_to_image(200, 200) == pytest.approx((100, 50))
    assert view.widget_to_image(0, 99) is None
    assert view.widget_to_image(399, 299) == pytest.approx((199.5, 99.5))
    assert view.widget_to_image(400, 300) is None


def test_zoom_keeps_cursor_anchor():
    view = ViewTransform(200, 100, 400, 200)
    zoomed = view.zoom_at(2.0, 100, 50)
    assert zoomed.zoom == pytest.approx(2)
    assert zoomed.image_to_widget(50, 25) == pytest.approx((100, 50))
    assert zoomed.widget_to_image(100, 50) == pytest.approx((50, 25))
    centered = view.zoom_at(2.0, 200, 100)
    assert centered.image_to_widget(100, 50) == pytest.approx((200, 100))


def test_zoom_clamps_and_validates():
    view = ViewTransform(200, 100, 400, 200)
    assert view.zoom_at(1000, 200, 100).zoom == pytest.approx(MAX_ZOOM)
    assert view.zoom_at(0.0001, 200, 100).zoom == pytest.approx(MIN_ZOOM)
    with pytest.raises(ValueError):
        view.zoom_at(float("nan"), 200, 100)
    with pytest.raises(ValueError):
        view.zoom_at(2, float("inf"), 100)


def test_pan_and_clamp_keep_ten_percent_visible():
    view = ViewTransform(200, 100, 400, 200).zoom_at(2, 200, 100)
    moved = view.pan_by(10_000, 10_000)
    assert moved.pan_x == pytest.approx(520)
    assert moved.pan_y == pytest.approx(260)
    fx, fy = moved.visible_fraction()
    assert fx >= 0.1 - 1e-9
    assert fy >= 0.1 - 1e-9
    ox, oy, drawn_w, drawn_h = moved.image_rect_in_widget()
    assert ox == pytest.approx(320)
    assert oy == pytest.approx(160)
    assert (ox + drawn_w, oy + drawn_h) == pytest.approx((1120, 560))


def test_pan_fits_when_image_is_smaller_than_viewport():
    view = ViewTransform(100, 50, 1000, 1000)
    moved = view.pan_by(100, 100)
    assert moved.pan_x == 0
    assert moved.pan_y == 0


def test_fit_resets_zoom_and_pan():
    view = ViewTransform(200, 100, 400, 200, zoom=3, pan_x=100, pan_y=50).fit()
    assert view.zoom == 1
    assert view.pan_x == 0 and view.pan_y == 0
    assert view.image_rect_in_widget() == pytest.approx((0, 0, 400, 200))


def test_zero_sized_viewport_is_safe():
    for width, height in ((0, 200), (400, 0), (0, 0), (-10, 200)):
        view = ViewTransform(200, 100, width, height)
        assert view.scale == 0
        assert view.image_rect_in_widget() == (0.0, 0.0, 0.0, 0.0)
        assert view.widget_to_image(0, 0) is None
        assert view.image_to_widget(0, 0) is None
        assert view.visible_fraction() == (0.0, 0.0)
        assert view.fit().zoom == 1
        assert view.zoom_at(2, 0, 0).zoom == 2
        assert view.pan_by(5, 5).pan_x == 5
        assert view.clamped().pan_x == 0


def test_dpr_conversion_helpers():
    assert logical_to_device(50, 1.0) == pytest.approx(50)
    assert device_to_logical(50, 1.0) == pytest.approx(50)
    assert logical_to_device(50, 2.0) == pytest.approx(100)
    assert device_to_logical(100, 2.0) == pytest.approx(50)
    view = ViewTransform(200, 100, 400, 200)
    assert widget_to_image_at_dpr(view, 100, 50, 1.0) == pytest.approx((50, 25))
    assert widget_to_image_at_dpr(view, 200, 100, 2.0) == pytest.approx((50, 25))
    for dpr in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            logical_to_device(1, dpr)


def test_side_by_side_hit_test():
    view = side_by_side_transform(320, 240, 640, 240)
    assert view.image_rect_in_widget() == pytest.approx((0, 0, 640, 240))
    assert side_by_side_hit_test(view, 0, 0, 320) == ("rgb", 0, 0)
    assert side_by_side_hit_test(view, 100, 50, 320) == ("rgb", 100, 50)
    side, u, v = side_by_side_hit_test(view, 319.9, 50, 320)
    assert side == "rgb"
    assert (u, v) == pytest.approx((319.9, 50))
    assert side_by_side_hit_test(view, 320, 0, 320) == ("depth", 0, 0)
    assert side_by_side_hit_test(view, 420, 50, 320) == ("depth", 100, 50)
    assert side_by_side_hit_test(view, 640, 0, 320) is None
    assert side_by_side_hit_test(view, 100, 240, 320) is None


def test_side_by_side_with_letterbox():
    view = side_by_side_transform(320, 240, 800, 600)
    assert view.image_rect_in_widget() == pytest.approx((0, 150, 800, 300))
    assert side_by_side_hit_test(view, 100, 150, 320) == ("rgb", 80, 0)
    assert side_by_side_hit_test(view, 500, 150, 320) == ("depth", 80, 0)
    assert side_by_side_hit_test(view, 100, 149, 320) is None


def test_side_by_side_validation():
    with pytest.raises(ValueError):
        side_by_side_transform(0, 240, 640, 240)
    view = ViewTransform(320, 240, 640, 240)
    with pytest.raises(ValueError):
        side_by_side_hit_test(view, 10, 10, 320)
    with pytest.raises(ValueError):
        side_by_side_hit_test(side_by_side_transform(320, 240, 640, 240), 10, 10, 0)


def test_view_transform_validation():
    with pytest.raises(ValueError):
        ViewTransform(0, 100, 400, 200)
    with pytest.raises(ValueError):
        ViewTransform(200, 0, 400, 200)
    with pytest.raises(ValueError):
        ViewTransform(200, 100, 400, 200, zoom=0)
    with pytest.raises(ValueError):
        ViewTransform(200, 100, 400, 200, pan_x=math.nan)
    with pytest.raises(ValueError):
        ViewTransform(200, 100, 400, 200, pan_y=math.inf)


def test_mapping_has_no_qt_imports():
    source = Path(mapping_module.__file__).read_text(encoding="utf-8")
    modules = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    assert not any(name.startswith(("PySide6", "PyQt", "shiboken")) for name in modules)
