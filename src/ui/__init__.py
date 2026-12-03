"""Desktop UI-ийн Qt-оос хамааралгүй туслах модулиуд."""

from .mapping import (
    MAX_ZOOM,
    MIN_ZOOM,
    ViewTransform,
    device_to_logical,
    logical_to_device,
    side_by_side_hit_test,
    side_by_side_transform,
    widget_to_image_at_dpr,
)

__all__ = [
    "MAX_ZOOM",
    "MIN_ZOOM",
    "ViewTransform",
    "device_to_logical",
    "logical_to_device",
    "side_by_side_hit_test",
    "side_by_side_transform",
    "widget_to_image_at_dpr",
]
