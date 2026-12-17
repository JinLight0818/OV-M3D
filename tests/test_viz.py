"""Кадр ба хажуу хавтанг тусдаа зурах задралыг шалгана."""

import numpy as np

from src.geometry.spatial_3d import Intrinsics
from src.viz.hud_and_bev import render, render_bev, render_frame, render_sidebar


def test_render_split_matches_composite():
    frame = np.full((240, 320, 3), 45, np.uint8)
    depth = np.full((240, 320), 2.0, np.float32)
    k = Intrinsics(100.0, 120.0, 160.0, 120.0)
    objects = [{
        "track_id": 1, "label": "cup", "box": [100, 80, 140, 120],
        "xyz_m": [0.1, 0.0, 2.0], "distance_m": 2.0,
        "width_cm": 10.0, "height_cm": 8.0,
    }]
    left = render_frame(frame, k, objects, [], 0.3)
    right = render_sidebar(depth, k, objects, "mono", 30.0, "CPU", 4.0)
    composite = render(frame, depth, k, objects, [], "mono", 30.0, "CPU", 4.0, 0.3)
    assert left.shape == (240, 320, 3)
    assert right.shape == (240, 240, 3)
    assert composite.shape == (240, 560, 3)
    np.testing.assert_array_equal(composite, np.hstack((left, right)))


def test_render_split_empty_objects():
    frame = np.full((120, 160, 3), 10, np.uint8)
    depth = np.full((120, 160), np.nan, np.float32)
    k = Intrinsics(80.0, 80.0, 80.0, 60.0)
    assert render_frame(frame, k, [], [], 0.3).shape == (120, 160, 3)
    assert render_sidebar(depth, k, [], "fusion", 0.0, "GPU", 4.0).shape == (120, 240, 3)
    assert render_bev(k, [], "mono", 30.0, "CPU", 4.0, 160).shape == (200, 240, 3)


def test_render_frame_marks_predicted_box_dashed():
    frame = np.full((120, 160, 3), 10, np.uint8)
    k = Intrinsics(80.0, 80.0, 80.0, 60.0)
    objects = [{
        "track_id": 2, "label": "cup", "box": [40, 30, 100, 90],
        "xyz_m": [0.0, 0.0, 2.0], "distance_m": 2.0,
        "width_cm": 10.0, "height_cm": 8.0, "predicted": True,
    }]
    rendered = render_frame(frame, k, objects, [], 0.3)
    # PIL color "#ffd24a" appears as BGR (74, 210, 255).
    assert np.any(np.all(rendered == np.array([74, 210, 255], np.uint8), axis=2))
