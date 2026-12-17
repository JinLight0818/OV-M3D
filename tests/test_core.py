"""Төхөөрөмж шаардахгүй геометр, шүүлтүүр, багц ба мэдрэгчийн нэгтгэлийн сорил."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from src.geometry.spatial_3d import (
    Intrinsics,
    Measurement,
    TrackSmoother,
    back_project,
    distance_3d,
    measure_object,
    measure_points,
    sample_point_depth,
)
from src.sensor.esp32_tof import Packet, SerialReader, ToFFusion, parse_packet

CAMERA = Intrinsics(100.0, 120.0, 50.0, 50.0)


def test_pinhole_projection_and_distances():
    assert back_project(60, 38, 2, CAMERA) == pytest.approx((0.2, -0.2, 2))
    depth = np.full((100, 100), 2.0)
    obj = measure_object(depth, [50, 32, 70, 44], CAMERA)
    assert (obj.width_cm, obj.height_cm) == pytest.approx((40, 20))
    assert obj.distance_m == pytest.approx(math.sqrt(4.08))
    other = measure_object(depth, [60, 44, 80, 56], CAMERA)
    assert distance_3d(obj, other) == pytest.approx(math.hypot(.2, .2))


def test_foreground_and_missing_depth():
    depth = np.full((100, 100), 6.0)
    depth[34:66, 34:66] = 1.0
    depth[40:45, 43:46] = np.nan
    assert measure_object(depth, [10, 10, 90, 90], CAMERA).z == 1
    depth[33:67, 33:67] = -1
    assert measure_object(depth, [10, 10, 90, 90], CAMERA) is None
    assert measure_object(depth, [-20, 5, -10, 10], CAMERA) is None


def test_point_measurement():
    depth = np.full((100, 100), 2.0, np.float32)
    assert sample_point_depth(depth, 60, 38) == pytest.approx(2)
    pair = measure_points(depth, (60, 38), (80, 58), CAMERA)
    assert (pair.a.x, pair.a.y, pair.a.z) == pytest.approx((0.2, -0.2, 2))
    assert (pair.b.x, pair.b.y, pair.b.z) == pytest.approx((0.6, 2 / 15, 2))
    assert pair.a.distance_m == pytest.approx(math.sqrt(4.08))
    assert pair.distance_m == pytest.approx(math.hypot(.4, 1 / 3))
    assert (pair.delta_x_m, pair.delta_y_m, pair.delta_z_m) == pytest.approx((.4, 1 / 3, 0))


def test_point_depth_rejects_invalid_patch():
    depth = np.full((20, 20), 2.0, np.float32)
    depth[9:12, 9:12] = np.nan
    assert sample_point_depth(depth, 10, 10, radius=1) is None
    assert measure_points(depth, (10, 10), (1, 1), CAMERA, radius=1) is None
    depth[0, 0] = np.nan
    assert sample_point_depth(depth, 0, 0, radius=0) is None
    assert sample_point_depth(depth, 25, 25) is None
    depth[5, 5] = 10
    assert sample_point_depth(depth, 5, 5, radius=1) == pytest.approx(2)


def test_point_measurement_validation():
    depth = np.zeros((5, 5), np.float32)
    for call in (
        lambda: sample_point_depth(np.zeros((5, 5, 3)), 1, 1),
        lambda: sample_point_depth(depth, 1, 1, radius=-1),
        lambda: sample_point_depth(depth, 1, 1, percentile=101),
        lambda: sample_point_depth(depth, 1, 1, min_valid=1.1),
        lambda: measure_points(depth, (1, 2, 3), (1, 1), CAMERA),
        lambda: measure_points(depth, (float("nan"), 1), (1, 1), CAMERA),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("method", ["ema", "kalman"])
def test_track_smoother_keeps_tracks_separate(method):
    smoother = TrackSmoother(method=method, alpha=0.25, process_noise=0.0, measurement_noise=0.1)
    first = Measurement(0, 0, 1, 1, 10, 20)
    second = Measurement(0, 0, 3, 3, 30, 60)
    assert smoother.update(1, first) == first
    assert smoother.update(2, second) == second
    observed = smoother.update(1, second)
    expected = 1.5 if method == "ema" else 2.0
    assert observed.z == pytest.approx(expected)
    assert observed.distance_m == observed.z
    assert observed.width_cm == pytest.approx(expected * 10)
    assert observed.height_cm == pytest.approx(expected * 20)
    smoother.retain([2])
    assert smoother.update(1, first) == first
    smoother.clear()
    assert smoother.update(2, first) == first
    smoother.reset()
    assert smoother.update(2, second) == second


def test_single_zone_parallax_and_last_good_scale():
    depth = np.full((100, 100), 3.0)
    # Мэдрэгч камерын баруун талд арван сантиметр, доор таван сантиметрт байна.
    depth[53, 55] = 1.0
    packet = Packet("VL53L1X", 1, 500, (2000,), (0,), 10)
    fusion = ToFFusion(dx_m=0.10, dy_m=0.05)
    assert fusion.update(depth, packet, CAMERA)
    assert fusion.scale == 2
    assert not fusion.update(depth, packet, CAMERA)
    bad = replace(packet, seq=2, mm=(500,), status=(4,))
    assert not fusion.update(depth, bad, CAMERA)
    assert not fusion.update(depth, None, CAMERA)
    assert (fusion.scale, fusion.shift) == (2, 0)
    assert fusion.apply(depth)[50, 50] == 6


def test_grid_recovers_affine_fit_and_rejects_bad_frame():
    fusion = ToFFusion()
    depth = np.zeros((100, 100))
    slopes = ((np.arange(8) + .5) / 4 - 1) * math.tan(math.pi / 8)
    distances = []
    for row, ry in enumerate(slopes):
        for col, rx in enumerate(slopes):
            v = round(50 + 120 * ry)
            u = round(50 + 100 * rx)
            z = 1 + (8 * row + col) / 100
            depth[v, u] = z
            distances.append(round(1000 * (1.2 * z + 0.15)))
    packet = Packet("VL53L5CX", 1, 1000, tuple(distances), (0,) * 64, 11)
    assert fusion.update(depth, packet, CAMERA)
    assert (fusion.scale, fusion.shift) == pytest.approx((1.2, 0.15))
    # Нэг бүсийн status хүчингүй бол бусад 63 хүчинтэй бүсээр үргэлжлүүлнэ.
    damaged = replace(packet, seq=2, status=(0,) * 63 + (255,))
    assert fusion.update(depth, damaged, CAMERA)
    assert fusion.valid_zones == 63 and fusion.total_zones == 64
    assert (fusion.scale, fusion.shift) == pytest.approx((1.2, 0.15))
    # Хүчинтэй бүс хангалтгүй бол татгалзана.
    too_few = replace(packet, seq=3, status=(0,) * 5 + (255,) * 59)
    assert not fusion.update(depth, too_few, CAMERA)
    assert "хүрэлцэхгүй" in fusion.last_reject_reason
    # Хуучин/давхардсан seq татгалзана.
    assert not fusion.update(depth, replace(packet, seq=1), CAMERA)
    assert not fusion.update(depth, replace(packet, seq=2), CAMERA)
    assert not fusion.update(np.ones_like(depth), replace(packet, seq=4), CAMERA)
    assert (fusion.scale, fusion.shift) == pytest.approx((1.2, 0.15))
    assert np.isnan(fusion.apply(depth)[0, 0])


def test_received_packet_shape_and_age():
    raw = {"v": 1, "sensor": "VL53L1X", "seq": 8, "t_ms": 500, "mm": [2000], "status": [0]}
    p = parse_packet(json.dumps(raw).encode(), received_at=12.0)
    assert p.mm == (2000,)
    for update in ({"mm": [1, 2]}, {"sensor": "VL53L5CX"}, {"status": [False]}, {"v": 2}):
        with pytest.raises(ValueError):
            parse_packet(json.dumps(raw | update).encode(), 12)
    reader = SerialReader(max_age_s=0.15)
    reader._queue.extend([p, replace(p, seq=9, received_at=12.10)])
    assert reader.latest(12.02) is p
    assert reader.latest(12.11).seq == 9
    assert reader.latest(13) is None


def test_reader_without_hardware():
    reader = SerialReader(port="/эх-үүсвэргүй/мэдрэгч").start()
    reader.close()
    assert reader.latest() is None


def test_tof_coefficient_age_and_stale_apply():
    fusion = ToFFusion(max_age_s=1.0)
    depth = np.full((100, 100), 3.0)
    depth[50, 50] = 1.0
    packet = Packet("VL53L1X", 1, 500, (2000,), (0,), 10)
    assert fusion.update(depth, packet, CAMERA, now=100.0)
    assert fusion.scale == pytest.approx(2.0)
    assert fusion.coefficient_age_s(now=100.4) == pytest.approx(0.4)
    assert not fusion.is_stale(now=100.9)
    assert fusion.is_stale(now=102.0)
    # Хуучирсан коэффициентийг хэрэглэхгүй: raw гүн буцна.
    np.testing.assert_allclose(fusion.apply(depth, now=102.0)[20, 20], 3.0)
    np.testing.assert_allclose(fusion.apply(depth, now=100.5)[20, 20], 6.0)
    np.testing.assert_allclose(
        fusion.apply(depth, now=102.0, allow_stale=True)[20, 20], 6.0)
    fusion.reset()
    assert not fusion.calibrated
    np.testing.assert_allclose(fusion.apply(depth, now=102.0)[20, 20], 3.0)


def test_tof_huber_rejects_single_outlier_zone():
    fusion = ToFFusion()
    depth = np.zeros((100, 100))
    slopes = ((np.arange(8) + .5) / 4 - 1) * math.tan(math.pi / 8)
    distances = []
    for row, ry in enumerate(slopes):
        for col, rx in enumerate(slopes):
            v = round(50 + 120 * ry)
            u = round(50 + 100 * rx)
            z = 1 + (8 * row + col) / 100
            depth[v, u] = z
            mm = 1000 * (1.2 * z + 0.15)
            if row == 0 and col == 0:
                mm += 900.0  # нэг бүсийн outlier
            distances.append(round(mm))
    packet = Packet("VL53L5CX", 1, 1000, tuple(distances), (0,) * 64, 11)
    assert fusion.update(depth, packet, CAMERA)
    assert fusion.scale == pytest.approx(1.2, abs=0.03)
    assert fusion.shift == pytest.approx(0.15, abs=0.04)
    assert fusion.residual_rms_m < 0.05
    assert fusion.condition_number < 100


def test_tof_rejects_bad_constructor_and_range():
    with pytest.raises(ValueError):
        ToFFusion(max_age_s=0)
    with pytest.raises(ValueError):
        ToFFusion(min_range_m=2.0, max_range_m=1.0)
    fusion = ToFFusion(min_range_m=0.1, max_range_m=2.0)
    depth = np.full((100, 100), 3.0)
    packet = Packet("VL53L1X", 1, 500, (3500,), (0,), 10)
    assert not fusion.update(depth, packet, CAMERA)
    assert "мужаас" in fusion.last_reject_reason
