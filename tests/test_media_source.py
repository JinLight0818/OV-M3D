"""Зураг, видео, камерын нэгдсэн эх сурвалж ба intrinsics-ийг шалгана."""

import ast
import time
from math import radians, tan
from pathlib import Path
from threading import get_ident

import cv2
import numpy as np
import pytest
from PIL import Image

from src.media import media_source
from src.media.media_source import (
    CameraSource,
    Frame,
    ImageSource,
    IntrinsicsError,
    MediaError,
    VideoSource,
    open_media_source,
    read_image,
    redact_stream_url,
    resolve_intrinsics,
)

CALIBRATION = {
    "calibrated": True,
    "width": 640,
    "height": 480,
    "fx": 600.0,
    "fy": 610.0,
    "cx": 319.5,
    "cy": 239.5,
    "distortion": [0.1, 0.0, 0.0, 0.0, 0.0],
}


def make_video(path, frames=10, fps=25, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened()
    for index in range(frames):
        frame = np.zeros((size[1], size[0], 3), np.uint8)
        frame[:] = (index * 10, index * 5, index * 3)
        writer.write(frame)
    writer.release()


def test_frame_discontinuity_default():
    frame = Frame(np.zeros((2, 2, 3), np.uint8), 0, 0.0)
    assert frame.discontinuity is False


def test_image_reads_rgba_as_three_channel_bgr(tmp_path):
    path = tmp_path / "alpha.png"
    rgba = np.zeros((20, 30, 4), np.uint8)
    rgba[:, :, 0] = 10
    rgba[:, :, 1] = 20
    rgba[:, :, 2] = 30
    rgba[:, :, 3] = 128
    assert cv2.imwrite(str(path), rgba)
    image = read_image(path)
    assert image.shape == (20, 30, 3)
    assert image[0, 0].tolist() == [10, 20, 30]


def test_image_honours_exif_orientation(tmp_path):
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    assert read_image(path).shape == (40, 20, 3)
    source = ImageSource(path)
    source.open()
    frame = source.read()
    assert frame.bgr.shape == (40, 20, 3)
    assert frame.bgr.ndim == 3 and frame.bgr.shape[2] == 3
    assert source.intrinsics.origin == "fallback"
    assert frame.discontinuity is True
    assert source.read() is None
    again = source.seek(0)
    assert again.index == 0 and again.discontinuity is True
    stepped = source.step(0)
    assert stepped.index == 0 and stepped.discontinuity is True
    assert source.seek(1) is None
    source.release()


def test_image_and_video_missing_file(tmp_path):
    with pytest.raises(MediaError):
        ImageSource(tmp_path / "missing.png").open()
    with pytest.raises(MediaError):
        VideoSource(tmp_path / "missing.mp4").open()


def test_video_read_seek_step_and_eof(tmp_path):
    path = tmp_path / "clip.avi"
    make_video(path, frames=10, fps=25)
    source = VideoSource(path)
    assert source.kind == "video"
    assert source.is_live is False
    source.open()
    assert source.frame_count == 10
    assert source.fps == pytest.approx(25, abs=1)
    first = source.read()
    assert first.index == 0
    assert first.discontinuity is True
    assert first.timestamp_s == pytest.approx(0)
    second = source.read()
    assert second.index == 1
    assert second.discontinuity is False
    jumped = source.seek(5)
    assert jumped.index == 5
    assert jumped.discontinuity is True
    assert jumped.bgr.mean(axis=(0, 1)) == pytest.approx((50, 25, 15), abs=10)
    back = source.step(-1)
    assert back.index == 4
    assert back.discontinuity is True
    assert back.bgr.mean(axis=(0, 1)) == pytest.approx((40, 20, 10), abs=10)
    forward = source.step(1)
    assert forward.index == 5
    assert forward.discontinuity is True
    last = source.seek(9)
    assert last.index == 9
    assert source.read() is None
    rewound = source.seek(0)
    assert rewound.index == 0
    assert rewound.discontinuity is True
    following = source.read()
    assert following.index == 1
    assert following.discontinuity is False
    assert source.seek(-1) is None
    assert source.seek(10) is None
    source.release()
    with pytest.raises(MediaError):
        source.read()


def test_external_sources_default_to_no_undistort(tmp_path):
    image_path = tmp_path / "still.png"
    assert cv2.imwrite(str(image_path), np.zeros((48, 64, 3), np.uint8))
    image = ImageSource(image_path)
    video = VideoSource(tmp_path / "missing.mp4")
    assert image.apply_undistort is False
    assert image.apply_calibration is False
    assert video.apply_undistort is False
    assert video.apply_calibration is False


def test_resolve_matching_calibration_scales_uniformly():
    k = resolve_intrinsics(CALIBRATION, 1280, 960)
    assert k.origin == "calibration"
    assert k.calibrated is True
    assert (k.fx, k.fy) == pytest.approx((1200, 1220))
    assert (k.cx, k.cy) == pytest.approx((639.5, 479.5))
    assert k.distortion == (0.1, 0.0, 0.0, 0.0, 0.0)
    assert (k.width, k.height) == (1280, 960)


def test_resolve_mismatched_aspect_uses_fallback_fov():
    k = resolve_intrinsics(CALIBRATION, 1280, 720)
    expected = 1280 / (2 * tan(radians(60) / 2))
    assert k.origin == "fallback"
    assert k.calibrated is False
    assert (k.fx, k.fy) == pytest.approx((expected, expected))
    assert (k.cx, k.cy) == pytest.approx((640, 360))
    assert k.distortion == ()
    disabled = resolve_intrinsics(CALIBRATION, 1280, 960, apply_calibration=False)
    assert disabled.origin == "fallback"
    assert disabled.fx == pytest.approx(expected)
    assert (disabled.cx, disabled.cy) == pytest.approx((640, 480))


def test_resolve_intrinsics_fallback_and_errors():
    fallback = resolve_intrinsics(None, 100, 50)
    expected = 100 / (2 * tan(radians(60) / 2))
    assert (fallback.fx, fallback.fy) == pytest.approx((expected, expected))
    assert (fallback.cx, fallback.cy) == pytest.approx((50, 25))
    with pytest.raises(IntrinsicsError):
        resolve_intrinsics(None, 100, 50, allow_fallback=False)
    with pytest.raises(IntrinsicsError):
        resolve_intrinsics(CALIBRATION, 100, 100, allow_fallback=False)
    assert resolve_intrinsics({}, 100, 100).origin == "fallback"
    bad = CALIBRATION | {"distortion": [0.1, 0.2]}
    assert resolve_intrinsics(bad, 640, 480).origin == "fallback"
    with pytest.raises(IntrinsicsError):
        resolve_intrinsics(bad, 640, 480, allow_fallback=False)
    with pytest.raises(ValueError):
        resolve_intrinsics(None, 0, 50)
    with pytest.raises(ValueError):
        resolve_intrinsics(None, 100, 50, hfov_deg=0)


def test_image_undistort_toggle(tmp_path):
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), np.zeros((48, 64, 3), np.uint8))
    source = ImageSource(path, apply_undistort=True, apply_calibration=True,
                         calibration=CALIBRATION)
    source.open()
    frame = source.read()
    assert frame.bgr.shape == (48, 64, 3)
    assert source.intrinsics.origin == "calibration"
    assert source.intrinsics.fx == pytest.approx(60)
    assert source.intrinsics.fy == pytest.approx(61)
    assert source.undistort_active is True

    plain = ImageSource(path)
    plain.open()
    plain.read()
    assert plain.intrinsics.origin == "fallback"
    assert plain.undistort_active is False
    plain.set_calibration(CALIBRATION, apply_calibration=True)
    plain.set_undistort(True)
    toggled = plain.seek(0)
    assert toggled.index == 0
    assert plain.intrinsics.origin == "calibration"
    assert plain.undistort_active is True


def test_image_undistort_is_applied_before_frame_is_returned(tmp_path):
    image = np.zeros((48, 64, 3), np.uint8)
    image[20:28, 24:40] = 255
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), image)
    source = ImageSource(path, apply_undistort=True, apply_calibration=True,
                         calibration=CALIBRATION)
    source.open()
    frame = source.read()
    assert source._maps is not None
    expected = cv2.remap(image, source._maps[0], source._maps[1],
                         cv2.INTER_LINEAR)
    np.testing.assert_array_equal(frame.bgr, expected)


def test_camera_contract_without_hardware():
    source = CameraSource(99)
    assert source.kind == "camera"
    assert source.is_live is True
    with pytest.raises(MediaError):
        source.seek(0)
    with pytest.raises(MediaError):
        source.step(1)
    with pytest.raises(ValueError):
        CameraSource(-1)
    with pytest.raises(ValueError):
        CameraSource(0, width=0)


class FakeStreamCapture:
    def __init__(self, opened=True, values=(80,), repeat=True):
        self.opened = opened
        self.values = iter(values)
        self.repeat = repeat
        self.last_value = None
        self.released = False
        self.args = None
        self.reads = 0
        self.thread_ids = set()

    def open_with_params(self, *args):
        self.thread_ids.add(get_ident())
        self.args = args
        return self

    def isOpened(self):
        self.thread_ids.add(get_ident())
        return self.opened

    def get(self, prop):
        self.thread_ids.add(get_ident())
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        self.thread_ids.add(get_ident())
        time.sleep(0.003)
        self.reads += 1
        value = next(self.values, self.last_value if self.repeat else None)
        self.last_value = value
        if value is None:
            return False, None
        return True, np.full((48, 64, 3), value, np.uint8)

    def release(self):
        self.thread_ids.add(get_ident())
        self.released = True


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.002)
    return None


def test_stream_url_uses_ffmpeg_timeout_and_fallback_intrinsics(monkeypatch):
    fake = FakeStreamCapture(values=range(100))
    monkeypatch.setattr(media_source.cv2, "VideoCapture", fake.open_with_params)
    url = "http://192.168.1.20:8080/video"
    source = CameraSource(url)
    assert source.is_stream is True
    assert source.apply_undistort is False
    assert source.apply_calibration is False
    source.open()
    try:
        assert wait_until(lambda: fake.reads >= 15)
        assert fake.args == (url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, media_source.STREAM_OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, media_source.STREAM_READ_TIMEOUT_MS,
        ])
        frame = source.read()
        assert frame.index >= 10
        assert frame.discontinuity
        assert source.intrinsics.origin == "fallback"
        assert source.intrinsics.width == 64 and source.intrinsics.height == 48
        assert source.intrinsics.cx == pytest.approx(32)
        assert source.intrinsics.cy == pytest.approx(24)
        assert source.intrinsics.fx == pytest.approx(source.intrinsics.fy)
    finally:
        source.release()
    assert fake.released is True
    assert len(fake.thread_ids) == 1
    assert get_ident() not in fake.thread_ids


def test_stream_retries_open_and_read_failures_without_resetting_tracker(monkeypatch):
    failed = FakeStreamCapture(opened=False)
    broken = FakeStreamCapture(values=(11,), repeat=False)
    recovered = FakeStreamCapture(values=(22,))
    captures = iter((failed, broken, recovered))
    monkeypatch.setattr(media_source.cv2, "VideoCapture",
                        lambda *args: next(captures).open_with_params(*args))
    monkeypatch.setattr(media_source, "STREAM_RECONNECT_DELAYS", (0.08,))
    source = CameraSource("rtsp://192.168.1.30/live")
    source.open()
    try:
        first = wait_until(source.read)
        assert first.bgr[0, 0, 0] == 11 and first.discontinuity
        assert wait_until(lambda: source.stream_state == "reconnecting")
        later = wait_until(source.read)
        assert later.bgr[0, 0, 0] == 22
        assert later.index > first.index
        assert later.timestamp_s > first.timestamp_s
        assert not later.discontinuity
        assert source.stream_state == "live"
    finally:
        source.release()
    assert failed.released and broken.released and recovered.released
    assert failed.thread_ids == broken.thread_ids == recovered.thread_ids


def test_stream_reconnects_after_repeated_identical_frames(monkeypatch):
    frozen = FakeStreamCapture(values=(15,))
    still_frozen = FakeStreamCapture(values=(15,))
    recovered = FakeStreamCapture(values=range(40, 255))
    captures = iter((frozen, still_frozen, recovered))
    monkeypatch.setattr(media_source.cv2, "VideoCapture",
                        lambda *args: next(captures).open_with_params(*args))
    monkeypatch.setattr(media_source, "STREAM_FREEZE_SECONDS", 0.06)
    monkeypatch.setattr(media_source, "STREAM_RECONNECT_DELAYS", (0.05,))
    source = CameraSource("https://example.test/live.mjpg")
    source.open()
    try:
        first = wait_until(source.read)
        assert first.bgr[0, 0, 0] == 15
        assert wait_until(lambda: source.stream_state == "frozen")
        assert wait_until(lambda: still_frozen.released)

        def recovered_frame():
            frame = source.read()
            if frame is not None and frame.bgr[0, 0, 0] >= 40:
                return frame
            return None

        later = wait_until(recovered_frame)
        assert later is not None and later.bgr[0, 0, 0] >= 40
        assert not later.discontinuity
    finally:
        source.release()
    assert frozen.released and still_frozen.released and recovered.released


def test_invalid_stream_url_and_open_media_source(monkeypatch):
    with pytest.raises(MediaError):
        CameraSource("ftp://example.test/video")
    with pytest.raises(MediaError):
        CameraSource("rtsp://user:pass@:invalid/live")
    assert isinstance(open_media_source(2), CameraSource)
    fake = FakeStreamCapture()
    monkeypatch.setattr(media_source.cv2, "VideoCapture", lambda *args, **kwargs: fake)
    source = open_media_source("https://example.test/live.mjpg")
    assert isinstance(source, CameraSource)
    assert source.is_stream is True


def test_redact_stream_url_removes_userinfo_query_and_fragment():
    assert redact_stream_url("rtsp://user:p%40ss@[::1]:8554/live?key=secret#key") == (
        "rtsp://[::1]:8554/live"
    )
    assert redact_stream_url("rtsp://[broken?secret") == ""


def test_media_source_is_decoupled_from_models_and_geometry():
    source = Path(media_source.__file__).read_text(encoding="utf-8")
    modules = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    assert not any(name.startswith(("src.models", "src.geometry")) for name in modules)


class FakeCameraCapture:
    def __init__(self, index, backend):
        self.index = index
        self.backend = backend
        self.settings = []
        self.released = False
        self.opened = True

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.settings.append((prop, value))
        return True

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        self.released = True


def test_linux_camera_uses_v4l2_mjpg_and_single_buffer(monkeypatch):
    capture = FakeCameraCapture(0, cv2.CAP_V4L2)
    calls = []

    def factory(index, backend):
        calls.append((index, backend))
        return capture

    monkeypatch.setattr(media_source.sys, "platform", "linux")
    monkeypatch.setattr(media_source.cv2, "VideoCapture", factory)
    source = CameraSource(0, width=1280, height=720)
    source.open()
    try:
        assert calls == [(0, cv2.CAP_V4L2)]
        assert (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")) in capture.settings
        assert (cv2.CAP_PROP_FRAME_WIDTH, 1280) in capture.settings
        assert (cv2.CAP_PROP_FRAME_HEIGHT, 720) in capture.settings
        assert (cv2.CAP_PROP_BUFFERSIZE, 1) in capture.settings
    finally:
        source.release()
    assert capture.released is True
