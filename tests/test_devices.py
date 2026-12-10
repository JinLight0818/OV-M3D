"""Sysfs camera naming; no hardware access."""

from pathlib import Path

from src.media.devices import fallback_video_devices, list_video_devices


def _make_device(root: Path, index: int, name: str | None):
    directory = root / f"video{index}"
    directory.mkdir()
    if name is not None:
        (directory / "name").write_text(name + "\n", encoding="utf-8")


def test_sysfs_names_are_read_in_index_order(tmp_path):
    _make_device(tmp_path, 2, "USB Camera")
    _make_device(tmp_path, 0, "Integrated Camera")
    devices = list_video_devices(tmp_path, platform="linux")
    assert [device.index for device in devices] == [0, 2]
    assert devices[0].name == "Integrated Camera"
    assert devices[0].path == "/dev/video0"
    assert devices[0].from_sysfs is True
    assert devices[1].label == "2: USB Camera (/dev/video2)"


def test_missing_name_uses_numeric_fallback(tmp_path):
    _make_device(tmp_path, 1, None)
    devices = list_video_devices(tmp_path, platform="linux")
    assert devices[0].name == "Камер 1"
    assert devices[0].label == "1: Камер 1 (/dev/video1)"


def test_no_sysfs_uses_bounded_numeric_fallback(tmp_path):
    devices = list_video_devices(tmp_path / "missing", platform="linux", count=3)
    assert [device.index for device in devices] == [0, 1, 2]
    assert all(not device.from_sysfs for device in devices)
    assert fallback_video_devices(2)[1].label == "1: Камер 1"


def test_windows_returns_numeric_fallback_without_sysfs(tmp_path):
    devices = list_video_devices(tmp_path, platform="win32", count=2)
    assert [device.index for device in devices] == [0, 1]
    assert devices[0].path == "video0"
    assert not devices[0].from_sysfs
