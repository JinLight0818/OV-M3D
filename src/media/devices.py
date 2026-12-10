"""Linux video device discovery for the camera picker."""

import sys
from dataclasses import dataclass
from pathlib import Path

VIDEO_SYSFS = Path("/sys/class/video4linux")
FALLBACK_CAMERA_COUNT = 10


@dataclass(frozen=True)
class VideoDevice:
    """A camera index and the best human-readable name we can obtain."""

    index: int
    name: str
    path: str
    from_sysfs: bool = False

    @property
    def label(self) -> str:
        if self.from_sysfs:
            return f"{self.index}: {self.name} ({self.path})"
        return f"{self.index}: {self.name}"


def fallback_video_devices(count: int = FALLBACK_CAMERA_COUNT) -> tuple[VideoDevice, ...]:
    count = max(1, int(count))
    return tuple(
        VideoDevice(index, f"Камер {index}", f"video{index}", False)
        for index in range(count)
    )


def list_video_devices(
    sysfs_root: Path | str = VIDEO_SYSFS,
    *,
    platform: str | None = None,
    count: int = FALLBACK_CAMERA_COUNT,
) -> tuple[VideoDevice, ...]:
    """List video devices, preferring sysfs names on Linux.

    On non-Linux systems, or when sysfs has no entries, return a bounded numeric
    fallback so the picker can still select a camera index. This function never
    opens a device and never calls udev/v4l2 utils.
    """
    platform = sys.platform if platform is None else str(platform)
    if not platform.startswith("linux"):
        return fallback_video_devices(count)
    root = Path(sysfs_root)
    try:
        entries = list(root.glob("video*"))
    except OSError:
        entries = []
    devices = []
    for entry in entries:
        suffix = entry.name.removeprefix("video")
        if not suffix.isdigit():
            continue
        index = int(suffix)
        name = ""
        try:
            name = entry.joinpath("name").read_text(
                encoding="utf-8", errors="replace"
            ).strip()
        except OSError:
            pass
        if not name:
            name = f"Камер {index}"
        devices.append(VideoDevice(index, name, f"/dev/video{index}", True))
    devices.sort(key=lambda item: item.index)
    return tuple(devices) if devices else fallback_video_devices(count)
