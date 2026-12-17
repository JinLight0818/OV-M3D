import subprocess
import sys

import pytest

from src.ui import desktop


@pytest.mark.parametrize("extra", ["opencv-python", "opencv-contrib-python-headless"])
def test_conflicting_opencv_exits_before_launch(monkeypatch, capsys, extra):
    versions = {"opencv-python-headless": "4.11.0", extra: "4.11.0"}

    def version(name):
        if name not in versions:
            raise desktop.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(desktop.metadata, "version", version)
    monkeypatch.setattr(desktop, "_enable_crash_log", lambda: None)
    assert desktop.main(["--self-test"]) == 2
    message = capsys.readouterr().err
    assert extra in message
    assert "--force-reinstall" in message


def test_desktop_bootstrap_leaves_native_modules_unloaded():
    subprocess.run(
        [sys.executable, "-c",
         ("import sys, src.ui.desktop; assert 'cv2' not in sys.modules; "
         "assert 'PySide6' not in sys.modules")],
        check=True,
    )
