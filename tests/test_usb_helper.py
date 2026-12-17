"""USB helper shell contract; no iPhone or sudo is used."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "iphone_usb.sh"
BASH = shutil.which("bash")


def test_iphone_usb_script_syntax():
    if BASH is None or sys.platform == "win32":
        pytest.skip("bash/WSL байхгүй (Windows)")
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_iphone_usb_help_does_not_require_device():
    if BASH is None or sys.platform == "win32":
        pytest.skip("bash/WSL байхгүй (Windows)")
    result = subprocess.run(
        ["bash", str(SCRIPT), "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "Хэрэглээ" in result.stdout
    assert "4747" in result.stdout


def test_iphone_usb_never_invokes_sudo_directly():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "sudo -n" not in text
    assert "sudo apt install" in text
    # The only sudo text is a printed instruction, never a command position.
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("sudo"):
            raise AssertionError(f"script executes sudo: {line}")
