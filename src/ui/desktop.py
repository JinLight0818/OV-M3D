"""Desktop эхлүүлэхээс өмнө Python орчин болон Qt платформыг шалгана."""

import argparse
import faulthandler
import logging
import os
import shutil
import sys
from importlib import metadata
from pathlib import Path

OPENCV_DISTRIBUTIONS = (
    "opencv-python", "opencv-python-headless",
    "opencv-contrib-python", "opencv-contrib-python-headless",
)
_crash_log = None


def opencv_distributions():
    installed = {}
    for name in OPENCV_DISTRIBUTIONS:
        try:
            installed[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return installed


def _check_opencv(installed):
    if len(installed) < 2 and all(name.endswith("-headless") for name in installed):
        return True
    found = ", ".join(f"{name} {version}" for name, version in installed.items())
    print(f"OpenCV багцын зөрчил: {found}. Desktop-д ганц headless багц ашиглана.",
          file=sys.stderr)
    print(f"  python -m pip uninstall -y {' '.join(OPENCV_DISTRIBUTIONS)}", file=sys.stderr)
    print('  python -m pip install --no-deps --force-reinstall "opencv-python-headless>=4.9,<5"',
          file=sys.stderr)
    return False


def _enable_crash_log():
    global _crash_log
    if _crash_log is not None:
        return Path(_crash_log.name)
    if sys.stderr is not None:
        faulthandler.enable(all_threads=True)
    if sys.platform == "win32":
        base = Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    path = base / "OV-M3D" / "crash.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _crash_log = path.open("a", encoding="utf-8")
        faulthandler.enable(file=_crash_log, all_threads=True)
    except OSError as exc:
        print(f"Сүйрлийн бүртгэл нээсэнгүй: {exc}", file=sys.stderr)
    return path


def _diagnose(installed, platform, crash_path, export):
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Python 3.12/3.13 [export]: {'OK' if sys.version_info[:2] in ((3, 12), (3, 13)) else 'таарахгүй'}")
    print(f"OpenCV: {installed or 'багцын metadata байхгүй'}")
    print(f"Qt платформын сонголт: {platform}")
    print(f"Сүйрлийн бүртгэл: {crash_path}")
    for key in ("QT_QPA_PLATFORM", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH",
                "QT_DEBUG_PLUGINS", "XDG_SESSION_TYPE", "DISPLAY", "WAYLAND_DISPLAY"):
        print(f"{key}={os.environ.get(key, '')}")
    from PySide6.QtCore import QLibraryInfo, qVersion

    print(f"Qt {qVersion()} plugins: {QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)}")
    if sys.platform.startswith("linux"):
        import grp

        groups = set(os.getgroups()) | {os.getgid()}
        for name in ("render", "video"):
            try:
                member = grp.getgrnam(name).gr_gid in groups
            except KeyError:
                member = False
            print(f"{name}: {'гишүүн' if member else 'гишүүнчлэлгүй'}")
        nodes = sorted(Path("/dev/dri").glob("renderD*"))
        for node in nodes:
            print(f"{node}: {'хандах эрхтэй' if os.access(node, os.R_OK | os.W_OK) else 'эрх хүрэлцэхгүй'}")
        if not nodes:
            print("/dev/dri/renderD*: олдсонгүй")
    print("USB tunnel:")
    for command, package in (
        ("idevice_id", "libimobiledevice-utils"),
        ("iproxy", "libusbmuxd-tools"),
    ):
        path = shutil.which(command)
        print(f"  {command}: {path or 'байхгүй'} ({package})")
    usbmuxd_path = shutil.which("usbmuxd") or (
        "/usr/sbin/usbmuxd" if Path("/usr/sbin/usbmuxd").is_file() else None
    )
    if usbmuxd_path:
        print("  usbmuxd: идэвхтэй эсэхийг `systemctl status usbmuxd`-ээр шалгана")
    else:
        print("  usbmuxd: олдсонгүй (sudo apt install usbmuxd)")
    try:
        from src.media.devices import list_video_devices

        devices = list_video_devices()
        print(f"Video devices: {len(devices)}")
        for device in devices:
            print(f"  {device.label}")
    except (ImportError, OSError) as exc:
        print(f"Video devices: {exc}", file=sys.stderr)
    print("HUD timings: capture, detector, depth, measure, render, end-to-end")
    print("Timings are logged every 30 HUD updates; GPU fallback reason is kept in the status bar.")
    try:
        from src.models.runtime import get_core

        print(f"OpenVINO available_devices: {get_core().available_devices}")
    except (ImportError, RuntimeError, OSError) as exc:
        print(f"OpenVINO: {exc}", file=sys.stderr)
        return 1
    if export and sys.version_info[:2] not in ((3, 12), (3, 13)):
        return 2
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="OV-M3D desktop")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="Тохиргоо, Qt, OpenVINO шалгана.")
    mode.add_argument("--diagnose", action="store_true", help="Орчин, Qt, OpenVINO төхөөрөмжийг хэвлэнэ.")
    parser.add_argument("--gui", action="store_true", help="Self-test-ийг бодит Qt платформ дээр ажиллуулна.")
    parser.add_argument("--platform", choices=("auto", "xcb", "wayland"), default="auto")
    parser.add_argument("--export", action="store_true", help="Оношилгоонд хөрвүүлэх Python хувилбарыг шалгана.")
    args = parser.parse_args(argv)
    if args.gui and not args.self_test:
        parser.error("--gui сонголтыг --self-test-тэй хэрэглэнэ.")
    if args.export and not args.diagnose:
        parser.error("--export сонголтыг --diagnose-той хэрэглэнэ.")

    crash_path = _enable_crash_log()
    installed = opencv_distributions()
    valid = _check_opencv(installed)
    if args.diagnose:
        return _diagnose(installed, args.platform, crash_path, args.export) or (0 if valid else 2)
    if not valid:
        return 2
    if args.self_test and not args.gui:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    elif args.platform != "auto":
        os.environ["QT_QPA_PLATFORM"] = args.platform

    # cv2-ийн configure хэсэг Qt 5-ийн plugin замыг тохируулж болдог.
    plugin = "QT_QPA_PLATFORM_PLUGIN_PATH"
    configured_plugin_path = os.environ.get(plugin)
    import cv2

    if os.environ.get(plugin) != configured_plugin_path:
        os.environ.pop(plugin, None)
        if configured_plugin_path:
            os.environ[plugin] = configured_plugin_path
    if args.self_test:
        print(f"SELF-TEST OpenCV: {cv2.__version__}")

    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    from src.ui.main_window import MainWindow, self_test

    QCoreApplication.setApplicationName("OV-M3D")
    logging.basicConfig(level=logging.INFO)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    if args.self_test:
        platform = app.platformName()
        if args.gui and platform in ("offscreen", "minimal", "minimalegl"):
            print(f"SELF-TEST FAIL: GUI шаардлагатай, Qt платформ={platform}", file=sys.stderr)
            return 2
        print(f"SELF-TEST Qt: {platform}")
        return self_test()
    window = MainWindow()
    app.aboutToQuit.connect(window.shutdown)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
