"""Offscreen desktop smoke test: image, ruler, side-by-side, settings, close."""

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import pytest

from src.ui.main_window import MainWindow
from src.ui.worker import DepthWorker, DetectorWorker, Generation


class StubDetector:
    device_label = "CPU (Stub)"

    def __init__(self):
        self.prompts = ("cup",)
        self.calls = []
        self.reset_calls = 0

    def detect(self, frame, track=True):
        self.calls.append((frame.shape, track, tuple(self.prompts)))
        return [SimpleNamespace(track_id=1, label="cup",
                                box=(20.0, 20.0, 100.0, 100.0),
                                confidence=0.9)]

    def reset(self):
        self.reset_calls += 1

    def set_prompts(self, words):
        self.prompts = tuple(words)


class StubDepth:
    device = "CPU (Stub)"

    def __init__(self):
        self.calls = []
        self.reset_calls = 0

    def estimate(self, frame, index, fx):
        self.calls.append((frame.shape, index, fx))
        return np.full(frame.shape[:2], 1.5, np.float32)

    def reset(self):
        self.reset_calls += 1


@pytest.fixture(scope="session")
def app():
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
    return instance


def wait_until(app, predicate, timeout=4.0):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        QTest.qWait(10)
    return False


def test_main_window_smoke(tmp_path, app):
    image_path = tmp_path / "smoke.png"
    image = np.full((120, 160, 3), 90, np.uint8)
    cv2.rectangle(image, (20, 20), (100, 100), (180, 180, 180), -1)
    assert cv2.imwrite(str(image_path), image)

    generation = Generation()
    stub_detector = StubDetector()
    stub_depth = StubDepth()
    detector = DetectorWorker({}, generation,
                              detector_factory=lambda config: stub_detector)
    depth = DepthWorker({}, generation,
                        depth_factory=lambda config: stub_depth)
    config = {
        "detector": {"confidence": 0.1, "prompts": ["cup"],
                     "ir_path": "models/detector.xml"},
        "depth": {"device": "CPU", "depth_scale": 1.0,
                  "ir_path": "models/depth.xml"},
        "sampling": {"fraction": 0.38, "percentile": 30},
        "smoothing": {"method": "ema", "alpha": 0.35},
        "bev_range_m": 4.0,
        "proximity_warning_m": 0.30,
    }
    window = MainWindow(config=config, detector_worker=detector,
                        depth_worker=depth, generation=generation)
    window.resize(1100, 780)
    window.show()
    app.processEvents()
    try:
        window.open_image(str(image_path))
        assert wait_until(app, lambda: window.current_frame is not None)
        assert wait_until(app, lambda: window.raw_depth is not None)
        assert wait_until(app, lambda: bool(window.objects))
        assert window.intrinsics is not None
        assert window.intrinsics.width == 160
        assert window.intrinsics.height == 120

        # Ruler A → B on the still image.
        window.controls.measurement_mode_combo.setCurrentText("Ruler")
        app.processEvents()
        viewport = window.viewport
        assert viewport.transform is not None
        a = viewport.transform.image_to_widget(40, 60)
        b = viewport.transform.image_to_widget(120, 60)
        assert a is not None and b is not None
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(a[0]), round(a[1])))
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(b[0]), round(b[1])))
        app.processEvents()
        assert len(viewport.ruler_measurements) == 1

        # Side-by-side rendering and mapping.
        window.controls.visual_mode_combo.setCurrentText("Side-by-Side")
        app.processEvents()
        assert viewport.mode == "Side-by-Side"
        assert viewport.canvas is not None
        assert viewport.canvas.shape[1] == 2 * window.current_frame.shape[1]

        # Ruler also works on the depth half of the side-by-side canvas.
        width = window.current_frame.shape[1]
        c = viewport.transform.image_to_widget(width + 40, 60)
        d = viewport.transform.image_to_widget(width + 120, 60)
        assert c is not None and d is not None
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(c[0]), round(c[1])))
        QTest.mouseClick(viewport, Qt.LeftButton, pos=QPoint(round(d[0]), round(d[1])))
        app.processEvents()
        assert len(viewport.ruler_measurements) == 2

        # Manual intrinsics refresh on the cached frame.
        window.controls.fx_spin.setValue(111.0)
        window.controls.intrinsics_apply_button.click()
        app.processEvents()
        assert window.intrinsics.fx == pytest.approx(111.0)
        assert window.intrinsics_locked is True

        # Prompt change must be applied inside the worker and re-run the still frame.
        before_calls = len(stub_detector.calls)
        window.controls.prompts_edit.setText("cup, phone")
        window.controls.prompt_apply_button.click()
        assert wait_until(app, lambda: stub_detector.prompts == ("cup", "phone"))
        assert wait_until(app, lambda: len(stub_detector.calls) > before_calls)
        assert window.generation.current() > 0

        # Background snapshot/CSV export; no GUI-thread file write.
        window.output_dir = tmp_path
        window.controls.set_output_dir(tmp_path)
        window.controls.snapshot_button.click()
        assert wait_until(app, lambda: any(tmp_path.glob("*.png")))
        assert wait_until(app, lambda: any(tmp_path.glob("*.json")))
        window.controls.csv_button.click()
        assert wait_until(app, lambda: any(tmp_path.glob("*.csv")))
        assert any(path.read_bytes().startswith(b"\xef\xbb\xbf")
                   for path in tmp_path.glob("*.csv"))

        # Record the current processed canvas through WriterWorker.
        window.controls.record_button.click()
        QTest.qWait(30)
        window.controls.record_button.click()
        assert wait_until(app, lambda: any(tmp_path.glob("*.mp4")))
    finally:
        window.shutdown()
        window.close()
        app.processEvents()

    assert detector.isRunning() is False
    assert depth.isRunning() is False
