#!/usr/bin/env python3
"""Run the real PySide6 MainWindow (offscreen) on a real video and record QA metrics.

Uses the production worker threads, detector/depth OpenVINO models, frame pairing
cache, measurement status pipeline and video recorder. Offscreen only: this is not
a physical display/camera validation.
"""

import json
import resource
import sys
import time
from argparse import ArgumentParser
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.scale_calibration import load_profile
from src.ui.main_window import MainWindow


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=26.0)
    parser.add_argument("--intrinsics", default="517.3,516.5,318.6,255.3",
                        help="fx,fy,cx,cy (TUM freiburg1 default)")
    args = parser.parse_args()
    video = args.video.resolve()
    if not video.is_file():
        parser.error(f"Видео байхгүй: {video}")
    app = QApplication.instance() or QApplication([])
    started = time.monotonic()
    settings = QSettings("/tmp/opencode/ui_video_check.ini", QSettings.Format.IniFormat)
    window = MainWindow(settings=settings)
    window.resize(1400, 900)
    window.show()
    app.processEvents()
    window.controls.set_detector_interval(1)
    window.controls.set_depth_interval(1)
    window._on_detector_interval(1)
    window._on_depth_interval(1)
    window._apply_profile_preset("accurate")
    fx, fy, cx, cy = (float(value) for value in args.intrinsics.split(","))
    loaded_profile = load_profile(args.profile) if args.profile else None
    state = {
        "objects_seen": 0, "max_objects": 0, "paired_frames": set(),
        "statuses": {}, "predicted_positions": 0,
        "first_detection_s": None, "first_measurement_s": None,
        "first_model_loaded_s": None, "profile_applied": False,
    }
    window.detector.model_loaded.connect(
        lambda _info: state.__setitem__(
            "first_model_loaded_s",
            state["first_model_loaded_s"] or round(time.monotonic() - started, 3)))

    def poll():
        now = round(time.monotonic() - started, 3)
        if window._pair_result is not None:
            state["paired_frames"].add(window._pair_result[0])
            state["first_measurement_s"] = state["first_measurement_s"] or now
        if window.objects:
            state["first_detection_s"] = state["first_detection_s"] or now
            state["max_objects"] = max(state["max_objects"], len(window.objects))
            for obj in window.objects:
                status = str(obj.get("status", ""))
                state["statuses"][status] = state["statuses"].get(status, 0) + 1
                if obj.get("stale"):
                    state["predicted_positions"] += 1
        if (not state["profile_applied"] and loaded_profile is not None
                and window.current_frame is not None
                and window._profile_key is not None):
            profile = replace(loaded_profile, source=window.source_ref,
                              resolution=f"{window.current_frame.shape[1]}x"
                                         f"{window.current_frame.shape[0]}")
            state["profile_applied"] = bool(window._apply_scale_profile(profile))
        if now >= args.duration:
            finish()
            return
        QTimer.singleShot(100, poll)

    def finish():
        def timing(name):
            summary = window._timing_series[name].summary()
            return {"count": summary.count, "mean_ms": round(summary.mean_ms, 2),
                    "p95_ms": round(summary.p95_ms, 2)}
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        elapsed_at_finish = round(time.monotonic() - started, 3)
        record = window._snapshot_record()
        pre_interaction = {
            "duration_actual_s": elapsed_at_finish,
            "frames_displayed": int(window.current_frame_index + 1),
            "display_fps": round(float(window.fps), 2),
            "source_fps": round(float(window._source_fps or 0.0), 2),
            "dropped_frames": int(window._dropped_frames),
            "depth_frame_index": window.depth_frame_index,
            "detection_frame_index": window.detection_frame_index,
            "paired_index": (window._pair_result[0] if window._pair_result else None),
            "objects_current": len(window.objects),
            "snapshot_status": record.get("measurement_status"),
            "snapshot_unit": record.get("unit"),
            "snapshot_profile_id": record.get("profile_id"),
            "timings": {name: timing(name) for name in (
                "capture", "detector", "depth", "measure", "render", "end_to_end")},
        }
        # Interaction checks: pause/resume, seek, step on real video source.
        interaction = {}
        if window.capture is not None:
            window._on_play_pause()
            interaction["paused_after_toggle"] = bool(window.capture.paused)
            window._on_play_pause()
            interaction["playing_after_resume"] = not bool(window.capture.paused)
            window.capture.pause()
            window._on_seek(0)
            interaction["seek0_requested"] = True
            app.processEvents()
            time.sleep(0.4)
            app.processEvents()
            interaction["frame_after_seek0"] = int(window.current_frame_index)
            window.capture.request_step(1)
            app.processEvents()
            time.sleep(0.3)
            app.processEvents()
            interaction["frame_after_step"] = int(window.current_frame_index)
        report = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "video": str(video.relative_to(ROOT)) if video.is_relative_to(ROOT) else str(video),
            "video_bytes": video.stat().st_size,
            "interface": "PySide6 MainWindow offscreen (real workers/models, not physical display)",
            "duration_requested_s": args.duration,
            "first_model_loaded_s": state["first_model_loaded_s"],
            "first_measurement_s": state["first_measurement_s"],
            **pre_interaction,
            "paired_frames_count": len(state["paired_frames"]),
            "measurement_fps_estimate": round(
                len(state["paired_frames"]) / max(1e-6, elapsed_at_finish), 2),
            "objects_max": state["max_objects"],
            "status_counts_sampled": state["statuses"],
            "stale_object_samples": state["predicted_positions"],
            "profile_applied": state["profile_applied"],
            "profile_id": (window.scale_profile.calibration_id
                           if window.scale_profile is not None else None),
            "profile_scale": window.depth_scale, "profile_shift_m": window._depth_shift,
            "detector_device": window._detector_device,
            "depth_device": window._depth_device,
            "detector_fallback": window._detector_fallback_reason,
            "depth_fallback": window._depth_fallback_reason,
            "frame_age_ms": round(float(window._frame_age_ms), 2),
            "rss_peak_mb": round(rss_mb, 1),
            "interaction": interaction,
            "closed": None,
        }
        window.shutdown()
        window.close()
        app.processEvents()
        report["closed"] = (window.capture is None
                            or not window.capture.isRunning())
        report["threads_stopped"] = not any(
            worker.isRunning() for worker in (window.detector, window.depth))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        app.quit()

    window._on_intrinsics(fx, fy, cx, cy)
    window._on_intrinsics_lock(True)
    window.open_video(video)
    QTimer.singleShot(200, poll)
    app.exec()


if __name__ == "__main__":
    main()
