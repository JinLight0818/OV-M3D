"""Объект илрүүлж, камерын координатаар байрлал, зай, хэмжээг харуулна."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import cv2
import yaml

from src.calibration.camera_calibrate import rectification
from src.cli import ArgumentParser
from src.geometry.spatial_3d import (
    STATUS_ESTIMATED,
    STATUS_INVALID,
    STATUS_VALIDATED,
    TrackSmoother,
    distance_3d,
    measure_object_detailed,
)
from src.models.depth_estimator import DepthEstimator
from src.models.detector import Detector
from src.viz.hud_and_bev import render


def save_snapshot(directory, screen, record):
    """Зураг бүрэн бичигдсэний дараа түүнд харгалзах хэмжилтийг нийтэлнэ."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base = directory / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:12])
    png, pending, output = (base.with_suffix(ext) for ext in (".png", ".tmp", ".json"))
    record = dict(record)
    record.setdefault("schema_version", 1)
    record.setdefault("ruler_measurements", [])
    try:
        if not cv2.imwrite(str(png), screen):
            raise OSError("Агшны зураг хадлагдсангүй.")
        pending.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False),
                           encoding="utf-8")
        pending.replace(output)
    except Exception:
        png.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)
        raise
    print(f"Агшны зураг ба хэмжилт хадгалагдлаа. {output}")
    return output


def measure(detections, depth, k, smoothing, sampling, *, calibrated=False,
            profile_validated=False, relative_uncertainty=0.0,
            model_uncertainty_m=0.0, usable_range_m=None,
            depth_age_frames=None, source="monocular_depth"):
    """Detections-ийг гүнээс хэмжиж, valid/invalid бүх объектыг status-тай буцаана."""
    objects, measurements, qualities = [], {}, {}
    for det in detections:
        track_id = int(det.track_id)
        detailed = measure_object_detailed(
            depth, det.box, k, **sampling, calibrated=calibrated,
            profile_validated=profile_validated,
            relative_uncertainty=relative_uncertainty)
        base = {
            "track_id": track_id, "label": det.label,
            "confidence": float(det.confidence),
            "box": list(map(float, det.box)),
            "predicted": bool(getattr(det, "predicted", False)),
            "source": source,
            "depth_age_frames": depth_age_frames,
        }
        if detailed is None:
            objects.append({
                **base,
                "xyz_m": None, "distance_m": None,
                "width_cm": None, "height_cm": None,
                "valid": False, "status": STATUS_INVALID,
                "reason": "Хүчинтэй гүний түүвэр хүрэлцэхгүй эсвэл ROI хүчингүй",
                "uncertainty_m": None, "valid_ratio": 0.0,
                "sample_count": 0, "spread_m": None,
            })
            continue
        value, quality = detailed
        m = smoothing.update(track_id, value)
        measurements[track_id] = m
        qualities[track_id] = quality
        objects.append({
            **base,
            "xyz_m": [m.x, m.y, m.z],
            "distance_m": m.distance_m, "width_cm": m.width_cm,
            "height_cm": m.height_cm,
            "valid": True, "status": quality.status, "reason": quality.reason,
            "uncertainty_m": quality.uncertainty_m,
            "uncertainty_width_cm": quality.uncertainty_width_cm,
            "uncertainty_height_cm": quality.uncertainty_height_cm,
            "valid_ratio": quality.valid_ratio,
            "sample_count": quality.sample_count,
            "spread_m": quality.spread_m,
            "depth_age_frames": depth_age_frames,
        })
    smoothing.retain([d.track_id for d in detections])
    pairs = []
    for a, b in combinations(measurements, 2):
        first, second = measurements[a], measurements[b]
        distance = distance_3d(first, second)
        qa, qb = qualities[a], qualities[b]
        status = (STATUS_VALIDATED if qa.status == STATUS_VALIDATED
                  and qb.status == STATUS_VALIDATED else STATUS_ESTIMATED)
        pairs.append({
            "ids": [a, b], "distance_m": distance,
            "uncertainty_m": float((qa.uncertainty_m ** 2 + qb.uncertainty_m ** 2) ** 0.5),
            "status": status, "valid": True,
            "reason": "" if status == STATUS_VALIDATED else (
                qa.reason if qa.status != STATUS_VALIDATED else qb.reason),
        })
    return objects, pairs


def _tof_enabled(config):
    """RGB-only production default: legacy ToF нь тодорхой enabled=true үед л ажиллана."""
    return (bool(config.get("fusion", {}).get("enabled", False))
            and bool(config.get("serial", {}).get("enabled", True)))


def run(config, source):
    camera = isinstance(source, int)
    intrinsics = yaml.safe_load(Path(config["intrinsics"]).read_text(encoding="utf-8"))
    if not intrinsics.get("calibrated", False):
        print("Камерын дотоод үзүүлэлтийг ойролцоолсон. Тоон үнэлгээний өмнө калибровк хийнэ үү.")
    with ExitStack() as stack:
        capture = cv2.VideoCapture(source)
        stack.callback(capture.release)
        if not capture.isOpened():
            raise ValueError(f"Дүрсний эх үүсвэр нээгдсэнгүй. {source}")
        if camera:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera_width"])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera_height"])
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        detector = Detector(config["detector"])
        estimator = DepthEstimator(config["depth"])
        tof_enabled = _tof_enabled(config)
        sensor = None
        fusion = None
        if tof_enabled:
            # Legacy path: зөвхөн тодорхой fusion.enabled=true үед ачаална.
            from src.sensor.esp32_tof import SerialReader, ToFFusion

            serial_config = {key: value for key, value in config["serial"].items()
                             if key != "enabled"}
            fusion_config = {key: value for key, value in config["fusion"].items()
                             if key != "enabled"}
            sensor = SerialReader(**serial_config)
            if camera:
                stack.callback(sensor.close)
                sensor.start()
            fusion = ToFFusion(**fusion_config)
        smoothing = TrackSmoother(**config["smoothing"])
        worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        stack.callback(cv2.destroyAllWindows)
        requested = camera
        mode = "mono"
        index, fps, frame_time = 0, 0.0, 0.0
        shape = None
        last_packet = None
        status = "OV-M3D"
        cv2.namedWindow(status, cv2.WINDOW_NORMAL)
        print("M — горим, P — ангилал, S — агшин хадгалах, Q — гарах.")
        while True:
            start = time.monotonic()
            ok, frame = capture.read()
            captured = time.monotonic()
            stamp = datetime.now(UTC).isoformat()
            if not ok:
                if index == 0:
                    raise ValueError("Эхний кадрыг уншиж чадсангүй.")
                break
            h, w = frame.shape[:2]
            if shape != (h, w):
                k, maps = rectification(intrinsics, w, h)
                shape = (h, w)
            if maps:
                frame = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
            packet = (sensor.latest(at=captured)
                      if tof_enabled and sensor is not None and requested else None)
            job = worker.submit(estimator.estimate, frame, index, k.fx)
            detections = detector.detect(frame)
            ai = job.result()
            if (tof_enabled and fusion is not None and packet is not last_packet
                    and index == estimator.last_frame_index):
                fusion.update(ai, packet, k)
                last_packet = packet
            actual = ("fusion" if tof_enabled and fusion is not None
                      and packet is not None and fusion.calibrated else "mono")
            if actual != mode:
                smoothing.clear()
            mode = actual
            depth = fusion.apply(ai) if actual == "fusion" else ai
            objects, pairs = measure(detections, depth, k, smoothing, config["sampling"])
            screen = render(frame, depth, k, objects, pairs, mode, fps, estimator.device,
                            config["bev_range_m"], config["proximity_warning_m"])
            cv2.imshow(status, screen)
            key = cv2.waitKey(1) & 255
            elapsed = max(1e-6, time.monotonic() - start)
            frame_time = 0.9 * frame_time + 0.1 * elapsed if frame_time else elapsed
            fps = 1 / frame_time
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(status, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("m"), ord("M")) and tof_enabled:
                requested = camera and not requested
                print("Мэдрэгчийн горим сонгов." if requested else "Дан камерын горим сонгов.")
            if key in (ord("p"), ord("P")):
                try:
                    names = input("Ангиллын нэрсийг таслалаар зааглаж оруулна уу. ")
                    prompts = [name.strip() for name in names.split(",") if name.strip()]
                    if prompts:
                        detector.set_prompts(prompts)
                        smoothing.clear()
                except (ValueError, OSError, RuntimeError, EOFError) as exc:
                    print(f"Ангилал солих хүсэлт биелсэнгүй. {exc}")
            if key in (ord("s"), ord("S")):
                record = {"timestamp_utc": stamp, "source": source, "mode": mode, "frame_index": index,
                              "objects": objects, "pairs": pairs, "calibrated": intrinsics.get("calibrated", False),
                              "intrinsics": {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy},
                              "image_size": [w, h], "prompts": list(detector.prompts),
                              "depth_device": estimator.device, "detector_device": detector.device,
                              "depth_frame_index": estimator.last_frame_index,
                              "sensor": packet.sensor if packet else None,
                              "tof_seq": packet.seq if packet else None,
                              "tof_age_ms": (captured - packet.received_at) * 1000 if packet else None,
                              "tof_status": list(packet.status) if packet else None,
                              "depth_every_n_frames": config["depth"]["depth_every_n_frames"],
                              "scale": (fusion.scale if mode == "fusion" and fusion is not None
                                        else 1.0),
                              "shift_m": (fusion.shift if mode == "fusion" and fusion is not None
                                          else 0.0)}
                save_snapshot(config["snapshot_dir"], screen, record)
            index += 1


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/default_config.yaml"),
                        help="тохиргооны файл")
    parser.add_argument("--source", help="камерын дугаар эсвэл бичлэгийн зам")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = args.source if args.source is not None else config["source"]
    if isinstance(source, str) and source.isdecimal():
        source = int(source)
    try:
        run(config, source)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Ажиллуулах үед алдаа гарлаа. {exc}\n")


if __name__ == "__main__":
    main()
