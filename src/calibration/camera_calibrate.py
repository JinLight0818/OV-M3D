"""Шатрын хөлгийн 9×6 дотоод булангаар камерын дотоод үзүүлэлтийг хэмжинэ."""

from datetime import UTC, datetime
from glob import glob
from hashlib import sha256
from json import dumps
from math import isfinite, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import yaml

from src.cli import ArgumentParser
from src.geometry.spatial_3d import Intrinsics

BOARD_INNER = (9, 6)
MIN_VIEWS = 8
BLUR_THRESHOLD = 25.0
EDGE_MARGIN_PX = 2.0


def rectification(settings, width, height):
    """Хэмжээ өөрчлөгдсөн кадрт таарах фокус, гол цэг, гажилт засах торыг гаргана."""
    sx, sy = width / settings["width"], height / settings["height"]
    k = Intrinsics(settings["fx"] * sx, settings["fy"] * sy,
                   (settings["cx"] + 0.5) * sx - 0.5, (settings["cy"] + 0.5) * sy - 0.5)
    distortion = np.asarray(settings["distortion"], dtype=float)
    if not np.any(distortion):
        return k, None
    matrix = np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], dtype=float)
    maps = cv2.initUndistortRectifyMap(matrix, distortion, None, matrix,
                                      (width, height), cv2.CV_16SC2)
    return k, maps


def corners(frame):
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, points = cv2.findChessboardCorners(gray, BOARD_INNER)
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        return cv2.cornerSubPix(gray, points, (5, 5), (-1, -1), criteria).reshape(-1, 1, 2)
    return None


def view_quality(frame, points, size=None) -> dict:
    """Нэг кадрын хурц байдал, ирмэгээс таслагдсан эсэх, хамрах талбайг үнэлнэ."""
    height, width = frame.shape[:2]
    if size is not None and tuple(size) != (width, height):
        raise ValueError("Кадрын хэмжээ бүх зурагт ижил байна.")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    flat = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    clipped = bool(
        flat[:, 0].min() <= EDGE_MARGIN_PX or flat[:, 1].min() <= EDGE_MARGIN_PX
        or flat[:, 0].max() >= width - 1 - EDGE_MARGIN_PX
        or flat[:, 1].max() >= height - 1 - EDGE_MARGIN_PX
    )
    span_x = float(flat[:, 0].max() - flat[:, 0].min())
    span_y = float(flat[:, 1].max() - flat[:, 1].min())
    area_fraction = (span_x * span_y) / max(1.0, float(width * height))
    return {
        "blur_variance": blur,
        "sharp": blur >= BLUR_THRESHOLD,
        "clipped": clipped,
        "area_fraction": float(area_fraction),
    }


def _validation_indices(count: int, fraction: float = 0.25) -> list[int]:
    if not 0 < fraction < 0.5:
        raise ValueError("Validation хувь 0-0.5 хооронд байна.")
    count_validation = max(2, round(count * fraction))
    count_validation = min(count_validation, count - MIN_VIEWS + 2, count - 4)
    if count_validation < 1:
        return []
    step = count / count_validation
    indices = sorted({min(count - 1, int((k + 0.5) * step)) for k in range(count_validation)})
    return indices


def _reprojection(points_list, rotations, offsets, grid, matrix, dist):
    per_view = []
    all_errors = []
    for pixels, rotation, offset in zip(points_list, rotations, offsets):
        predicted, _ = cv2.projectPoints(grid, rotation, offset, matrix, dist)
        diff = pixels.reshape(-1, 2) - predicted.reshape(-1, 2)
        norms = np.sqrt(np.sum(diff ** 2, axis=1))
        per_view.append(float(np.sqrt(np.mean(norms ** 2))))
        all_errors.extend(norms.tolist())
    return per_view, np.asarray(all_errors, dtype=np.float64)


def calibrate_views(images, size, square_mm, *, validation_fraction: float = 0.25,
                    grid_size=BOARD_INNER) -> dict:
    """Fit-ийг train view-д хийж, тусдаа holdout view дээр reprojection-ыг хэмжинэ."""
    if not isfinite(square_mm) or square_mm <= 0:
        raise ValueError("Нэг нүдний хэмжээ эерэг, тогтолцоотой тоо байна.")
    views = [np.asarray(points, dtype=np.float32).reshape(-1, 1, 2) for points in images]
    if len(views) < MIN_VIEWS:
        raise ValueError("Булан нь бүрэн харагдсан дор хаяж найман ялгаатай байрлал хэрэгтэй.")
    width, height = int(size[0]), int(size[1])
    validation = _validation_indices(len(views), validation_fraction)
    validation_set = set(validation)
    train_indices = [index for index in range(len(views)) if index not in validation_set]
    train_views = [views[index] for index in train_indices]
    grid = np.zeros((grid_size[0] * grid_size[1], 3), np.float32)
    grid[:, :2] = np.mgrid[:grid_size[0], :grid_size[1]].T.reshape(-1, 2) * square_mm
    rms, matrix, dist, _rotations, _offsets = cv2.calibrateCamera(
        [grid] * len(train_views), train_views, (width, height), None, None)
    # Бүх view-ийг эцсийн (train дээр фит хийсэн) параметрээр проекцолно.
    all_per_view = []
    validation_errors = []
    for index, points in enumerate(views):
        # View бүрийн pose-ийг эцсийн intrinsics-ээр дахин тооцно.
        ok, rotation, offset = cv2.solvePnP(
            grid, points.reshape(-1, 2), matrix, dist,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError(f"{index}-р view-ийн pose тооцогдсонгүй.")
        predicted, _ = cv2.projectPoints(grid, rotation, offset, matrix, dist)
        diff = points.reshape(-1, 2) - predicted.reshape(-1, 2)
        norms = np.sqrt(np.sum(diff ** 2, axis=1))
        view_rms = float(np.sqrt(np.mean(norms ** 2)))
        all_per_view.append(view_rms)
        if index in validation_set:
            validation_errors.extend(norms.tolist())
    validation_errors = np.asarray(validation_errors, dtype=np.float64)
    heldout_p95 = float(np.percentile(validation_errors, 95)) if validation_errors.size else 0.0
    heldout_rms = (float(sqrt(float(np.mean(validation_errors ** 2))))
                   if validation_errors.size else 0.0)
    validation_per_view = [all_per_view[index] for index in validation]
    identity = {
        "width": width, "height": height, "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]), "cx": float(matrix[0, 2]), "cy": float(matrix[1, 2]),
        "square_mm": float(square_mm), "views": len(views),
    }
    calibration_id = sha256(dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return {
        "calibrated": True,
        "model": "pinhole_radial",
        "calibration_id": calibration_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "width": width,
        "height": height,
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]),
        "cy": float(matrix[1, 2]),
        "distortion": dist.ravel().tolist(),
        "rms_px": float(rms),
        "fit_rms_px": float(rms),
        "fit_views": len(train_views),
        "validation_views": len(validation),
        "validation_indices": validation,
        "heldout_p95_px": heldout_p95,
        "heldout_rms_px": heldout_rms,
        "heldout_per_view_rms_px": validation_per_view,
        "per_view_rms_px": all_per_view,
        "square_mm": float(square_mm),
        "view_count": len(views),
        "reprojection_note": (
            "Reprojection px нь пикселийн алдаа; метрийн 3D алдааны хэмжүүр биш."
        ),
    }


def collect(args):
    images, size = [], None

    def add(frame, points):
        nonlocal size
        shape = (frame.shape[1], frame.shape[0])
        if size is not None and size != shape:
            raise ValueError("Бүх зураг ижил нягтралтай байх шаардлагатай.")
        size = shape
        if points is not None:
            quality = view_quality(frame, points, shape)
            if quality["clipped"]:
                print("Самбарын булан ирмэгт таслагдсан байна. Бүрэн харагдуулна уу.")
            elif any(np.linalg.norm(points - old, axis=2).mean() < 4 for old in images):
                print("Өмнөх зурагтай давхцаж байна. Самбарын өнцөг, байрлалыг өөрчилнө үү.")
            else:
                images.append(points)
                print(f"Авсан байрлалын тоо {len(images)}")

    if args.images:
        for name in sorted(glob(args.images)):
            frame = cv2.imread(name)
            if frame is None:
                raise ValueError(f"Зураг унших боломжгүй байна. {name}")
            add(frame, corners(frame))
    else:
        capture = cv2.VideoCapture(args.camera)
        try:
            if not capture.isOpened():
                raise ValueError("Камер нээгдсэнгүй.")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            print("Самбарыг өөр өөр өнцөгт барина. Зай авах товчоор хадгалж, Q товчоор дуусгана.")
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                points = corners(frame)
                if points is not None:
                    cv2.drawChessboardCorners(frame, BOARD_INNER, points, True)
                cv2.imshow("OV-M3D", frame)
                key = cv2.waitKey(10) & 255
                if key == 32:
                    add(frame, points)
                if key in (27, ord("q"), ord("Q")):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()
    if len(images) < MIN_VIEWS:
        raise ValueError("Булан нь бүрэн харагдсан дор хаяж найман ялгаатай байрлал хэрэгтэй.")
    return images, size


def save_calibration(path, settings: dict, *, backup: bool = True) -> Path:
    """Калибровкиг атомикаар хадгалж, өмнөх хувилбарыг .bak болгон үлдээнэ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(settings, sort_keys=False, allow_unicode=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(payload)
        temp_path = Path(tmp.name)
    try:
        if backup and path.exists():
            backup_path = path.with_name(path.name + ".bak")
            backup_tmp = path.with_name(path.name + ".bak.tmp")
            backup_tmp.write_bytes(path.read_bytes())
            backup_tmp.replace(backup_path)
        temp_path.replace(path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="камерын дугаар")
    parser.add_argument("--images", help="зургийн замын загвар")
    parser.add_argument("--width", type=int, default=640, help="кадрын өргөн")
    parser.add_argument("--height", type=int, default=480, help="кадрын өндөр")
    parser.add_argument("--square-mm", type=float, required=True, help="нэг нүдний талын урт, мм")
    parser.add_argument("--output", type=Path, default=Path("config/camera_intrinsics.yaml"),
                        help="үзүүлэлт хадгалах зам")
    args = parser.parse_args()
    if not np.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("Нэг нүдний хэмжээ эерэг, төгсгөлтэй байх ёстой.")
    try:
        images, size = collect(args)
        settings = calibrate_views(images, size, args.square_mm)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    save_calibration(args.output, settings)
    print(
        f"{len(images)} байрлал ({settings['fit_views']} fit, "
        f"{settings['validation_views']} holdout). "
        f"Fit RMS {settings['fit_rms_px']:.3f} px, "
        f"holdout p95 {settings['heldout_p95_px']:.3f} px. {args.output}")


if __name__ == "__main__":
    main()
