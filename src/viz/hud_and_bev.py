"""HUD (хэмжилтийн дэлгэц), гүний зураг, BEV (дээрээс харсан дүрс) зурна."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=4)
def font(size):
    path = Path(__file__).with_name("fonts") / "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default(size=size)


def dashed_rectangle(draw, box, color, width=2, dash=6, gap=4):
    """Draw a dashed axis-aligned rectangle without extra dependencies."""
    x1, y1, x2, y2 = (round(value) for value in box)
    span = max(1, dash + gap)
    for x in range(x1, x2 + 1, span):
        draw.line((x, y1, min(x + dash, x2), y1), fill=color, width=width)
        draw.line((x, y2, min(x + dash, x2), y2), fill=color, width=width)
    for y in range(y1, y2 + 1, span):
        draw.line((x1, y, x1, min(y + dash, y2)), fill=color, width=width)
        draw.line((x2, y, x2, min(y + dash, y2)), fill=color, width=width)


def label(draw, position, value, color="white", size=14):
    draw.text(position, value, font=font(size), fill=color, stroke_width=2, stroke_fill="#121821")


def place_labels(draw, annotations, width, height):
    """Ойр объектын бичвэрүүдийг сул мөрөнд шилжүүлж, эх цэгтэй нь холбоно."""
    occupied = []
    for anchor, lines, color in annotations:
        face = font(13)
        sizes = [draw.textbbox((0, 0), text, font=face) for text in lines]
        w = min(width, max(box[2] for box in sizes) + 8)
        h = len(lines) * 17 + 4
        x = max(0, min(width - w, int(anchor[0])))
        preferred = max(0, min(height - h, int(anchor[1]) - h))
        candidates = sorted({preferred, *range(0, max(1, height - h), 5)},
                            key=lambda y: abs(y - preferred))
        for y in candidates:
            if all(x >= right or x+w <= left or y >= bottom or y+h <= top
                   for left, top, right, bottom in occupied):
                break
        else:
            y = preferred
        if abs(y - preferred) > 5:
            draw.line([anchor, (x+3, y+h/2)], fill=color)
        occupied.append((x, y, x+w, y+h))
        draw.rectangle((x, y, x+w-1, y+h-1), fill="#172029")
        for row, text in enumerate(lines):
            draw.text((x+4, y+1+row*17), text, font=face, fill=color)


def depth_colors(depth, limit):
    normalized = np.clip(np.nan_to_num(depth, nan=0.0) / limit, 0, 1)
    colored = cv2.applyColorMap(np.uint8(255 * (1 - normalized)), cv2.COLORMAP_INFERNO)
    colored[(depth <= 0) | ~np.isfinite(depth)] = 0
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def render_frame(frame, k, objects, pairs, threshold):
    """Зөвхөн эх кадр дээр хүрээ, шошго ба хосын шугамыг зурна."""
    height, width = frame.shape[:2]
    front = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(front)
    centers = {}
    annotations = []
    for obj in objects:
        box = obj["box"]
        x1, y1, x2, y2 = box
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        centers[obj["track_id"]] = center
        xyz_values = obj.get("xyz_m")
        measured = (
            isinstance(xyz_values, (list, tuple)) and len(xyz_values) >= 3
            and all(isinstance(value, (int, float)) and np.isfinite(value)
                    for value in xyz_values[:3])
            and obj.get("distance_m") is not None
        )
        predicted = bool(obj.get("predicted", False))
        if predicted:
            dashed_rectangle(draw, box, "#ffd24a", width=2)
        else:
            draw.rectangle(box, outline="#70ffe4", width=2)
        if not measured:
            annotations.append(((x1, y1), [
                f"#{obj['track_id']} {obj['label']}",
                "хэмжилт идэвхгүй (гүнгүй)",
            ], "#baffee"))
            continue
        # Арын хүрээний зузаан нь зөвхөн дүрслэлийн зориулалттай.
        z = float(xyz_values[2])
        ratio = z / (z + 0.1)
        back = [(k.cx + (x - k.cx) * ratio, k.cy + (y - k.cy) * ratio)
                for x, y in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
        draw.polygon(back, outline="#63c7bc", width=1)
        for near, far in zip([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], back):
            draw.line([near, far], fill="#63c7bc")
        title = f"#{obj['track_id']} {obj['label']}"
        if predicted:
            title += "  таамаглал"
        title += f"  {obj['distance_m']:.2f} м"
        xyz = ", ".join(f"{v:.2f}" for v in xyz_values)
        annotations.append(((x1, y1), [title, f"({xyz}) м",
                            f"{obj['width_cm']:.1f} × {obj['height_cm']:.1f} см"], "#baffee"))
    for pair in pairs:
        a, b = [centers[i] for i in pair["ids"]]
        close = pair["distance_m"] < threshold
        color = "#ff3d48" if close else "#ffd266"
        draw.line([a, b], fill=color, width=4 if close else 1)
        prefix = "ОЙР " if close else ""
        annotations.append((((a[0] + b[0]) / 2, (a[1] + b[1]) / 2),
                            [f"{prefix}{pair['distance_m']:.2f} м"], color))
    place_labels(draw, annotations, width, height)
    return cv2.cvtColor(np.asarray(front), cv2.COLOR_RGB2BGR)


def render_sidebar(depth, k, objects, mode, fps, device, limit):
    """Гүний зураг, BEV ба гүйцэтгэлийн мэдээллийг хажуу хавтан болгон зурна."""
    height, width = depth.shape[:2]
    side = max(240, width // 2)
    mid = height // 2
    image = Image.new("RGB", (side, height), "#101b25")
    inset = Image.fromarray(depth_colors(depth, limit))
    inset.thumbnail((side, mid))
    image.paste(inset, ((side - inset.width) // 2, (mid - inset.height) // 2))
    draw = ImageDraw.Draw(image)
    label(draw, (8, 5), f"Гүн   0–{limit:g} м")
    origin = (side // 2, height - 10)
    slopes = [-k.cx / k.fx, (width - k.cx) / k.fx]
    scale = min(max(1, height - mid - 63) / limit,
                (side / 2 - 8) / (limit * max(map(abs, slopes))))
    far = [(origin[0] + slope * limit * scale, origin[1] - limit * scale) for slope in slopes]
    draw.polygon([origin, *far], fill="#173740", outline="#487c82")
    for z in range(1, int(limit) + 1):
        y = origin[1] - z * scale
        draw.line([(origin[0] + slope * z * scale, y) for slope in slopes], fill="#3c5a65")
        label(draw, (5, y - 9), f"{z} м", size=11)
    for obj in objects:
        xyz = obj.get("xyz_m")
        if not isinstance(xyz, (list, tuple)) or len(xyz) < 3:
            continue
        x, _, z = xyz[:3]
        if not (np.isfinite(x) and np.isfinite(z)):
            continue
        px, py = origin[0] + x * scale, origin[1] - z * scale
        if z <= limit and 0 <= px < side:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill="#70ffe4")
            label(draw, (px + 4, py - 12), str(obj["track_id"]), size=12)
    mode_name = "Камер + ToF" if mode == "fusion" else "Дан камер"
    label(draw, (8, mid + 3), f"{mode_name}   {device}")
    label(draw, (8, mid + 23), f"Дээрээс   {fps:.1f} кадр/с", size=13)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def render_bev(k, objects, mode, fps, device, limit, image_width, size=(240, 200)):
    """Тасархай жижиг BEV overlay; үндсэн ViewTransform-ийг хөндөхгүй."""
    width, height = size
    image = Image.new("RGB", (width, height), "#101b25")
    draw = ImageDraw.Draw(image)
    origin = (width // 2, height - 8)
    slopes = [-k.cx / k.fx, (image_width - k.cx) / k.fx]
    scale = min(max(1, height - 34) / limit,
                (width / 2 - 8) / (limit * max(map(abs, slopes))))
    far = [(origin[0] + slope * limit * scale, origin[1] - limit * scale)
           for slope in slopes]
    draw.polygon([origin, *far], fill="#173740", outline="#487c82")
    for z in range(1, int(limit) + 1):
        y = origin[1] - z * scale
        draw.line([(origin[0] + slope * z * scale, y) for slope in slopes],
                  fill="#3c5a65")
        label(draw, (3, y - 8), f"{z} м", size=9)
    for obj in objects:
        xyz = obj.get("xyz_m")
        if not isinstance(xyz, (list, tuple)) or len(xyz) < 3:
            continue
        x, _, z = xyz[:3]
        if not (np.isfinite(x) and np.isfinite(z)):
            continue
        px, py = origin[0] + x * scale, origin[1] - z * scale
        if z <= limit and 0 <= px < width:
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill="#70ffe4")
            label(draw, (px + 3, py - 9), str(obj["track_id"]), size=9)
    mode_name = "ToF" if mode == "fusion" else "Mono"
    label(draw, (3, 2), f"{mode_name}  {fps:.0f} fps", size=9)
    label(draw, (3, 12), str(device)[:18], size=9)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def render(frame, depth, k, objects, pairs, mode, fps, device, limit, threshold):
    """Камерын координатын эхийг радарын ёроолд байрлуулж, гүнийг метрээр дүрсэлнэ."""
    return np.hstack((render_frame(frame, k, objects, pairs, threshold),
                      render_sidebar(depth, k, objects, mode, fps, device, limit)))
