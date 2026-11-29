"""Box geometry and image crops shared by generation, scoring, analysis and labelling."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

GEN_RES = 512


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: float, img_h: float) -> list[float]:
    return [(cx - w / 2) * img_w, (cy - h / 2) * img_h, (cx + w / 2) * img_w, (cy + h / 2) * img_h]


def context_square(box, img_w, img_h, scale=1.6, min_side=128) -> list[int]:
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * scale
    side = min(max(side, min_side), min(img_w, img_h))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sx = min(max(cx - side / 2, 0), img_w - side)
    sy = min(max(cy - side / 2, 0), img_h - side)
    return [int(sx), int(sy), int(sx + side), int(sy + side)]


def box_mask(box, crop, size=GEN_RES, pad=4) -> Image.Image:
    s = size / (crop[2] - crop[0])
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rectangle([(box[0] - crop[0]) * s - pad, (box[1] - crop[1]) * s - pad,
                                    (box[2] - crop[0]) * s + pad, (box[3] - crop[1]) * s + pad], fill=255)
    return mask


def max_overlap_fraction(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return max(inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1])), inter / max(1e-6, (b[2] - b[0]) * (b[3] - b[1])))


def crop_box(image: Image.Image, box, margin=0.1) -> Image.Image:
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    crop = image.crop((max(0, x1 - mw), max(0, y1 - mh), min(image.width, x2 + mw), min(image.height, y2 + mh)))
    if min(crop.size) < 64:
        s = 64 / min(crop.size)
        crop = crop.resize((int(crop.width * s) + 1, int(crop.height * s) + 1), Image.BICUBIC)
    return crop


def crop_vis(path, box, size: int, scale: float, background: tuple) -> Image.Image:
    image = Image.open(path).convert("RGB")
    x1, y1, x2, y2 = box
    s = max(x2 - x1, y2 - y1) * scale
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    c = (max(0, cx - s / 2), max(0, cy - s / 2), min(image.width, cx + s / 2), min(image.height, cy + s / 2))
    tile = image.crop(c)
    ImageDraw.Draw(tile).rectangle([x1 - c[0], y1 - c[1], x2 - c[0], y2 - c[1]], outline=(255, 40, 40), width=2)
    tile.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), background)
    canvas.paste(tile, ((size - tile.width) // 2, (size - tile.height) // 2))
    return canvas


def label_tile(path, box) -> Image.Image:
    return crop_vis(path, box, size=256, scale=1.5, background=(25, 25, 25))


def figure_tile(path, box, size=160) -> Image.Image:
    return crop_vis(path, box, size=size, scale=1.4, background=(20, 20, 20))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)
