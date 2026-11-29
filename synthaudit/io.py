"""Small file helpers: JSON lines, YOLO label files, id lists and label CSVs."""
from __future__ import annotations

import json
from pathlib import Path

YoloBox = tuple


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_yolo_labels(path) -> list[YoloBox]:
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    return [(int(r[0]), *map(float, r[1:5])) for r in rows]


def read_yolo_labels_or_empty(path) -> list[YoloBox]:
    path = Path(path)
    return read_yolo_labels(path) if path.exists() else []


def format_yolo_labels(labels) -> str:
    return "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in labels) + "\n"


def write_lines(path, names) -> None:
    Path(path).write_text("\n".join(names) + "\n")


def read_label_csv(path) -> dict[str, int]:
    rows = [line.split(",") for line in Path(path).read_text().split()[1:]]
    return {key: int(value) for key, value in rows}


def list_split(split_dir, part: str) -> list[tuple[Path, list[YoloBox]]]:
    split_dir = Path(split_dir)
    items = []
    for image in sorted((split_dir / "images" / part).iterdir()):
        items.append((image, read_yolo_labels_or_empty(split_dir / "labels" / part / f"{image.stem}.txt")))
    return items
