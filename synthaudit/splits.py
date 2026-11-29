"""Low-data split construction for VOC2007 and COCO2017 (rare-class pools, common images, n/seed subsets)."""
from __future__ import annotations

import json
import random
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import COMMON_CAP, POOL_SEED, Dataset
from .io import format_yolo_labels

Annotations = dict


def parse_voc_xml(path: Path, classes: list[str]) -> list[tuple]:
    root = ET.parse(path).getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in classes:
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        objects.append((classes.index(name), (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return objects


def load_voc(voc_dir: Path, image_set: str, classes: list[str]) -> Annotations:
    stems = (voc_dir / "ImageSets/Main" / f"{image_set}.txt").read_text().split()
    return {s: parse_voc_xml(voc_dir / "Annotations" / f"{s}.xml", classes) for s in stems}


def load_coco(coco_dir: Path, split: str, classes: list[str], coco_names: dict[str, str]) -> Annotations:
    data = json.loads((coco_dir / f"annotations/instances_{split}.json").read_text())
    name_to_class = {coco_names.get(c, c): c for c in classes}
    category = {k["id"]: classes.index(name_to_class[k["name"]]) for k in data["categories"] if k["name"] in name_to_class}
    images = {i["id"]: i for i in data["images"]}
    objects = {}
    for ann in data["annotations"]:
        if ann["category_id"] not in category or ann.get("iscrowd"):
            continue
        image = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        if w < 1 or h < 1:
            continue
        objects.setdefault(ann["image_id"], []).append(
            (category[ann["category_id"]], (x + w / 2) / image["width"], (y + h / 2) / image["height"],
             w / image["width"], h / image["height"]))
    return {f"{k:012d}": v for k, v in objects.items()}


def download_coco_images(coco_dir: Path, split: str, stems, workers: int = 16) -> None:
    out = coco_dir / "images" / split
    out.mkdir(parents=True, exist_ok=True)

    def fetch(stem):
        path = out / f"{stem}.jpg"
        if path.exists():
            return
        for _ in range(5):
            try:
                data = urllib.request.urlopen(f"http://images.cocodataset.org/{split}/{stem}.jpg", timeout=30).read()
                tmp = path.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.rename(path)
                return
            except Exception:
                time.sleep(2)
        raise RuntimeError(f"download failed {split}/{stem}")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch, stems))


def stems_with_class(ann: Annotations, cls_id: int) -> list[str]:
    return sorted(s for s, objs in ann.items() if any(o[0] == cls_id for o in objs))


def pick_common(candidates: list[str], cap: int = COMMON_CAP) -> list[str]:
    pool = list(candidates)
    random.Random(POOL_SEED).shuffle(pool)
    return sorted(pool[:cap])


def cap_rare_pool(stems: list[str], cap: int) -> list[str]:
    pool = list(stems)
    random.Random(POOL_SEED).shuffle(pool)
    return sorted(pool[:cap])


def sample_rare(rare_pool: dict[str, list[str]], rare: list[str], n: int, seed: int) -> set[str]:
    rng = random.Random(seed * 1000 + n)
    picked = set()
    for c in rare:
        ids = list(rare_pool[c])
        rng.shuffle(ids)
        picked |= set(ids[:n])
    return picked


def write_split(out_dir: Path, train: tuple, test: tuple) -> None:
    for part, (stems, ann, image_dir) in (("train", train), ("val", test)):
        (out_dir / "images" / part).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / part).mkdir(parents=True, exist_ok=True)
        for s in stems:
            link = out_dir / "images" / part / f"{s}.jpg"
            if not link.is_symlink():
                link.symlink_to(Path(image_dir).absolute() / f"{s}.jpg")
            (out_dir / "labels" / part / f"{s}.txt").write_text(format_yolo_labels(ann[s]))


def write_all_splits(ds: Dataset, out: Path, train: tuple, test: tuple, rare_pool: dict, common_stems: list[str],
                     full_rare: set[str], ns: list[int], seeds: list[int]) -> dict:
    train_ann, train_dir = train
    test_stems, test_ann, test_dir = test
    meta = {"classes": ds.classes, "rare": ds.rare, "common_stems": len(common_stems), "test_images": len(test_stems),
            "rare_pool": {c: len(rare_pool[c]) for c in ds.rare}, "sets": {}}
    full = sorted(set(common_stems) | full_rare)
    write_split(out / "full_real", (full, train_ann, train_dir), (test_stems, test_ann, test_dir))
    meta["sets"]["full_real"] = {"train_images": len(full)}
    for n in ns:
        for seed in seeds:
            picked = sample_rare(rare_pool, ds.rare, n, seed)
            stems = sorted(picked | set(common_stems))
            name = f"real_n{n}_s{seed}"
            write_split(out / name, (stems, train_ann, train_dir), (test_stems, test_ann, test_dir))
            (out / name / "rare_stems.json").write_text(json.dumps(sorted(picked)))
            meta["sets"][name] = {"train_images": len(stems), "rare_images": len(picked)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
