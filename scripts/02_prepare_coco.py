"""Build the COCO2017 low-data splits (full_real and real_n{n}_s{seed}). Example: python scripts/02_prepare_coco.py --download"""
import argparse
import json
from pathlib import Path

from synthaudit.config import COCO, COCO_RARE_CAP
from synthaudit.splits import cap_rare_pool, download_coco_images, load_coco, pick_common, stems_with_class, write_all_splits


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coco-dir", type=Path, default=COCO.raw_dir, help="COCO folder with annotations/ and images/{train2017,val2017}")
    ap.add_argument("--out", type=Path, default=COCO.split_dir, help="where to write the split folders")
    ap.add_argument("--ns", type=int, nargs="+", default=[10, 25, 50, 100], help="real images per rare class")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="split seeds")
    ap.add_argument("--download", action="store_true", help="download only the needed images from images.cocodataset.org")
    return ap.parse_args()


def main():
    a = parse_args()
    classes = COCO.classes
    names = COCO.extra["coco_names"]
    train = load_coco(a.coco_dir, "train2017", classes, names)
    test = load_coco(a.coco_dir, "val2017", classes, names)
    rare_pool = {c: cap_rare_pool(stems_with_class(train, classes.index(c)), COCO_RARE_CAP) for c in COCO.rare}
    rare_ids = set(COCO.rare_ids)
    any_rare = {s for s, objs in train.items() if any(o[0] in rare_ids for o in objs)}
    pool_rare = {s for stems in rare_pool.values() for s in stems}
    common_stems = pick_common(sorted(s for s in train if s not in any_rare))
    test_stems = sorted(test)
    if a.download:
        download_coco_images(a.coco_dir, "train2017", sorted(pool_rare | set(common_stems)))
        download_coco_images(a.coco_dir, "val2017", test_stems)
    train = {s: [o for o in objs if o[0] not in rare_ids or s in pool_rare] for s, objs in train.items()}
    meta = write_all_splits(COCO, a.out, (train, a.coco_dir / "images/train2017"),
                            (test_stems, test, a.coco_dir / "images/val2017"), rare_pool, common_stems, pool_rare, a.ns, a.seeds)
    print(json.dumps({k: v for k, v in meta.items() if k != "sets"}))


if __name__ == "__main__":
    main()
