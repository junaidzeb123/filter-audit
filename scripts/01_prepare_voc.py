"""Build the VOC2007 low-data splits (full_real and real_n{n}_s{seed}). Example: python scripts/01_prepare_voc.py"""
import argparse
import json
from pathlib import Path

from synthaudit.config import VOC
from synthaudit.splits import load_voc, pick_common, stems_with_class, write_all_splits


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--voc-dir", type=Path, default=VOC.raw_dir, help="VOC2007 folder with Annotations/, ImageSets/, JPEGImages/")
    ap.add_argument("--out", type=Path, default=VOC.split_dir, help="where to write the split folders")
    ap.add_argument("--ns", type=int, nargs="+", default=[10, 25, 50, 100], help="real images per rare class")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="split seeds")
    return ap.parse_args()


def main():
    a = parse_args()
    classes = VOC.classes
    train = load_voc(a.voc_dir, "trainval", classes)
    test = load_voc(a.voc_dir, "test", classes)
    test_stems = sorted(s for s, objs in test.items() if objs)
    rare_pool = {c: stems_with_class(train, classes.index(c)) for c in VOC.rare}
    any_rare = {s for stems in rare_pool.values() for s in stems}
    common_stems = pick_common(sorted(s for s, objs in train.items() if objs and s not in any_rare))
    image_dir = a.voc_dir / "JPEGImages"
    meta = write_all_splits(VOC, a.out, (train, image_dir), (test_stems, test, image_dir), rare_pool, common_stems,
                            any_rare, a.ns, a.seeds)
    print(json.dumps({k: v for k, v in meta.items() if k != "sets"}))
    print(len(meta["sets"]), "sets written")


if __name__ == "__main__":
    main()
