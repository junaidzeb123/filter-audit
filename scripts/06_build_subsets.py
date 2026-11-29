"""Build the synthetic subset lists (unfiltered, threshold-filtered, size-matched, top-50% selectors, oracle).

Example: python scripts/06_build_subsets.py --dataset voc
         python scripts/06_build_subsets.py --dataset voc --ns 10 --seeds 0 --kinds ratio
"""
import argparse
from pathlib import Path

from synthaudit.config import NS, ORACLE_A1, add_dataset_arg, get_dataset
from synthaudit.subsets import oracle_lists, pool_name, ratio_lists, selector_lists, write_lists

KINDS = ["ratio", "selector", "oracle"]


def lists_for_pool(ds, pool: Path, n: int, seed: int, kinds: list[str], oracle_csv: Path) -> dict:
    lists = {}
    if "ratio" in kinds:
        lists.update(ratio_lists(ds, pool, n, seed))
    if "selector" in kinds and ds.full_design:
        lists.update(selector_lists(ds, pool, n, seed))
    if "oracle" in kinds and ds.name == "voc" and n == 10:
        lists.update(oracle_lists(ds, pool, n, seed, oracle_csv))
    return lists


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(ap)
    ap.add_argument("--synth", type=Path, help="folder with the scored pools n{n}_s{seed} (default: synth/<dataset>)")
    ap.add_argument("--out", type=Path, help="where to write the .txt lists (default: lists/<dataset>)")
    ap.add_argument("--ns", type=int, nargs="+", default=NS, help="real images per rare class")
    ap.add_argument("--seeds", type=int, nargs="+", help="seeds (default: the dataset's seeds)")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS, help="which list families to build")
    ap.add_argument("--oracle-labels", type=Path, default=ORACLE_A1, help="human oracle labels CSV (id,human_ok)")
    return ap.parse_args()


def main():
    a = parse_args()
    ds = get_dataset(a.dataset)
    synth = a.synth or ds.synth_dir
    out = a.out or ds.lists_dir
    total = 0
    for seed in a.seeds or ds.seeds:
        for n in a.ns:
            lists = lists_for_pool(ds, synth / pool_name(n, seed), n, seed, a.kinds, a.oracle_labels)
            write_lists(lists, out)
            total += len(lists)
    print(total, "lists written to", out)


if __name__ == "__main__":
    main()
