"""Rules that turn a scored synthetic pool into the subset lists used for detector training."""
from __future__ import annotations

import math
import random
from pathlib import Path

from .config import FILTER_THRESHOLD, SELECTORS, Dataset
from .io import read_jsonl, read_label_csv, write_lines

SCORE_FILES = {
    "q2b": ("vlm_scores.jsonl", "p_present"),
    "q8b": ("vlm_scores_q8b.jsonl", "p_present"),
    "clip": ("clip_scores.jsonl", "clip_prob"),
}


def pool_name(n: int, seed: int) -> str:
    return f"n{n}_s{seed}"


def candidates_by_class(meta: list[dict], rare: list[str]) -> dict[str, list[dict]]:
    return {c: sorted([m for m in meta if m["cls"] == c], key=lambda m: m["order"]) for c in rare}


def load_scores(pool: Path, selector: str) -> dict[str, float]:
    file, column = SCORE_FILES[selector]
    return {r["name"]: r[column] for r in read_jsonl(pool / file)}


def ratio_lists(ds: Dataset, pool: Path, n: int, seed: int) -> dict[str, list[str]]:
    by_cls = candidates_by_class(read_jsonl(pool / "meta.jsonl"), ds.rare)
    p_present = load_scores(pool, "q2b")
    lists = {}
    for r in ds.ratios(n):
        unfiltered, filtered = [], []
        for c in ds.rare:
            cand = by_cls[c][: r * n]
            unfiltered += [m["name"] for m in cand]
            filtered += [m["name"] for m in cand if p_present[m["name"]] >= FILTER_THRESHOLD]
        lists[f"unf{r}_n{n}_s{seed}"] = unfiltered
        lists[f"filt{r}_n{n}_s{seed}"] = filtered
        if r == 5:
            rng = random.Random(10_000 + 97 * n + seed)
            matched = []
            for c in ds.rare:
                cand = by_cls[c][: r * n]
                k = sum(1 for m in cand if p_present[m["name"]] >= FILTER_THRESHOLD)
                matched += rng.sample([m["name"] for m in cand], k)
            lists[f"match{r}_n{n}_s{seed}"] = matched
    return lists


def selector_lists(ds: Dataset, pool: Path, n: int, seed: int) -> dict[str, list[str]]:
    by_cls = candidates_by_class(read_jsonl(pool / "meta.jsonl"), ds.rare)
    scores = {sel: load_scores(pool, sel) for sel in SCORE_FILES}
    rng = random.Random(20_000 + 97 * n + seed)
    out = {sel: [] for sel in SELECTORS}
    for c in ds.rare:
        cand = by_cls[c][: 5 * n]
        k = math.ceil(len(cand) / 2)
        for sel in SCORE_FILES:
            ranked = sorted(cand, key=lambda m: (-scores[sel][m["name"]], m["order"]))
            out[sel] += [m["name"] for m in ranked[:k]]
        out["rand"] += [m["name"] for m in rng.sample(cand, k)]
    return {f"sel{sel}_n{n}_s{seed}": names for sel, names in out.items()}


def oracle_lists(ds: Dataset, pool: Path, n: int, seed: int, oracle_csv: Path) -> dict[str, list[str]]:
    labels = read_label_csv(oracle_csv)
    by_cls = candidates_by_class(read_jsonl(pool / "meta.jsonl"), ds.rare)
    rng = random.Random(30_000 + 97 * n + seed)
    oracle, oracle_random = [], []
    for c in ds.rare:
        cand = by_cls[c][: 5 * n]
        good = [m["name"] for m in cand if labels[f"{pool.name}/{m['name']}"] == 1]
        oracle += good
        oracle_random += rng.sample([m["name"] for m in cand], len(good))
    return {f"oracle_n{n}_s{seed}": oracle, f"orand_n{n}_s{seed}": oracle_random}


def write_lists(lists: dict[str, list[str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, names in lists.items():
        write_lines(out_dir / f"{name}.txt", names)
