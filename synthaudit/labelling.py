"""Which generations humans label: the random 200-image audit set and the 750-image oracle set."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .io import read_jsonl

AUDIT_SIZE = 200
AUDIT_SEED = 2026
AUDIT_POOL_SEEDS = [0, 1, 2]
ORACLE_SHUFFLE_SEED = 7
ORACLE_POOLS = [f"n10_s{s}" for s in range(5)]


def audit_sample(synth_dir: Path, pool_seeds=AUDIT_POOL_SEEDS, size: int = AUDIT_SIZE) -> list[dict]:
    everything = []
    for pool in sorted(p for p in synth_dir.glob("n*_s*") if int(p.name.split("_s")[1]) in pool_seeds):
        for m in read_jsonl(pool / "meta.jsonl"):
            m["pool"] = pool.name
            everything.append(m)
    picked = random.Random(AUDIT_SEED).sample(everything, size)
    for i, m in enumerate(picked):
        m["id"] = i
    return picked


def save_audit_sample(picked: list[dict], path: Path) -> None:
    path.write_text(json.dumps(picked, indent=0))


def audit_items(sample: list[dict]) -> list[dict]:
    return [{"id": str(m["id"]), "cls": m["cls"], "pool": m["pool"], "name": m["name"], "box": m["box"]} for m in sample]


def oracle_items(synth_dir: Path) -> list[dict]:
    items = []
    for pool_name in ORACLE_POOLS:
        for m in read_jsonl(synth_dir / pool_name / "meta.jsonl"):
            items.append({"id": f"{pool_name}/{m['name']}", "cls": m["cls"], "pool": pool_name, "name": m["name"], "box": m["box"]})
    random.Random(ORACLE_SHUFFLE_SEED).shuffle(items)
    return items
