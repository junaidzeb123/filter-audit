"""Audit the filters against human labels (VOC): annotator agreement, AUC, precision/recall, score histograms.

Example: python scripts/09_filter_audit.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from synthaudit.config import AUDIT_A1, AUDIT_A2, AUDIT_SAMPLE, FILTER_THRESHOLD, ORACLE_A1, VOC
from synthaudit.io import read_jsonl, read_label_csv
from synthaudit.subsets import SCORE_FILES

SCORE_TITLES = {"q2b": "Qwen3-VL-2B P(yes)", "q8b": "Qwen3-VL-8B P(yes)", "clip": "CLIP calibrated score"}


def pool_scores(synth: Path, pool: str) -> dict:
    out = {}
    for key, (file, column) in SCORE_FILES.items():
        path = synth / pool / file
        if path.exists():
            for r in read_jsonl(path):
                out.setdefault(r["name"], {})[key] = r[column]
    return out


def labelled_set(synth: Path, sample_path: Path, a1_path: Path, a2_path: Path, oracle_path: Path) -> pd.DataFrame:
    rows = {}
    a1 = read_label_csv(a1_path)
    a2 = read_label_csv(a2_path) if a2_path.exists() else {}
    for m in json.loads(sample_path.read_text()):
        key = f"{m['pool']}/{m['name']}"
        rows[key] = {"key": key, "pool": m["pool"], "name": m["name"], "cls": m["cls"], "set": "random200",
                     "a1": a1.get(str(m["id"])), "a2": a2.get(str(m["id"]))}
    if oracle_path.exists():
        for key, v in read_label_csv(oracle_path).items():
            pool, name = key.split("/")
            r = rows.setdefault(key, {"key": key, "pool": pool, "name": name, "cls": name.rsplit("_", 1)[0], "set": "oracle750", "a2": None})
            r["a1_oracle"] = v
            if r.get("a1") is None:
                r["a1"] = v
    d = pd.DataFrame(rows.values())
    cache = {}
    for i, r in d.iterrows():
        if r.pool not in cache:
            cache[r.pool] = pool_scores(synth, r.pool)
        for k in SCORE_FILES:
            d.loc[i, k] = cache[r.pool].get(r["name"], {}).get(k, np.nan)
    return d


def precision_recall(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp / max(1, tp + fp), tp / max(1, tp + fn), float(pred.mean())


def annotator_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if d.a2.notna().any():
        both = d[d.a1.notna() & d.a2.notna()]
        rows.append({"what": "annotator agreement (random200)", "n": len(both), "kappa": cohen_kappa_score(both.a1, both.a2),
                     "agree": float((both.a1 == both.a2).mean()), "a1_usable": float(both.a1.mean()), "a2_usable": float(both.a2.mean())})
    if "a1_oracle" in d and d.a1_oracle.notna().any():
        rep = d[d.set.eq("random200") & d.a1_oracle.notna() & d.a1.notna()]
        if len(rep):
            rows.append({"what": "annotator-1 self-consistency (overlap)", "n": len(rep), "kappa": cohen_kappa_score(rep.a1, rep.a1_oracle),
                         "agree": float((rep.a1 == rep.a1_oracle).mean())})
    return pd.DataFrame(rows)


def reference_sets(d: pd.DataFrame) -> list:
    if "a1_oracle" in d:
        refs = [("a1 strict (random200)", d[d.set.eq("random200") & d.a1.notna()].rename(columns={"a1": "ref"})),
                ("a1 lenient (oracle750)", d[d.a1_oracle.notna()].rename(columns={"a1_oracle": "ref"}))]
    else:
        refs = [("a1", d[d.a1.notna()])]
    if d.a2.notna().any():
        refs.append(("a2", d[d.a2.notna()]))
        both = d[d.a1.notna() & d.a2.notna()].copy()
        both["both"] = (both.a1 * both.a2).astype(int)
        refs.append(("a1&a2", both.rename(columns={"both": "ref"})))
    return refs


def top_half_per_class(scores: np.ndarray, classes: np.ndarray) -> np.ndarray:
    top = np.zeros(len(scores), int)
    for c in pd.unique(classes):
        idx = np.where(classes == c)[0]
        k = int(np.ceil(len(idx) / 2))
        top[idx[np.argsort(-scores[idx], kind="stable")[:k]]] = 1
    return top


def audit_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ref, g in reference_sets(d):
        y = (g["ref"] if "ref" in g else g[ref]).astype(int).values
        for k in SCORE_FILES:
            s = g[k].values.astype(float)
            ok = ~np.isnan(s)
            if ok.sum() < 10:
                continue
            ys, ss = y[ok], s[ok]
            p, r, acc = precision_recall((ss >= FILTER_THRESHOLD).astype(int), ys)
            pt, rt, _ = precision_recall(top_half_per_class(ss, g.cls.values[ok]), ys)
            rows.append({"reference": ref, "score": k, "n": int(ok.sum()), "usable_rate": float(ys.mean()), "AUC": roc_auc_score(ys, ss),
                         "accept@0.5": acc, "precision@0.5": p, "recall@0.5": r, "precision@top50": pt, "recall@top50": rt,
                         "frac_score>0.99": float((ss > 0.99).mean())})
    return pd.DataFrame(rows)


def score_histograms(d: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, len(SCORE_FILES), figsize=(4 * len(SCORE_FILES), 3.2))
    g = d[d.a1.notna()]
    bins = np.linspace(0, 1, 21)
    for ax, k in zip(axes, SCORE_FILES):
        s = g[k].astype(float)
        ax.hist(s[g.a1 == 1].dropna(), bins=bins, alpha=0.7, label="human: usable", color="#059669")
        ax.hist(s[g.a1 == 0].dropna(), bins=bins, alpha=0.6, label="human: not usable", color="#dc2626")
        ax.set_title(SCORE_TITLES[k])
        ax.set_yscale("log")
        ax.set_xlabel("score")
    axes[0].set_ylabel("generations (log)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_score_hist.png", dpi=160)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synth", type=Path, default=VOC.synth_dir, help="VOC pools with score files")
    ap.add_argument("--sample", type=Path, default=AUDIT_SAMPLE, help="audit sample (json)")
    ap.add_argument("--a1", type=Path, default=AUDIT_A1, help="annotator A1 labels for the audit sample")
    ap.add_argument("--a2", type=Path, default=AUDIT_A2, help="annotator A2 labels for the audit sample")
    ap.add_argument("--oracle", type=Path, default=ORACLE_A1, help="annotator A1 labels for the oracle set")
    ap.add_argument("--out", type=Path, default=VOC.report_dir, help="output folder")
    return ap.parse_args()


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = labelled_set(a.synth, a.sample, a.a1, a.a2, a.oracle)
    d.to_csv(a.out / "filter_audit_items.csv", index=False)
    annotators = annotator_table(d)
    annotators.to_csv(a.out / "table_annotators.csv", index=False)
    print(annotators.round(3).to_string())
    audit = audit_table(d)
    audit.to_csv(a.out / "table_filter_audit.csv", index=False)
    print(audit.round(3).to_string())
    by_class = d[d.a1.notna()].groupby("cls").a1.agg(["mean", "count"]).rename(columns={"mean": "usable_rate"})
    by_class.to_csv(a.out / "table_usable_rate_by_class.csv")
    print(by_class.round(3).to_string())
    score_histograms(d, a.out)


if __name__ == "__main__":
    main()
