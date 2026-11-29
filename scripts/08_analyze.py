"""Main analysis: result tables, scaling and ratio figures, paired bootstrap, filter pool stats, error breakdown.

Example: python scripts/08_analyze.py --dataset voc
         python scripts/08_analyze.py --dataset coco --out /tmp/report_coco
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from synthaudit.boxes import figure_tile, iou_matrix, yolo_to_xyxy
from synthaudit.config import FILTER_THRESHOLD, NS, REAL_CONTROLS, add_dataset_arg, get_dataset
from synthaudit.io import read_jsonl, read_yolo_labels
from synthaudit.metrics import BOOTSTRAP_B, BOOTSTRAP_SEED, MatchedPredictions, collapsed_runs, is_robust, load_ground_truth, \
    paired_bootstrap, sign_agreement

COND_ORDER = ["real", "cp", "unf", "match", "filt", "selrand", "selq2b", "selq8b", "selclip", "orand", "oracle", "full"]
COND_LABEL = {"real": "Real only", "cp": "Real + copy-paste", "unf": "Real + unfiltered synthetic",
              "match": "Real + random subset (size-matched)", "filt": "Real + VLM-filtered synthetic",
              "selrand": "Top-50%: random", "selq2b": "Top-50%: Qwen3-VL-2B", "selq8b": "Top-50%: Qwen3-VL-8B", "selclip": "Top-50%: CLIP",
              "orand": "Oracle-size random", "oracle": "Human oracle filter", "full": "Full real (upper bound)"}
CURVE_COLORS = {"real": "#6b7280", "cp": "#d97706", "unf": "#2563eb", "match": "#7c3aed", "filt": "#059669"}
ERROR_KINDS = ["correct", "localization", "confusion", "duplicate", "background"]
BOOTSTRAP_PAIRS = [
    (("filt", 5), ("unf", 5)), (("filt", 5), ("match", 5)), (("filt", 5), ("real", 0)),
    (("unf", 5), ("real", 0)), (("filt", 5), ("cp", 0)), (("cp", 0), ("real", 0)),
    (("selq2b", 5), ("selrand", 5)), (("selq8b", 5), ("selrand", 5)), (("selclip", 5), ("selrand", 5)),
    (("selq8b", 5), ("selq2b", 5)), (("oracle", 5), ("orand", 5)), (("oracle", 5), ("real", 0)),
    (("oracle", 5), ("cp", 0)),
]


def parse_run_name(stem: str):
    if stem.startswith("full_real"):
        return dict(cond="full", n=None, ratio=0, seed=int(stem[-1]))
    m = re.match(r"(real|cp)_n(\d+)_s(\d)", stem)
    if m:
        return dict(cond=m[1], n=int(m[2]), ratio=0, seed=int(m[3]))
    m = re.match(r"(unf|filt|match)(\d+)_n(\d+)_s(\d)", stem)
    if m:
        return dict(cond=m[1], n=int(m[3]), ratio=int(m[2]), seed=int(m[4]))
    m = re.match(r"(selq2b|selq8b|selclip|selrand|oracle|orand)_n(\d+)_s(\d)", stem)
    if m:
        return dict(cond=m[1], n=int(m[2]), ratio=5, seed=int(m[3]))
    return None


def load_results(runs_dir: Path, classes: list[str]) -> pd.DataFrame:
    rows = []
    for f in sorted(runs_dir.glob("*.json")):
        if f.stem.startswith("_"):
            continue
        d = parse_run_name(f.stem)
        if d is None:
            continue
        r = json.loads(f.read_text())
        d.update(run=f.stem, map=r["map"], map50=r["map50"], rare_map=r["rare_map"], rare_map50=r["rare_map50"],
                 train_images=r["train_images"])
        for c in classes:
            d[f"ap50_{c}"] = r["per_class_map50"].get(c, np.nan)
            d[f"ap_{c}"] = r["per_class_map"].get(c, np.nan)
        d["common_map50"] = np.mean([r["per_class_map50"][c] for c in classes[:3]])
        rows.append(d)
    return pd.DataFrame(rows)


def mean_std(x) -> str:
    x = np.asarray(x, float) * 100
    return f"{x.mean():.1f} ± {x.std(ddof=1):.1f}" if len(x) > 1 else f"{x.mean():.1f}"


def main_table(df, n, rare):
    rows = []
    for c in COND_ORDER:
        sub = df[(df.cond == c) & ((df.n == n) | (c == "full")) & ((df.ratio == 5) | (df.ratio == 0))]
        if sub.empty:
            continue
        row = {"Condition": COND_LABEL[c], "Seeds": len(sub), "Train imgs": int(sub.train_images.mean()),
               "mAP@50": mean_std(sub.map50), "mAP@50:95": mean_std(sub["map"]), "Rare AP@50": mean_std(sub.rare_map50),
               "Rare AP@50:95": mean_std(sub.rare_map)}
        for k in rare:
            row[f"{k} AP@50"] = mean_std(sub[f"ap50_{k}"])
        row["Common AP@50"] = mean_std(sub.common_map50)
        rows.append(row)
    return pd.DataFrame(rows)


def ratio_table(df):
    return df[(df.n == 25) & df.cond.isin(["unf", "filt"])].groupby(["cond", "ratio"]).agg(
        rare_ap50=("rare_map50", lambda x: mean_std(x)), map50=("map50", lambda x: mean_std(x)),
        imgs=("train_images", "mean"), seeds=("seed", "count"))


def bootstrap_table(df, runs_dir, gt, rare_ids, B=BOOTSTRAP_B):
    cache = {}

    def matched(run):
        if run not in cache:
            cache[run] = MatchedPredictions(runs_dir / f"{run}.preds.npz", gt, rare_ids)
        return cache[run]

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for n in NS:
        for a, b in BOOTSTRAP_PAIRS:
            ra = df[(df.cond == a[0]) & (df.n == n) & (df.ratio == a[1])].sort_values("seed")
            rb = df[(df.cond == b[0]) & (df.n == n) & (df.ratio == b[1])].sort_values("seed")
            seeds = sorted(set(ra.seed) & set(rb.seed))
            if not seeds:
                continue
            runs_a = [matched(ra[ra.seed == s].run.iloc[0]) for s in seeds]
            runs_b = [matched(rb[rb.seed == s].run.iloc[0]) for s in seeds]
            r = paired_bootstrap(runs_a, runs_b, rng, B)
            lo, hi = r["lo"], r["hi"]
            rows.append({"n": n, "A": f"{a[0]}{a[1] or ''}", "B": f"{b[0]}{b[1] or ''}", "seeds": len(seeds),
                         "ΔRare AP@50 (A−B)": round(r["point"] * 100, 2), "95% CI": f"[{lo * 100:.2f}, {hi * 100:.2f}]",
                         "p (two-sided)": round(r["p"], 4), "lo": lo * 100, "hi": hi * 100,
                         "sign_agree": sign_agreement(r["per_seed"]), "robust": is_robust(lo, hi, r["per_seed"])})
    return pd.DataFrame(rows)


def scaling_plot(df, rare, out: Path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=False)
    full = df[df.cond == "full"]
    for ax, metric, title in zip(axes, ["rare_map50"] + [f"ap50_{c}" for c in rare], ["Rare classes (mean)"] + list(rare)):
        for c in ["real", "cp", "unf", "match", "filt"]:
            sub = df[(df.cond == c) & ((df.ratio == 5) | (df.ratio == 0))]
            if sub.empty:
                continue
            g = sub.groupby("n")[metric].agg(["mean", "std"]).reindex(NS)
            ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"].fillna(0) * 100, marker="o", capsize=3, label=COND_LABEL[c],
                        color=CURVE_COLORS[c])
        if not full.empty:
            ax.axhline(full[metric].mean() * 100, ls="--", color="black", lw=1, label="Full real (upper bound)")
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels([str(n) for n in NS])
        ax.set_xlabel("Real images per rare class")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("AP@50 (%)")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_scaling_curve.png", dpi=160)
    plt.close(fig)


def ratio_plot(df, out: Path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    base = df[(df.cond == "real") & (df.n == 25)].rare_map50
    for c, color in (("unf", "#2563eb"), ("filt", "#059669")):
        sub = df[(df.cond == c) & (df.n == 25)]
        g = sub.groupby("ratio").rare_map50.agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"] * 100, yerr=g["std"].fillna(0) * 100, marker="o", capsize=3, label=COND_LABEL[c], color=color)
    ax.axhline(base.mean() * 100, color="#6b7280", ls="--", label="Real only")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10])
    ax.set_xticklabels(["1×", "2×", "5×", "10×"])
    ax.set_xlabel("Synthetic : real ratio (per rare class)")
    ax.set_ylabel("Rare AP@50 (%)")
    ax.set_title("Ratio ablation, n = 25")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_ratio_ablation.png", dpi=160)
    plt.close(fig)


def filter_pool_stats(synth: Path, rare):
    rows = []
    for pool in sorted(synth.glob("n*_s*")):
        f = pool / "vlm_scores.jsonl"
        if not f.exists():
            continue
        scores = pd.DataFrame(read_jsonl(f))
        for c in rare:
            s = scores[scores.cls == c]
            rows.append({"pool": pool.name, "cls": c, "generated": len(s), "accept_rate": (s.p_present >= FILTER_THRESHOLD).mean(),
                         "bg_false_accept": (s.bg_p_present >= FILTER_THRESHOLD).mean() if "bg_p_present" in s else np.nan})
    return pd.DataFrame(rows)


def real_control_rates(path: Path):
    if not path.exists():
        return None
    rc = pd.DataFrame([json.loads(line) for line in path.read_text().splitlines()])
    if rc.empty:
        return None
    return rc.groupby("cls").apply(lambda x: (x.p_present >= FILTER_THRESHOLD).mean()).rename("real_accept_rate")


def real_instances(split: Path, stems, cls_id):
    out = []
    for s in stems:
        for c, x, y, w, h in read_yolo_labels(split / "labels/train" / f"{s}.txt"):
            if c == cls_id:
                out.append((s, [x, y, w, h]))
    return out


def qualitative_grid(ds, synth: Path, splits: Path, image_dir: Path, out: Path, pool_name="n25_s0", k=5, size=160):
    pool = synth / pool_name
    meta = {m["name"]: m for m in read_jsonl(pool / "meta.jsonl")}
    scores = read_jsonl(pool / "vlm_scores.jsonl")
    split = splits / f"real_{pool_name}"
    stems = json.loads((split / "rare_stems.json").read_text())
    rng = np.random.default_rng(1)
    pad = 26
    grid = Image.new("RGB", (3 * k * size + 2 * 12, len(ds.rare) * size + pad + 30), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    for j, title in enumerate(["Real training samples", "Accepted by VLM filter", "Rejected by VLM filter"]):
        draw.text((j * k * size + j * 12 + 6, 6), title, fill=(0, 0, 0))
    for r, c in enumerate(ds.rare):
        reals = real_instances(split, stems, ds.classes.index(c))
        accepted = [x for x in scores if x["cls"] == c and x["p_present"] >= FILTER_THRESHOLD]
        rejected = [x for x in scores if x["cls"] == c and x["p_present"] < FILTER_THRESHOLD]
        tiles = []
        for s, (x, y, w, h) in [reals[i] for i in rng.choice(len(reals), min(k, len(reals)), replace=False)]:
            path = image_dir / f"{s}.jpg"
            tiles.append(figure_tile(path, yolo_to_xyxy(x, y, w, h, *Image.open(path).size), size))
        for group in (accepted, rejected):
            for x in [group[i] for i in rng.choice(len(group), min(k, len(group)), replace=False)] if group else []:
                tiles.append(figure_tile(pool / "images" / f"{x['name']}.jpg", meta[x["name"]]["box"], size))
            while len(tiles) % k:
                tiles.append(Image.new("RGB", (size, size), (240, 240, 240)))
        for i, tile in enumerate(tiles):
            grid.paste(tile, (i * size + (i // k) * 12, pad + r * size))
        draw.text((4, pad + r * size + 4), c, fill=(255, 255, 0))
    grid.save(out / "fig_qualitative_grid.jpg", quality=92)


def classify_detection(box, cls_id, gt_boxes, gt_classes, stem, hit, counts):
    if not len(gt_boxes):
        counts["background"] += 1
        return
    m = iou_matrix(box[None], gt_boxes)[0]
    same = np.where(gt_classes == cls_id)[0]
    best_same = same[np.argmax(m[same])] if len(same) else -1
    if best_same >= 0 and m[best_same] >= 0.5:
        key = (stem, best_same)
        if key in hit:
            counts["duplicate"] += 1
        else:
            hit[key] = 1
            counts["correct"] += 1
    elif best_same >= 0 and m[best_same] >= 0.1:
        counts["localization"] += 1
    elif m.max() >= 0.5:
        counts["confusion"] += 1
    else:
        counts["background"] += 1


def error_breakdown(df, runs_dir, gt, classes, rare_ids):
    rows = []
    for cond in ["real", "unf", "filt", "full"]:
        sub = df[(df.cond == cond) & ((df.n == 25) | (cond == "full")) & ((df.ratio == 5) | (df.ratio == 0))]
        for run in sub.run:
            z = np.load(runs_dir / f"{run}.preds.npz")
            stems = list(z["stems"])
            keep = z["scores"] >= 0.5
            img, box, lab = z["img"][keep], z["boxes"][keep], z["labels"][keep] - 1
            counts = {k: 0 for k in ERROR_KINDS}
            for ci in rare_ids:
                hit = {}
                for k in np.where(lab == ci)[0]:
                    s = stems[img[k]]
                    gt_boxes = np.array([b[1:] for b in gt[s]]).reshape(-1, 4)
                    gt_classes = np.array([b[0] for b in gt[s]])
                    classify_detection(box[k], ci, gt_boxes, gt_classes, s, hit, counts)
                total_gt = sum(1 for s in stems for b in gt[s] if b[0] == ci)
                rows.append({"cond": cond, "run": run, "cls": classes[ci], "gt": total_gt, "found": len(hit)})
            rows[-1].update(counts)
    d = pd.DataFrame(rows)
    agg = d.groupby("cond")[ERROR_KINDS].sum()
    frac = (agg.T / agg.sum(1)).T * 100
    s = d.groupby(["cond", "cls"])[["found", "gt"]].sum()
    recall = (s["found"] / s["gt"] * 100).unstack()
    return frac.round(1), recall.round(1)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(ap)
    ap.add_argument("--runs", type=Path, help="per-run *.json and *.preds.npz (default: results/<dataset>/runs)")
    ap.add_argument("--synth", type=Path, help="scored pools n{n}_s{seed} (default: synth/<dataset>)")
    ap.add_argument("--splits", type=Path, help="split folders (default: data/splits/<dataset>)")
    ap.add_argument("--images-dir", type=Path, help="real training images (default: the dataset image folder)")
    ap.add_argument("--real-controls", type=Path, default=REAL_CONTROLS, help="VLM scores on real test objects (jsonl)")
    ap.add_argument("--out", type=Path, help="output folder (default: results/<dataset>/report)")
    return ap.parse_args()


def main():
    a = parse_args()
    ds = get_dataset(a.dataset)
    runs = a.runs or ds.runs_dir
    synth = a.synth or ds.synth_dir
    splits = a.splits or ds.split_dir
    out = a.out or ds.report_dir
    out.mkdir(parents=True, exist_ok=True)

    df = load_results(runs, ds.classes)
    df.to_csv(out / "all_runs.csv", index=False)
    print(len(df), "runs")
    print("collapse check (common AP@50 < 75% of median):", collapsed_runs(df).to_dict("records"))
    tables = {n: main_table(df, n, ds.rare) for n in NS}
    for n, t in tables.items():
        t.to_csv(out / f"table_main_n{n}.csv", index=False)
    print(tables[25].to_string())
    scaling_plot(df, ds.rare, out)
    if (df.cond == "filt").any():
        ratio_plot(df, out)
    ratio_table(df).to_csv(out / "table_ratio_ablation.csv")

    gt = load_ground_truth(splits / "full_real")
    bs = bootstrap_table(df, runs, gt, ds.rare_ids)
    bs.to_csv(out / "table_bootstrap.csv", index=False)
    print(bs.to_string())

    filter_pool_stats(synth, ds.rare).to_csv(out / "table_filter_pools.csv", index=False)
    rc = real_control_rates(a.real_controls)
    if rc is not None:
        rc.to_csv(out / "table_filter_real_controls.csv")
    qualitative_grid(ds, synth, splits, a.images_dir or ds.image_dir, out)

    frac, recall = error_breakdown(df, runs, gt, ds.classes, ds.rare_ids)
    frac.to_csv(out / "table_error_breakdown.csv")
    recall.to_csv(out / "table_rare_recall_at_0.5.csv")
    print(frac.to_string())
    print(recall.to_string())


if __name__ == "__main__":
    main()
