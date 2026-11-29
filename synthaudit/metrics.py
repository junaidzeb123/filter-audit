"""Rare-class AP from saved predictions, paired image-level bootstrap, robustness and collapse rules."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from .boxes import iou_matrix, yolo_to_xyxy
from .io import read_yolo_labels

BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 0
COLLAPSE_FRACTION = 0.75


def load_ground_truth(split_dir) -> dict[str, list[tuple]]:
    gt = {}
    for label_file in sorted((split_dir / "labels/val").glob("*.txt")):
        img_w, img_h = Image.open(split_dir / "images/val" / f"{label_file.stem}.jpg").size
        gt[label_file.stem] = [(c, *yolo_to_xyxy(x, y, w, h, img_w, img_h)) for c, x, y, w, h in read_yolo_labels(label_file)]
    return gt


class MatchedPredictions:
    def __init__(self, npz_path, gt: dict, rare_ids: list[int]):
        z = np.load(npz_path)
        stems = list(z["stems"])
        self.rare_ids = rare_ids
        self.n_img = len(stems)
        self.per_cls = {}
        for ci in rare_ids:
            sel = z["labels"] == ci + 1
            img, box, score = z["img"][sel], z["boxes"][sel], z["scores"][sel]
            tp = np.zeros(len(score), bool)
            n_gt = np.zeros(self.n_img, int)
            by_img = {}
            for k in np.argsort(-score):
                by_img.setdefault(img[k], []).append(k)
            for i, stem in enumerate(stems):
                g = np.array([b[1:] for b in gt[stem] if b[0] == ci]).reshape(-1, 4)
                n_gt[i] = len(g)
                ks = by_img.get(i, [])
                if not ks or not len(g):
                    continue
                m = iou_matrix(box[ks], g)
                used = np.zeros(len(g), bool)
                for r, k in enumerate(ks):
                    j = np.argmax(m[r]) if m.shape[1] else -1
                    if j >= 0 and m[r, j] >= 0.5 and not used[j]:
                        used[j] = True
                        tp[k] = True
            order = np.argsort(-score)
            self.per_cls[ci] = (img[order], tp[order], n_gt)

    def ap(self, ci: int, weights: np.ndarray) -> float:
        img, tp, n_gt = self.per_cls[ci]
        w = weights[img]
        ctp = np.cumsum(w * tp)
        cfp = np.cumsum(w * ~tp)
        npos = (weights * n_gt).sum()
        if npos == 0:
            return np.nan
        rec = ctp / npos
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[0], prec, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    def rare_ap(self, weights: np.ndarray) -> float:
        return np.nanmean([self.ap(c, weights) for c in self.rare_ids])


def sign_agreement(per_seed: list[float]) -> int:
    return int(max(sum(d > 0 for d in per_seed), sum(d < 0 for d in per_seed)))


def is_robust(lo: float, hi: float, per_seed: list[float]) -> bool:
    return bool((lo > 0 or hi < 0) and sign_agreement(per_seed) >= max(1, len(per_seed) - 1))


def paired_bootstrap(runs_a: list[MatchedPredictions], runs_b: list[MatchedPredictions], rng: np.random.Generator,
                     B: int = BOOTSTRAP_B) -> dict:
    n_img = runs_a[0].n_img
    ones = np.ones(n_img)
    per_seed = [x.rare_ap(ones) - y.rare_ap(ones) for x, y in zip(runs_a, runs_b)]
    diffs = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float)
        diffs.append(np.mean([x.rare_ap(w) - y.rare_ap(w) for x, y in zip(runs_a, runs_b)]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"point": np.mean(per_seed), "lo": lo, "hi": hi, "p": max(p, 1 / B), "per_seed": per_seed}


def collapsed_runs(df: pd.DataFrame, fraction: float = COLLAPSE_FRACTION) -> pd.DataFrame:
    limit = fraction * df.common_map50.median()
    return df[df.common_map50 < limit][["run", "common_map50"]]
