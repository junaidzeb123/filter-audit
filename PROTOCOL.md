# Protocol

This file has three parts:

1. **v1 design** – the first study (VOC only, 3 seeds). It was not written as a separate file at the time.
   The summary below is taken from the code and from the v2 protocol, which refers to it.
2. **v2 protocol** – the extensions for the paper. It was fixed on 2026-11-28 at about 17:05, before any v2 result was seen.
3. **Deviations** – every change made after the protocol was fixed, logged when it happened.

## 1. v1 design (context)

- Dataset: Pascal VOC 2007. Common classes: person, car, dog. Rare classes: bicycle, boat, sheep.
- 600 common-only training images (random, seed 1234) are the same in every run.
- Rare-class sizes n ∈ {10, 25, 50, 100} images per class; seeds 0, 1, 2. Split seed rule: `random.Random(seed * 1000 + n)`.
- Generator: one LoRA (rank 16, 800 steps) per rare class, n and seed on SD1.5 Inpainting; inpaint into the split's own images.
- Pool size: 5n generations per class (10n for n = 25). The first r·n generations by generation order form the ratio-r pool.
- Filter: Qwen3-VL-2B, P(yes) to "Is there a {c} in this image?" on the box crop. Keep if P(yes) ≥ 0.5.
- Conditions per (n, seed): real only; real + copy-paste (p = 0.5); real + unfiltered 5n; real + filtered (threshold);
  real + random subset of the same size per class as the filtered one (`random.Random(10_000 + 97 n + seed)`);
  at n = 25 also ratios r ∈ {1, 2, 5, 10}; full real as upper bound.
- Detector: Faster R-CNN MobileNetV3-Large FPN, ImageNet backbone, 6,000 iterations, batch 8, SGD lr 0.01, 500 warm-up, cosine.
- Primary metric: rare-class AP@50 on the VOC2007 test images that contain any of the six classes.
- Human check: one annotator labels a random sample of 200 generations (`random.Random(2026)`) with the rule
  "usable if a recognisable, realistic {c} is present and roughly fills the box".
- Collapse rule: a run is "collapsed" when its common-class AP@50 (same common data in every condition) is below 75% of the
  median over all runs. A collapsed run is re-run once with the same seed and command.

## 2. v2 protocol

### Seeds
5 seeds (0–4) for every v1 condition. Seeds 3 and 4 use the same code, LoRA and generation settings as v1.

### Filter comparison at equal budget
For every pool (n ∈ {10, 25, 50, 100}, seed 0–4), per class, rank the first 5·n generations by a score and keep the top 50% (ceil).
Selectors:

- `q2b`: Qwen3-VL-2B P(yes) to "Is there a {c} in this image?" (the v1 score)
- `q8b`: Qwen3-VL-8B, same question, same crop
- `clip`: CLIP ViT-L/14 category-calibrated score = softmax over the 20 VOC class prompts ("a photo of a {c}"),
  ×100 logit scale, probability of the target class
- `rand`: uniform random 50% (`random.Random(20_000 + 97 n + seed)`)

Detector runs: real + selected synthetic, same budget as v1. The v1 `filt5` (threshold 0.5) and `match5` runs are kept as reported.
Ties (many q2b scores ≈ 1.0) are broken by the raw score value, then by generation order.

### Oracle filter
n = 10, seeds 0–4, 5× pools (150 generations per seed). One annotator labels every generation with the v1 rule.
The 750 images are shown in one shuffled order (`random.Random(7)`).
Runs: `oracle` = real + human-approved only; `orand` = real + random subset of the same per-class size
(`random.Random(30_000 + 97 n + seed)`).

### Human agreement
A second annotator labels the same 200-image sample with the same instructions.
Report Cohen's κ and precision/recall of each filter against each annotator and against their intersection.

### Second dataset
COCO 2017, same design: 3 common classes (person, car, chair) + 3 rare classes (giraffe, fire hydrant, umbrella),
rare n ∈ {10, 25, 50, 100}, 5 seeds, test on val2017. Each rare class is capped at a random 500 train images
(`random.Random(1234)`). Class choice and caps were fixed before generation.

### Primary metric and tests
Rare-class AP@50 on the real test set. Paired image-level bootstrap per n, pooling seeds (B = 1000, `numpy.random.default_rng(0)`),
plus seed-level mean ± std. A difference is called "robust" only when the bootstrap CI excludes 0 and the sign agrees in
≥ 4 of 5 seeds (in general: ≥ k − 1 of k seeds).

## 3. Deviations (logged as they happened)

- **2026-11-28 18:37** – one GPU host went offline. Its two running jobs were re-queued on other hosts (same commands, same seeds).
- **2026-11-28 18:45** – the oracle labels (750 images, n = 10 pools) were made with a *more lenient* standard than the
  200-image audit (the annotator confirmed accepting partial / smaller / slightly odd objects). Usable rate 51% vs 26.5%.
  Both are reported as two standards: "strict" (200-image audit, primary) and "lenient" (oracle set).
  The oracle runs therefore measure a lenient-human filter.
- **2026-11-28 18:48** – COCO scope reduced for time, before any COCO detector result was seen: seeds 0–2 only, main
  comparison only (real, copy-paste, unfiltered 5×, threshold filter, size-matched random, full real). No COCO selector
  comparison, ratio ablation or 10× pool. COCO seed 3/4 n = 100 pools that had already been generated are not used.
- **2026-11-29 02:07** – training collapse, same treatment-independent rule as v1: a run is "collapsed" when its common-class
  AP@50 is below 75% of that dataset's median over all runs (VOC < 0.44, median 0.59; COCO < 0.14, median 0.19).
  Flagged: VOC selclip_n10_s3 (0.27), selclip_n50_s1 (0.30), selclip_n50_s3 (0.26), selq2b_n25_s3 (0.39);
  COCO match5_n50_s0 (0.11). Next-lowest runs: VOC 0.51, COCO 0.16. Each was re-run once with the same seed and command;
  collapsed results are kept in `results/*/runs/collapsed/` and reported in the appendix.
  Outcome: 4 re-runs normal; selclip_n50_s1 collapsed again (common 0.29) and is kept in the main table as-is (one re-run only).
  3 of the 5 collapses (and the repeat) are CLIP-selected runs, so collapse may not be fully treatment-independent for
  CLIP selection. This is reported as a finding, not hidden.
- **2026-11-29** – the second annotator labelled the 200-image audit set (strict rule) with the LAN labelling app
  (`tools/label_app.py`); same instructions, no access to annotator 1's labels.

### Notes added when this repository was built

- The 200-image audit sample was drawn during v1, when only the seed 0–2 pools existed. It is a uniform sample of those
  pools, not of all seed 0–4 pools. `tools/label_app.py sample` reproduces it exactly with its default `--pool-seeds 0 1 2`.
- `results/voc/runs/collapsed/` also holds three v1 collapses (filt5_n50_s1, real_n25_s1, unf1_n25_s0) that were found and
  re-run under the same rule during v1.
