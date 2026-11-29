# Does the Filter Deserve the Credit?

Code, splits, scores, human labels and results for the paper
**"Does the Filter Deserve the Credit? Auditing VLM Filtering of Diffusion-Generated Data for Low-Data Object Detection"**.

## What is this study?

Many pipelines make extra training images with a diffusion model.
Then a filter (a vision-language model or CLIP) throws away the bad ones.
When the detector gets better, people give the credit to the generator and the filter together.
Nobody checks the filter on its own.

We check it. We work in the low-data case: a rare class has only 10, 25, 50 or 100 real training images.

The pipeline:

1. Fine-tune a LoRA on Stable Diffusion 1.5 Inpainting, one per rare class, using only the n real images.
2. Inpaint new objects into real photos. The box we inpaint is the label, so labels are free.
3. Score every generated object with Qwen3-VL-2B, Qwen3-VL-8B and CLIP.
4. Train the same small detector (Faster R-CNN, MobileNetV3) under many data conditions.
5. Compare the conditions, and compare the filters with labels from two humans.

Datasets: Pascal VOC 2007 (rare: bicycle, boat, sheep) and COCO 2017 (rare: giraffe, fire hydrant, umbrella).
In total: 288 detector runs, 96 LoRAs, 3 to 5 seeds per condition.

## Main results

Rare-class AP@50 (%) on the real test set, mean ± std over seeds (VOC: 5 seeds, COCO: 3 seeds).
n is the number of real images per rare class. Synthetic data is 5n generations per class.

| Condition                              | VOC n=10   | VOC n=25   | COCO n=10  | COCO n=25  |
|----------------------------------------|------------|------------|------------|------------|
| Real only                              | 21.0 ± 3.1 | 36.7 ± 1.6 | 22.6 ± 4.9 | 32.0 ± 2.9 |
| Real + copy-paste                      | 20.5 ± 4.8 | 36.7 ± 1.9 | 31.8 ± 1.1 | 38.3 ± 3.2 |
| Real + unfiltered synthetic            | 22.8 ± 3.2 | 35.2 ± 1.7 | 27.2 ± 3.6 | 33.0 ± 3.2 |
| Real + random subset (same size)       | 20.9 ± 6.0 | 36.1 ± 1.9 | 28.2 ± 3.8 | 33.2 ± 2.4 |
| Real + VLM-filtered synthetic          | 23.1 ± 3.5 | 36.4 ± 1.8 | 25.7 ± 8.0 | 34.4 ± 3.3 |
| Real + human-filtered synthetic        | 23.8 ± 3.3 | –          | –          | –          |
| Full real (upper bound)                | 53.9 ± 0.9 | 53.9 ± 0.9 | 52.8 ± 0.3 | 52.8 ± 0.3 |

Filter audit (VOC, 200 random generations, two annotators, Cohen's κ = 0.72):

- Every filter keeps (almost) all usable generations: recall ≥ 0.98.
- But about half of what a filter keeps is not usable: precision 0.46 to 0.62.
- The filters still rank generations well: AUC > 0.9.

In short: synthetic data helps most with 10 real images per class.
From 25 images on, it adds at most about 2 points.
On COCO, plain copy-paste of the real objects beats filtered generation at every n.
15 more real images per class are worth much more than any filter.

All tables and figures are in [`results/voc/report`](results/voc/report) and [`results/coco/report`](results/coco/report).
The paired bootstrap tests are in `table_bootstrap.csv`.

## Repository layout

```
README.md            this file
PROTOCOL.md          the design we fixed before the results, and every deviation
requirements.txt     package versions we used
pyproject.toml       makes `synthaudit` installable (pip install -e .)
synthaudit/          shared library
  config.py          datasets, classes, constants, default paths
  splits.py          VOC/COCO loading and low-data split sampling
  boxes.py           box geometry and image crops
  subsets.py         rules that turn scores into training lists
  metrics.py         rare-class AP, paired bootstrap, robust rule, collapse rule
  labelling.py       which generations humans label
  io.py              small file helpers
scripts/             the pipeline, one numbered step per file
tools/
  label_app.py       LAN labelling app for annotators
  run_queue.py       runs every job on several GPUs (local + ssh hosts)
  hosts.example.json example hosts file for run_queue.py
labels/              human labels (annotators A1 and A2)
lists/{voc,coco}/    the synthetic subset lists used for every detector run
synth/{voc,coco}/    per-pool metadata and filter scores (meta.jsonl, *scores*.jsonl); images are not in git
results/{voc,coco}/
  runs/              one metrics JSON per detector run; runs/collapsed/ holds runs that were re-run
  report/            final tables (CSV) and figures
results/voc/vlm_real_controls.jsonl   VLM scores on real test objects
paper/               LaTeX sources, refs.bib and figures
```

Files not in git (too large): the datasets (`data/`), the generated images (`synth/*/*/images`, `synth/*/*/labels`),
LoRA weights (`loras/`), detector weights (`*.pt`) and per-image predictions (`*.preds.npz`).

## Setup

You need Python 3.10+ and one CUDA GPU.
`requirements.txt` lists the versions of the environment used for scoring, analysis and part of the detector runs.
LoRA training, generation and Qwen3-VL-8B scoring ran on other machines whose exact versions were not recorded.

```bash
git clone https://github.com/junaidzeb123/filter-audit
cd filter-audit
pip install -r requirements.txt
pip install -e .
```

Run every command from the repository root.

Download the Stable Diffusion 1.5 Inpainting weights in diffusers format to `models/stable-diffusion-inpainting`
(or pass `--sd-model <folder or hub id>` to step 3). The Qwen3-VL and CLIP models download from Hugging Face on first use.

## Reproduce step by step

Every script has `--help`. Every script takes `--dataset voc` (default) or `--dataset coco`.

**1. Get the data.**
VOC 2007: put `VOCdevkit/VOC2007` (trainval + test) in `data/voc/`.
COCO 2017: put `instances_train2017.json` and `instances_val2017.json` in `data/coco/annotations/`.

**2. Build the splits.**

```bash
python scripts/01_prepare_voc.py
python scripts/02_prepare_coco.py --download    # --download fetches only the needed COCO images
```

This writes `data/splits/{voc,coco}/full_real` and `real_n{n}_s{seed}` (labels in YOLO text format, images as symlinks).

**3. Train LoRAs and generate.** For each rare class of a split, then for the split:

```bash
python scripts/03_generate.py train-lora --split data/splits/voc/real_n10_s0 --cls bicycle --seed 0 --out loras/voc/n10_s0/bicycle
python scripts/03_generate.py generate --split data/splits/voc/real_n10_s0 --lora-root loras/voc/n10_s0 \
    --out synth/voc/n10_s0 --per-class 50 --seed 0
```

`--per-class` is 5n, or 10n for VOC n=25 (for the ratio study).

**4. Score with the VLMs.**

```bash
python scripts/04_score_vlm.py --pools synth/voc/n10_s0 --controls
python scripts/04_score_vlm.py --pools synth/voc/n10_s0 --model Qwen/Qwen3-VL-8B-Instruct --tag _q8b --present-only
```

**5. Score with CLIP.**

```bash
python scripts/05_score_clip.py --pools synth/voc/n10_s0
```

**6. Build the subset lists.**

```bash
python scripts/06_build_subsets.py --dataset voc
python scripts/06_build_subsets.py --dataset coco
```

This rebuilds `lists/` exactly from the score files in `synth/` and the oracle labels.

**7. Train the detectors.**

```bash
python scripts/07_train_detector.py --data data/splits/voc/real_n10_s0 --seed 0 --out results/voc/runs/real_n10_s0.json
python scripts/07_train_detector.py --data data/splits/voc/real_n10_s0 --seed 0 \
    --extra synth/voc/n10_s0:lists/voc/filt5_n10_s0.txt --out results/voc/runs/filt5_n10_s0.json
python scripts/07_train_detector.py --data data/splits/voc/real_n10_s0 --seed 0 --copypaste 0.5 --out results/voc/runs/cp_n10_s0.json
```

The run name decides the condition (for example `filt5_n10_s0`, `selq8b_n25_s3`, `oracle_n10_s2`).
To run all 394 jobs (generation, scoring and the 288 detector runs) on several GPUs, use the queue:

```bash
cp tools/hosts.example.json tools/hosts.json    # edit host names, GPUs and paths
python tools/run_queue.py --hosts tools/hosts.json list
python tools/run_queue.py --hosts tools/hosts.json run
```

**8. Analyse.**

```bash
python scripts/08_analyze.py --dataset voc
python scripts/08_analyze.py --dataset coco
```

This needs the `*.preds.npz` files next to the run JSONs (for the bootstrap and error tables).

**9. Audit the filters against the human labels.**

```bash
python scripts/09_filter_audit.py
```

This runs from the repository alone: it only needs `labels/` and the score files in `synth/voc/`.

**Human labelling (optional).** `python tools/label_app.py sample` draws the 200-image audit set.
`python tools/label_app.py serve` starts the labelling app on your local network.
`python tools/label_app.py export` writes one `id,human_ok` CSV per annotator.

## Human labels

| File                         | What                                                                    |
|------------------------------|-------------------------------------------------------------------------|
| `labels/audit200_sample.json`| the 200 random generations of the audit (drawn from the seed 0–2 pools) |
| `labels/audit200_A1.csv`     | annotator A1, strict rule                                               |
| `labels/audit200_A2.csv`     | annotator A2, strict rule                                               |
| `labels/oracle750_A1.csv`    | annotator A1, all 750 generations of the VOC n=10 pools (lenient rule)  |

Rule: "usable if a recognisable, realistic object of the class is present and roughly fills the box".
`human_ok` is 1 for usable and 0 for not usable.

## Hardware and runtimes

We used six consumer GPUs: one RTX 3060, two RTX 3080 and three RTX 4090.

| Step                         | Time (RTX 4090)          | Count                   |
|------------------------------|--------------------------|-------------------------|
| LoRA training                | about 3.5 min per class  | 96 LoRAs                |
| Generation                   | about 1 s per image      | about 27,000 images     |
| Detector run (6,000 iters)   | about 6 min              | 288 runs                |
| VLM / CLIP scoring           | minutes per pool         | 32 pools                |

The full study is roughly 45 GPU-hours (RTX 4090 equivalent).

## Notes

- Older run JSONs store the paths used during the study (`data/yolo/...`, `synth/n10_s0`, `lists/...`).
  In this repository the same files live in `data/splits/voc`, `synth/voc`, `lists/voc` and so on. Only the folder names changed.
- Detector training on GPU is not bit-exact between runs (CUDA kernels and mixed precision).
  Splits, lists, scores from the VLM and all analysis outputs are exactly reproducible.

## Citation

If you use this code or data, please cite:

```bibtex
@misc{zeb2026filteraudit,
  title  = {Does the Filter Deserve the Credit? Auditing VLM Filtering of Diffusion-Generated Data for Low-Data Object Detection},
  author = {Zeb, Junaid},
  year   = {2026},
  url    = {https://github.com/junaidzeb123/filter-audit}
}
```

## License

MIT, see [LICENSE](LICENSE).
