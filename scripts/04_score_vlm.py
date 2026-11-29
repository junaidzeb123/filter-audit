"""Score each generated object with a Qwen3-VL yes/no question (P(yes) on the box crop).

Example: python scripts/04_score_vlm.py --dataset voc --pools synth/voc/n10_s0 --controls
         python scripts/04_score_vlm.py --pools synth/voc/n10_s0 --model Qwen/Qwen3-VL-8B-Instruct --tag _q8b --present-only
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from synthaudit.boxes import crop_box, yolo_to_xyxy
from synthaudit.config import Q2B_MODEL, add_dataset_arg, get_dataset
from synthaudit.io import read_jsonl

Q_PRESENT = "Is there a {c} in this image? Answer with yes or no."
Q_FIT = "Does this image show a single, realistic, complete {c} that fills most of the picture? Answer with yes or no."
REAL_CONTROL_LIMIT = 300


class Judge:
    def __init__(self, device, model=Q2B_MODEL):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16).to(device).eval()
        self.device = device
        tok = self.proc.tokenizer
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]

    @torch.no_grad()
    def p_yes(self, image, question):
        msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
        inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                            return_tensors="pt").to(self.device)
        logits = self.model(**inp).logits[0, -1].float()
        y = torch.logsumexp(logits[self.yes], 0)
        n = torch.logsumexp(logits[self.no], 0)
        return torch.sigmoid(y - n).item()

    def score(self, crop, cls):
        return self.p_yes(crop, Q_PRESENT.format(c=cls)), self.p_yes(crop, Q_FIT.format(c=cls))


def score_pool(judge, pool: Path, image_dir: Path, controls: bool, tag: str = "", present_only: bool = False):
    out = pool / f"vlm_scores{tag}.jsonl"
    done = {r["name"] for r in read_jsonl(out)} if out.exists() else set()
    meta = read_jsonl(pool / "meta.jsonl")
    with open(out, "a") as f:
        for k, m in enumerate(meta):
            if m["name"] in done:
                continue
            crop = crop_box(Image.open(pool / "images" / f"{m['name']}.jpg").convert("RGB"), m["box"])
            if present_only:
                p_present, p_fit = judge.p_yes(crop, Q_PRESENT.format(c=m["cls"])), None
            else:
                p_present, p_fit = judge.score(crop, m["cls"])
            rec = {"name": m["name"], "cls": m["cls"], "p_present": p_present, "p_fit": p_fit}
            if controls:
                background = Image.open(image_dir / f"{m['bg']}.jpg").convert("RGB")
                b1, b2 = judge.score(crop_box(background, m["box"]), m["cls"])
                rec.update({"bg_p_present": b1, "bg_p_fit": b2})
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 200 == 0:
                print(pool.name, k, len(meta), flush=True)


def score_real_test_objects(judge, split: Path, out: Path, classes: list[str], n_common: int):
    records = []
    for label_file in sorted((split / "labels/val").glob("*.txt")):
        for line in label_file.read_text().splitlines():
            c, x, y, w, h = line.split()
            c = int(c)
            if c < n_common:
                continue
            records.append((label_file.stem, classes[c], float(x), float(y), float(w), float(h)))
    records = [r for r in records if r[4] * r[5] > 0.01][:REAL_CONTROL_LIMIT]
    with open(out, "w") as f:
        for stem, cls, x, y, w, h in records:
            image = Image.open(split / "images/val" / f"{stem}.jpg").convert("RGB")
            box = yolo_to_xyxy(x, y, w, h, *image.size)
            p_present, p_fit = judge.score(crop_box(image, box), cls)
            f.write(json.dumps({"stem": stem, "cls": cls, "p_present": p_present, "p_fit": p_fit}) + "\n")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(ap)
    ap.add_argument("--pools", type=Path, nargs="*", default=[], help="pool folders to score (writes vlm_scores<tag>.jsonl)")
    ap.add_argument("--controls", action="store_true", help="also score the same box on the original background image")
    ap.add_argument("--real-split", type=Path, help="split folder whose real test objects are scored as a control")
    ap.add_argument("--real-out", type=Path, help="output jsonl for --real-split")
    ap.add_argument("--images-dir", type=Path, help="real background images (default: the dataset image folder)")
    ap.add_argument("--device", default="cuda:0", help="torch device")
    ap.add_argument("--model", default=Q2B_MODEL, help="Hugging Face model id")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. _q8b")
    ap.add_argument("--present-only", action="store_true", help="ask only the presence question")
    return ap.parse_args()


def main():
    a = parse_args()
    ds = get_dataset(a.dataset)
    judge = Judge(torch.device(a.device), a.model)
    if a.real_split:
        score_real_test_objects(judge, a.real_split, a.real_out, ds.classes, len(ds.common))
    for pool in a.pools:
        score_pool(judge, pool, a.images_dir or ds.image_dir, a.controls, a.tag, a.present_only)


if __name__ == "__main__":
    main()
