"""Score each generated object with CLIP ViT-L/14 (category-calibrated softmax over the dataset class prompts).

Example: python scripts/05_score_clip.py --dataset voc --pools synth/voc/n10_s0
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from synthaudit.boxes import crop_box
from synthaudit.config import CLIP_MODEL, add_dataset_arg, get_dataset
from synthaudit.io import read_jsonl


class ClipScorer:
    def __init__(self, device, classes, model=CLIP_MODEL):
        from transformers import CLIPModel, CLIPProcessor
        self.proc = CLIPProcessor.from_pretrained(model)
        self.model = CLIPModel.from_pretrained(model, torch_dtype=torch.float16).to(device).eval()
        self.device = device
        self.classes = classes
        text = self.proc(text=[f"a photo of a {c}" for c in classes], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            e = self.model.text_projection(self.model.text_model(**text).pooler_output)
        self.text_emb = e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def score(self, images, classes):
        x = self.proc(images=images, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
        e = self.model.visual_projection(self.model.vision_model(pixel_values=x).pooler_output)
        e = e / e.norm(dim=-1, keepdim=True)
        sim = e @ self.text_emb.T
        prob = (100 * sim.float()).softmax(-1)
        idx = torch.tensor([self.classes.index(c) for c in classes], device=self.device)
        rows = torch.arange(len(classes), device=self.device)
        return sim[rows, idx].float().tolist(), prob[rows, idx].tolist()


def score_pool(scorer, pool: Path, batch_size: int = 64):
    meta = read_jsonl(pool / "meta.jsonl")
    with open(pool / "clip_scores.jsonl", "w") as f:
        for i in range(0, len(meta), batch_size):
            chunk = meta[i:i + batch_size]
            crops = [crop_box(Image.open(pool / "images" / f"{m['name']}.jpg").convert("RGB"), m["box"]) for m in chunk]
            sim, prob = scorer.score(crops, [m["cls"] for m in chunk])
            for m, s, p in zip(chunk, sim, prob):
                f.write(json.dumps({"name": m["name"], "cls": m["cls"], "clip_sim": s, "clip_prob": p}) + "\n")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(ap)
    ap.add_argument("--pools", type=Path, nargs="+", required=True, help="pool folders to score (writes clip_scores.jsonl)")
    ap.add_argument("--device", default="cuda:0", help="torch device")
    return ap.parse_args()


def main():
    a = parse_args()
    scorer = ClipScorer(torch.device(a.device), get_dataset(a.dataset).clip_classes)
    for pool in a.pools:
        score_pool(scorer, pool)
        print("done", pool, flush=True)


if __name__ == "__main__":
    main()
