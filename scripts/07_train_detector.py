"""Train Faster R-CNN MobileNetV3-FPN on a split (+ optional synthetic lists) and evaluate on the real test set.

Example: python scripts/07_train_detector.py --dataset voc --data data/splits/voc/real_n10_s0 --seed 0 --out results/voc/runs/real_n10_s0.json
         python scripts/07_train_detector.py --data data/splits/voc/real_n10_s0 --seed 0 \\
             --extra synth/voc/n10_s0:lists/voc/filt5_n10_s0.txt --out results/voc/runs/filt5_n10_s0.json
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

from synthaudit.boxes import yolo_to_xyxy
from synthaudit.config import DET_ITERS, add_dataset_arg, get_dataset
from synthaudit.io import list_split, read_yolo_labels


class DetectionSet(Dataset):
    def __init__(self, items, train, copypaste=0.0, bank=None, seed=0):
        self.items, self.train, self.copypaste, self.bank = items, train, copypaste, bank or []
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def paste_rare_crops(self, image, boxes, classes):
        w, h = image.size
        for _ in range(self.rng.randint(1, 2)):
            crop, c = self.rng.choice(self.bank)
            s = self.rng.uniform(0.6, 1.4)
            cw, ch = max(8, int(crop.width * s)), max(8, int(crop.height * s))
            if cw >= w or ch >= h:
                continue
            crop2 = crop.resize((cw, ch))
            if self.rng.random() < 0.5:
                crop2 = crop2.transpose(Image.FLIP_LEFT_RIGHT)
            px, py = self.rng.randint(0, w - cw), self.rng.randint(0, h - ch)
            image.paste(crop2, (px, py))
            boxes.append([px, py, px + cw, py + ch])
            classes.append(c)

    def __getitem__(self, i):
        path, labels = self.items[i]
        image = Image.open(path).convert("RGB")
        w, h = image.size
        boxes = [yolo_to_xyxy(x, y, bw, bh, w, h) for _, x, y, bw, bh in labels]
        classes = [c for c, *_ in labels]
        if self.train and self.copypaste > 0 and self.bank and self.rng.random() < self.copypaste:
            self.paste_rare_crops(image, boxes, classes)
        if self.train and self.rng.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            w = image.size[0]
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor([c + 1 for c in classes], dtype=torch.int64)}
        return to_tensor(image), target


def build_rare_bank(items, rare_ids):
    bank = []
    for path, labels in items:
        image = None
        for c, x, y, bw, bh in labels:
            if c in rare_ids:
                if image is None:
                    image = Image.open(path).convert("RGB")
                w, h = image.size
                box = (int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h))
                if box[2] - box[0] > 10 and box[3] - box[1] > 10:
                    bank.append((image.crop(box), c))
    return bank


def collate(batch):
    return tuple(zip(*batch))


def make_model(num_classes):
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
                                               min_size=480, max_size=640, trainable_backbone_layers=6)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, num_classes + 1)
    return model


def save_predictions(path, items, preds):
    idx = np.concatenate([np.full(len(p["scores"]), i) for i, p in enumerate(preds)])
    np.savez_compressed(path, img=idx.astype(np.int32), stems=np.array([p.stem for p, _ in items]),
                        boxes=torch.cat([p["boxes"] for p in preds]).numpy().astype(np.float32),
                        scores=torch.cat([p["scores"] for p in preds]).numpy().astype(np.float32),
                        labels=torch.cat([p["labels"] for p in preds]).numpy().astype(np.int16))


@torch.no_grad()
def evaluate(model, items, device, classes, rare_ids, bs=16, pred_out=None):
    model.eval()
    loader = DataLoader(DetectionSet(items, False), batch_size=bs, shuffle=False, num_workers=6, collate_fn=collate)
    m = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    m50 = MeanAveragePrecision(iou_type="bbox", class_metrics=True, iou_thresholds=[0.5])
    preds = []
    for images, targets in loader:
        out = model([i.to(device) for i in images])
        batch = [{k: v.cpu() for k, v in o.items()} for o in out]
        preds.extend(batch)
        m.update(batch, list(targets))
        m50.update(batch, list(targets))
    if pred_out:
        save_predictions(pred_out, items, preds)
    r = m.compute()
    per = {classes[c - 1]: r["map_per_class"].tolist()[k] for k, c in enumerate(r["classes"].tolist())}
    r50 = m50.compute()
    per50 = {classes[c - 1]: r50["map_per_class"].tolist()[k] for k, c in enumerate(r50["classes"].tolist())}
    rare = [k for k in classes if k in per and classes.index(k) in rare_ids]
    return {"map": r["map"].item(), "map50": r["map_50"].item(), "per_class_map": per, "per_class_map50": per50,
            "rare_map": float(np.mean([per[k] for k in rare])), "rare_map50": float(np.mean([per50[k] for k in rare]))}


def load_train_items(data: Path, extras: list[str]):
    items = list_split(data, "train")
    for extra in extras:
        pool, list_file = extra.split(":")
        pool = Path(pool)
        for name in Path(list_file).read_text().split():
            items.append((pool / "images" / f"{name}.jpg", read_yolo_labels(pool / "labels" / f"{name}.txt")))
    return items


def warmup_cosine(warmup, total):
    return lambda i: (i + 1) / warmup if i < warmup else 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup)))


def train(model, loader, params, a, device):
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=4e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(a.warmup, a.iters))
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    it = 0
    run, nrun = 0.0, 0
    model.train()
    while it < a.iters:
        for images, targets in loader:
            images = [i.to(device) for i in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(model(images, targets).values())
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                it += 1
                sched.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            nrun += 1
            it += 1
            if it % 500 == 0:
                print(f"it {it}/{a.iters} loss {run / max(1, nrun):.4f} t {time.time() - t0:.0f}s", flush=True)
                run, nrun = 0.0, 0
            if it >= a.iters:
                break
    return t0


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(ap)
    ap.add_argument("--data", type=Path, required=True, help="split folder with images/ and labels/ (train, val)")
    ap.add_argument("--extra", nargs="*", default=[], help="synthetic data as POOL_DIR:LIST_FILE (one or more)")
    ap.add_argument("--iters", type=int, default=DET_ITERS, help="training iterations")
    ap.add_argument("--warmup", type=int, default=500, help="linear warm-up iterations")
    ap.add_argument("--bs", type=int, default=8, help="batch size")
    ap.add_argument("--lr", type=float, default=0.01, help="SGD learning rate")
    ap.add_argument("--copypaste", type=float, default=0.0, help="probability of pasting real rare-class crops into an image")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--out", required=True, help="metrics JSON; the model (.pt) and predictions (.preds.npz) go next to it")
    ap.add_argument("--device", default="cuda:0", help="torch device")
    return ap.parse_args()


def main():
    a = parse_args()
    ds = get_dataset(a.dataset)
    torch.multiprocessing.set_sharing_strategy("file_system")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    train_items = load_train_items(a.data, a.extra)
    test_items = list_split(a.data, "val")
    bank = build_rare_bank(train_items, ds.rare_ids) if a.copypaste > 0 else None
    train_set = DetectionSet(train_items, True, a.copypaste, bank, a.seed)
    loader = DataLoader(train_set, batch_size=a.bs, shuffle=True, num_workers=6, collate_fn=collate, drop_last=True)
    model = make_model(len(ds.classes)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    t0 = train(model, loader, params, a, device)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    res = evaluate(model, test_items, device, ds.classes, ds.rare_ids, pred_out=out.with_suffix(".preds.npz"))
    res.update({"train_images": len(train_items), "iters": a.iters, "seed": a.seed, "data": str(a.data), "extra": a.extra,
                "copypaste": a.copypaste, "train_seconds": time.time() - t0})
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("map", "map50", "rare_map", "rare_map50")}))


if __name__ == "__main__":
    main()
