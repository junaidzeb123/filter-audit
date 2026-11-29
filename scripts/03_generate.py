"""Train a per-class LoRA on SD1.5-inpainting and inpaint new rare-class objects into real split images.

Example: python scripts/03_generate.py train-lora --split data/splits/voc/real_n10_s0 --cls bicycle --seed 0 --out loras/voc/n10_s0/bicycle
         python scripts/03_generate.py generate --split data/splits/voc/real_n10_s0 --lora-root loras/voc/n10_s0 --out synth/voc/n10_s0 --per-class 50 --seed 0
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from synthaudit.boxes import GEN_RES, box_mask, context_square, max_overlap_fraction, yolo_to_xyxy
from synthaudit.config import LORA_STEPS, SD_INPAINT_DIR, add_dataset_arg, get_dataset
from synthaudit.io import format_yolo_labels, list_split

NEGATIVE_PROMPT = "blurry, deformed, distorted, cartoon, drawing, text, watermark, low quality"
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0"]


def to_xyxy(label, img_w, img_h):
    _, x, y, w, h = label
    return yolo_to_xyxy(x, y, w, h, img_w, img_h)


def class_instances(items, cls_id, stems):
    return [(path, lab) for path, labels in items if path.stem in stems for lab in labels if lab[0] == cls_id]


def rare_stems(split: Path) -> set:
    return set(json.loads((split / "rare_stems.json").read_text()))


def load_pipeline(model_dir, device):
    from diffusers import StableDiffusionInpaintPipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained(model_dir, torch_dtype=torch.float16, variant="fp16", safety_checker=None,
                                                          requires_safety_checker=False)
    return pipe.to(device)


def training_crops(instances):
    crops = []
    for path, lab in instances:
        image = Image.open(path).convert("RGB")
        w, h = image.size
        box = to_xyxy(lab, w, h)
        if box[2] - box[0] < 12 or box[3] - box[1] < 12:
            continue
        crop = context_square(box, w, h)
        crops.append((image.crop(crop).resize((GEN_RES, GEN_RES), Image.BICUBIC), box_mask(box, crop)))
    return crops


def lora_batch(crops, rng, batch_size, device):
    images, masks = [], []
    for _ in range(batch_size):
        image, mask = rng.choice(crops)
        if rng.random() < 0.5:
            image, mask = image.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
        images.append(torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float() / 127.5 - 1)
        masks.append(torch.from_numpy(np.asarray(mask)).float()[None] / 255.0)
    x = torch.stack(images).to(device, torch.float16)
    m = (torch.stack(masks).to(device) > 0.5).half()
    return x, m


def train_lora(a):
    from diffusers import DDPMScheduler
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    ds = get_dataset(a.dataset)
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    instances = class_instances(list_split(a.split, "train"), ds.classes.index(a.cls), rare_stems(a.split))
    pipe = load_pipeline(a.sd_model, device)
    vae, unet, text_encoder, tokenizer = pipe.vae, pipe.unet, pipe.text_encoder, pipe.tokenizer
    scheduler = DDPMScheduler.from_pretrained(a.sd_model, subfolder="scheduler")
    for module in (vae, unet, text_encoder):
        module.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    unet.enable_gradient_checkpointing()
    unet.train()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
    with torch.no_grad():
        ids = tokenizer([f"a photo of a {a.cls}"], padding="max_length", max_length=tokenizer.model_max_length,
                        return_tensors="pt").input_ids.to(device)
        emb = text_encoder(ids)[0]
    crops = training_crops(instances)
    if not crops:
        raise SystemExit("no instances")
    t0 = time.time()
    for step in range(a.steps):
        x, mk = lora_batch(crops, rng, a.bs, device)
        with torch.no_grad():
            lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
            masked_lat = vae.encode(x * (1 - mk)).latent_dist.sample() * vae.config.scaling_factor
            mask_lat = F.interpolate(mk, size=lat.shape[-2:])
        noise = torch.randn_like(lat)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (lat.shape[0],), device=device)
        noisy = scheduler.add_noise(lat, noise, t)
        inp = torch.cat([noisy, mask_lat, masked_lat], 1)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(inp, t, emb.expand(lat.shape[0], -1, -1)).sample
        loss = ((pred.float() - noise.float()) ** 2 * (1 + 2 * mask_lat)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} t {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.half().cpu() for k, v in get_peft_model_state_dict(unet).items()}
    torch.save({"state": state, "rank": a.rank, "cls": a.cls, "instances": len(crops), "steps": a.steps}, out / "lora.pt")
    print("saved", out, len(crops), "instances", f"{time.time() - t0:.0f}s")


def box_shapes(instances):
    shapes = []
    for path, lab in instances:
        w0, h0 = Image.open(path).size
        if lab[3] * w0 >= 40 and lab[4] * h0 >= 40:
            shapes.append((lab[3], lab[4]))
    if len(shapes) < 3:
        shapes = [(lab[3], lab[4]) for _, lab in instances]
    return shapes


def place_box(rng, bw, bh, context, items):
    for source in (context, context, items):
        bg_path, bg_labels = rng.choice(source)
        image = Image.open(bg_path).convert("RGB")
        w, h = image.size
        existing = [to_xyxy(lab, w, h) for lab in bg_labels]
        for _ in range(60):
            cx, cy = rng.uniform(bw / 2, 1 - bw / 2), rng.uniform(bh / 2, 1 - bh / 2)
            cand = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
            if all(max_overlap_fraction(cand, e) < 0.05 for e in existing):
                return bg_path, bg_labels, image, cand
    return None


def inpaint(pipe, image, box, cls, gseed, a, device):
    w, h = image.size
    crop = context_square(box, w, h)
    context = image.crop(crop).resize((GEN_RES, GEN_RES), Image.BICUBIC)
    mask = box_mask(box, crop)
    g = torch.Generator(device).manual_seed(gseed)
    result = pipe(prompt=f"a photo of a {cls}", negative_prompt=NEGATIVE_PROMPT, image=context, mask_image=mask,
                  num_inference_steps=a.steps, guidance_scale=a.cfg, generator=g, height=GEN_RES, width=GEN_RES).images[0]
    side = crop[2] - crop[0]
    result = result.resize((side, side), Image.BICUBIC)
    soft_mask = mask.resize((side, side)).filter(ImageFilter.GaussianBlur(2))
    patch = image.crop(crop)
    patch.paste(result, (0, 0), soft_mask)
    image.paste(patch, crop[:2])
    return crop


def load_lora(pipe, lora_path, device, adapter_added):
    from peft import LoraConfig
    from peft.utils import set_peft_model_state_dict
    ck = torch.load(lora_path, map_location="cpu")
    if not adapter_added:
        pipe.unet.add_adapter(LoraConfig(r=ck["rank"], lora_alpha=ck["rank"], target_modules=LORA_TARGETS))
    set_peft_model_state_dict(pipe.unet, {k: v.to(device) for k, v in ck["state"].items()})
    pipe.unet.half()


def generate(a):
    ds = get_dataset(a.dataset)
    device = torch.device(a.device)
    items = list_split(a.split, "train")
    stems = rare_stems(a.split)
    pipe = load_pipeline(a.sd_model, device)
    pipe.set_progress_bar_config(disable=True)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    meta_file = open(out / "meta.jsonl", "a")
    done = {p.stem for p in (out / "images").glob("*.jpg")}
    for ci, cls in enumerate(ds.rare):
        cid = ds.classes.index(cls)
        load_lora(pipe, Path(a.lora_root) / cls / "lora.pt", device, adapter_added=ci > 0)
        instances = class_instances(items, cid, stems)
        shapes = box_shapes(instances)
        context = [it for it in items if it[0].stem in stems and any(lab[0] == cid for lab in it[1])]
        context_stems = {c[0].stem for c in context}
        rng = random.Random(a.seed * 7919 + cid)
        made = 0
        k = 0
        while made < a.per_class:
            name = f"{cls}_{k:05d}"
            k += 1
            bw, bh = rng.choice(shapes)
            j = rng.uniform(0.85, 1.15)
            bw, bh = min(bw * j, 0.95), min(bh * rng.uniform(0.9, 1.1) * j, 0.95)
            gseed = rng.randrange(1 << 30)
            if name in done:
                made += 1
                continue
            placed = place_box(rng, bw, bh, context, items)
            if placed is None:
                continue
            bg_path, bg_labels, image, box = placed
            w, h = image.size
            crop = inpaint(pipe, image, box, cls, gseed, a, device)
            image.save(out / "images" / f"{name}.jpg", quality=92)
            labels = list(bg_labels) + [(cid, (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h, (box[2] - box[0]) / w, (box[3] - box[1]) / h)]
            (out / "labels" / f"{name}.txt").write_text(format_yolo_labels(labels))
            meta_file.write(json.dumps({"name": name, "cls": cls, "bg": bg_path.stem, "box": [round(v, 1) for v in box], "crop": crop,
                                        "gseed": gseed, "order": made, "ctx": bg_path.stem in context_stems}) + "\n")
            meta_file.flush()
            made += 1
            if made % 50 == 0:
                print(cls, made, "/", a.per_class, flush=True)
    meta_file.close()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-lora", help="fine-tune one LoRA for one rare class on the n real images of a split")
    add_dataset_arg(t)
    t.add_argument("--split", type=Path, required=True, help="split folder, e.g. data/splits/voc/real_n10_s0")
    t.add_argument("--cls", required=True, help="rare class name")
    t.add_argument("--out", required=True, help="output folder for lora.pt")
    t.add_argument("--steps", type=int, default=LORA_STEPS, help="training steps")
    t.add_argument("--bs", type=int, default=4, help="batch size")
    t.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate")
    t.add_argument("--rank", type=int, default=16, help="LoRA rank (alpha = rank)")
    t.add_argument("--seed", type=int, default=0, help="random seed")
    t.add_argument("--device", default="cuda:0", help="torch device")
    t.add_argument("--sd-model", default=str(SD_INPAINT_DIR), help="local SD1.5-inpainting diffusers folder or hub id")
    g = sub.add_parser("generate", help="inpaint new objects for every rare class into split images")
    add_dataset_arg(g)
    g.add_argument("--split", type=Path, required=True, help="split folder, e.g. data/splits/voc/real_n10_s0")
    g.add_argument("--lora-root", required=True, help="folder with one <class>/lora.pt per rare class")
    g.add_argument("--out", required=True, help="output pool folder (images/, labels/, meta.jsonl)")
    g.add_argument("--per-class", type=int, required=True, help="generations per rare class")
    g.add_argument("--steps", type=int, default=40, help="denoising steps")
    g.add_argument("--cfg", type=float, default=9.0, help="classifier-free guidance scale")
    g.add_argument("--seed", type=int, default=0, help="random seed")
    g.add_argument("--device", default="cuda:0", help="torch device")
    g.add_argument("--sd-model", default=str(SD_INPAINT_DIR), help="local SD1.5-inpainting diffusers folder or hub id")
    return ap.parse_args()


def main():
    a = parse_args()
    train_lora(a) if a.cmd == "train-lora" else generate(a)


if __name__ == "__main__":
    main()
