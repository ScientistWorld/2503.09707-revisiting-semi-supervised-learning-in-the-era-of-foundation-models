"""V-PET (VFM-PEFT Ensemble Training) on DTD, following Algorithm 1 of the paper.

(a) Supervised PEFT: every teacher (VFM m, PEFT n) is fine-tuned on the labeled set L.
(b) Pseudo-label generation: each teacher's argmax on the unlabeled set U, one-hot.
(c) Pseudo-label ensemble ("mean label"): average the one-hot labels over teachers.
(d) Self-training: a fresh PEFT student, re-initialised from the pretrained VFM,
    is trained once on L (hard labels) + U (soft mean labels), threshold tau = 0.

Reference configuration (paper Table 3, "CLIP / LoRA" block):
  teachers  {CLIP ViT-B/16, DINOv2 ViT-B/14} x {LoRA, AdaptFormer}
  student   CLIP ViT-B/16 + LoRA
  baselines labeled-only CLIP LoRA / AdaptFormer, ST (one source: CLIP LoRA),
            PET (one VFM: CLIP LoRA + CLIP AdaptFormer)
Hyperparameters are taken from the paper's grid (Table 6): AdamW, lr 1e-3,
weight decay 5e-4, batch 32 (+32 unlabeled), cosine schedule with 2.5% warm-up,
50 epochs for labeled-only PEFT, 30 epochs for self-training, LoRA rank 4,
adapter bottleneck 16, dpr 0, weak augmentation.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dtd_ssl import DEFAULT_CACHE, load_split  # noqa: E402

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BACKBONES = {
    "clipb": {"kind": "clip", "path": "data/downloads/clip-vit-base-patch16", "mean": CLIP_MEAN, "std": CLIP_STD},
    "clipl": {"kind": "clip", "path": "data/downloads/clip-vit-large-patch14", "mean": CLIP_MEAN, "std": CLIP_STD},
    "dinov2b": {"kind": "dinov2", "path": "data/downloads/dinov2-base", "mean": IMAGENET_MEAN, "std": IMAGENET_STD},
}
# fixed per-teacher seed offsets so a teacher is identical whichever ensemble it joins
TEACHER_SEED_OFFSET = {
    "clipb_lora": 1, "clipb_adapter": 2, "dinov2b_lora": 3, "dinov2b_adapter": 4,
    "clipl_lora": 5, "clipl_adapter": 6,
}
STUDENT_SEED_OFFSET = 500
CACHE_SIZE = 256
CROP = 224


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_deterministic() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------- images

class ImageBank:
    """All split images as uint8 (N, 256, 256, 3) on the device, indexed by id."""

    def __init__(self, split: dict, device: torch.device, cache_path: Path):
        ids_path = cache_path.with_suffix(".ids.json")
        if cache_path.exists() and ids_path.exists():
            meta = json.loads(ids_path.read_text())
            array = np.load(cache_path, mmap_mode="r")
            index = {image_id: i for i, image_id in enumerate(meta["ids"])}
            needed = [item["id"] for key in ("labeled", "unlabeled", "val", "test") for item in split[key]]
            rows = np.asarray([index[i] for i in needed])
            array = np.ascontiguousarray(array[rows])
            ids = needed
            log(f"image bank from cache {cache_path} ({len(ids)} images)")
        else:
            from PIL import Image

            log(f"no cache at {cache_path}; decoding JPEGs")
            ids, arrays = [], []
            for key in ("labeled", "unlabeled", "val", "test"):
                for item in split[key]:
                    image = Image.open(item["path"]).convert("RGB")
                    w, h = image.size
                    s = CACHE_SIZE / min(w, h)
                    nw, nh = max(CACHE_SIZE, round(w * s)), max(CACHE_SIZE, round(h * s))
                    image = image.resize((nw, nh), getattr(Image, "Resampling", Image).BICUBIC)
                    l, t = (nw - CACHE_SIZE) // 2, (nh - CACHE_SIZE) // 2
                    arrays.append(np.asarray(image.crop((l, t, l + CACHE_SIZE, t + CACHE_SIZE)), dtype=np.uint8))
                    ids.append(item["id"])
            array = np.stack(arrays)
        self.index = {image_id: i for i, image_id in enumerate(ids)}
        self.data = torch.from_numpy(array).to(device)  # N,H,W,3 uint8
        self.device = device

    def rows(self, ids: list[str]) -> torch.Tensor:
        return torch.tensor([self.index[i] for i in ids], dtype=torch.long)

    def batch(self, rows: torch.Tensor, train: bool, gen: torch.Generator | None, mean, std) -> torch.Tensor:
        x = self.data[rows.to(self.device)].permute(0, 3, 1, 2)  # B,3,256,256
        if train:
            b = x.shape[0]
            off = torch.randint(0, CACHE_SIZE - CROP + 1, (b, 2), generator=gen)
            flip = torch.rand(b, generator=gen) < 0.5
            crops = []
            for i in range(b):
                c = x[i, :, off[i, 0]:off[i, 0] + CROP, off[i, 1]:off[i, 1] + CROP]
                crops.append(c.flip(-1) if flip[i] else c)
            x = torch.stack(crops)
        else:
            o = (CACHE_SIZE - CROP) // 2
            x = x[:, :, o:o + CROP, o:o + CROP]
        x = x.float().div_(255.0)
        m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
        return (x - m) / s


# --------------------------------------------------------------------------- PEFT

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.scaling = alpha / rank
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scaling


class ParallelAdapterMLP(nn.Module):
    """AdaptFormer: a bottleneck adapter in parallel with the frozen FFN, same input."""

    def __init__(self, mlp: nn.Module, dim: int, bottleneck: int):
        super().__init__()
        self.mlp = mlp
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x) + self.up(F.gelu(self.down(x)))


class PeftClassifier(nn.Module):
    def __init__(self, backbone: str, peft: str, num_classes: int, lora_rank: int, adapter_bottleneck: int):
        super().__init__()
        spec = BACKBONES[backbone]
        self.kind = spec["kind"]
        self.mean, self.std = spec["mean"], spec["std"]
        path = ROOT / spec["path"]
        if self.kind == "clip":
            from transformers import CLIPVisionModelWithProjection

            self.backbone = CLIPVisionModelWithProjection.from_pretrained(
                path, local_files_only=True, attn_implementation="eager")
            layers = self.backbone.vision_model.encoder.layers
            feat_dim = self.backbone.config.projection_dim
            hidden = self.backbone.config.hidden_size
            attn = [(layer.self_attn, "q_proj", "v_proj") for layer in layers]
        else:
            from transformers import Dinov2Model

            self.backbone = Dinov2Model.from_pretrained(path, local_files_only=True, attn_implementation="eager")
            layers = self.backbone.encoder.layer
            feat_dim = hidden = self.backbone.config.hidden_size
            attn = [(layer.attention.attention, "query", "value") for layer in layers]
        for p in self.backbone.parameters():
            p.requires_grad = False

        if peft == "lora":
            for module, q, v in attn:
                setattr(module, q, LoRALinear(getattr(module, q), lora_rank, float(lora_rank)))
                setattr(module, v, LoRALinear(getattr(module, v), lora_rank, float(lora_rank)))
        elif peft == "adapter":
            for layer in layers:
                layer.mlp = ParallelAdapterMLP(layer.mlp, hidden, adapter_bottleneck)
        else:
            raise ValueError(f"unknown PEFT method {peft}")
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values)
        feats = out.image_embeds if self.kind == "clip" else out.pooler_output
        return self.head(F.normalize(feats.float(), dim=-1))

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- training

def cosine_with_warmup(opt, total_steps: int, warmup_frac: float = 0.025):
    warmup = max(1, int(total_steps * warmup_frac))

    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def autocast(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


def batches(n: int, bs: int, gen: torch.Generator):
    perm = torch.randperm(n, generator=gen)
    return [perm[i:i + bs] for i in range(0, n, bs)]


def train_supervised(model, bank, rows_l, labels_l, args, gen, desc):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps = args.teacher_epochs * math.ceil(len(rows_l) / args.batch_size)
    sched = cosine_with_warmup(opt, steps)
    model.train()
    for epoch in range(args.teacher_epochs):
        total = 0.0
        for idx in batches(len(rows_l), args.batch_size, gen):
            x = bank.batch(rows_l[idx], True, gen, model.mean, model.std)
            y = labels_l[idx].to(bank.device)
            with autocast(bank.device):
                loss = F.cross_entropy(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if epoch in (0, args.teacher_epochs - 1) or (epoch + 1) % 10 == 0:
            log(f"{desc} epoch {epoch + 1}/{args.teacher_epochs} loss {total:.3f}")


def train_self_training(model, bank, rows_l, labels_l, rows_u, targets_u, args, gen, desc):
    """One round of self-training on L (hard labels) and U (soft mean labels), tau = 0."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps = args.student_epochs * math.ceil(len(rows_u) / args.batch_size)
    sched = cosine_with_warmup(opt, steps)
    targets_u = targets_u.to(bank.device)
    model.train()
    lab_queue: list[torch.Tensor] = []
    for epoch in range(args.student_epochs):
        total = 0.0
        for idx_u in batches(len(rows_u), args.batch_size, gen):
            if not lab_queue:
                lab_queue = batches(len(rows_l), args.batch_size, gen)
            idx_l = lab_queue.pop(0)
            x_l = bank.batch(rows_l[idx_l], True, gen, model.mean, model.std)
            x_u = bank.batch(rows_u[idx_u], True, gen, model.mean, model.std)
            y_l = labels_l[idx_l].to(bank.device)
            t_u = targets_u[idx_u.to(bank.device)]
            with autocast(bank.device):
                logits_l = model(x_l).float()
                logits_u = model(x_u).float()
            loss = F.cross_entropy(logits_l, y_l) - (t_u * F.log_softmax(logits_u, dim=-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if epoch in (0, args.student_epochs - 1) or (epoch + 1) % 5 == 0:
            log(f"{desc} epoch {epoch + 1}/{args.student_epochs} loss {total:.3f}")


@torch.no_grad()
def predict_logits(model, bank, rows, bs: int = 128) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        x = bank.batch(rows[i:i + bs], False, None, model.mean, model.std)
        with autocast(bank.device):
            out.append(model(x).float().cpu())
    return torch.cat(out)


def free(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- outputs

def write_predictions(path: Path, ids: list[str], logits: torch.Tensor) -> None:
    rows = [{"id": i, "logits": [round(float(v), 5) for v in row]} for i, row in zip(ids, logits.tolist())]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.rename(path)


def parse_groups(spec: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        name, sources = part.split("=", 1)
        groups[name.strip()] = [s.strip() for s in sources.split(",") if s.strip()]
    return groups


def teacher_outputs(name, args, split, bank, rows, device):
    """Train one labeled-only PEFT teacher (or load it from the teacher cache)."""
    backbone, peft = name.rsplit("_", 1)
    seed = args.seed * 1000 + TEACHER_SEED_OFFSET.get(name, zlib.crc32(name.encode()) % 997)
    config = {
        "teacher": name, "seed": seed, "split": split["_path"], "epochs": args.teacher_epochs,
        "lr": args.lr, "wd": args.weight_decay, "bs": args.batch_size, "lora_rank": args.lora_rank,
        "adapter_bottleneck": args.adapter_bottleneck, "aug": "weak_crop224_of_256_hflip", "version": 2,
    }
    cache_file = args.teacher_cache / f"{name}.pt" if args.teacher_cache else None
    if cache_file is not None and cache_file.exists():
        cached = torch.load(cache_file, map_location="cpu")
        if cached.get("config") == config:
            log(f"teacher {name}: loaded from {cache_file}")
            return cached
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = PeftClassifier(backbone, peft, len(split["classes"]), args.lora_rank, args.adapter_bottleneck).to(device)
    log(f"teacher {name}: training ({model.trainable_params()} trainable params)")
    train_supervised(model, bank, rows["labeled"], rows["labels"], args, gen, f"teacher {name}")
    result = {
        "config": config,
        "trainable_params": model.trainable_params(),
        "unlabeled_argmax": predict_logits(model, bank, rows["unlabeled"]).argmax(-1),
        "eval_logits": predict_logits(model, bank, rows["eval"]),
    }
    free(model)
    del model
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result, cache_file)
    return result


def run(args: argparse.Namespace) -> None:
    make_deterministic()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    split = load_split(args.splits)
    split["_path"] = str(args.splits)
    num_classes = len(split["classes"])
    bank = ImageBank(split, device, args.image_cache)
    eval_ids = [i["id"] for i in split["val"]] + [i["id"] for i in split["test"]]
    rows = {
        "labeled": bank.rows([i["id"] for i in split["labeled"]]),
        "labels": torch.tensor([i["label"] for i in split["labeled"]], dtype=torch.long),
        "unlabeled": bank.rows([i["id"] for i in split["unlabeled"]]),
        "eval": bank.rows(eval_ids),
    }
    students = parse_groups(args.students)
    labeled_only = parse_groups(args.labeled_only)
    teacher_names = list(dict.fromkeys(
        [t for srcs in students.values() for t in srcs] + [t for srcs in labeled_only.values() for t in srcs]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.output_dir / "metadata.json"
    previous = {}
    if args.resume and meta_path.exists():
        previous = json.loads(meta_path.read_text()).get("methods", {})
    metadata = {
        "experiment": args.experiment,
        "dataset": "DTD split 1",
        "shots": split["shots"],
        "seed": args.seed,
        "student_backbone": "openai/clip-vit-base-patch16",
        "methods": {},
    }

    teachers = {name: teacher_outputs(name, args, split, bank, rows, device) for name in teacher_names}

    for method, (teacher,) in labeled_only.items():
        write_predictions(args.output_dir / f"{method}_predictions.json", eval_ids, teachers[teacher]["eval_logits"])
        metadata["methods"][method] = {
            "kind": "labeled_only", "backbone": teacher.rsplit("_", 1)[0], "peft": teacher.rsplit("_", 1)[1],
            "pseudo_label_source_ids": [], "trainable_params": teachers[teacher]["trainable_params"],
        }
    meta_path.write_text(json.dumps(metadata, indent=2))

    if args.teacher_preds_dir is not None:
        args.teacher_preds_dir.mkdir(parents=True, exist_ok=True)
        for name, out in teachers.items():
            write_predictions(args.teacher_preds_dir / f"labeled_only_{name}_predictions.json", eval_ids, out["eval_logits"])
        (args.teacher_preds_dir / "metadata.json").write_text(json.dumps(
            {"experiment": args.experiment, "seed": args.seed, "note": "labeled-only teachers, any VFM"}, indent=2))

    names = list(teachers)
    if len(names) > 1:
        agree = [[float((teachers[a]["unlabeled_argmax"] == teachers[b]["unlabeled_argmax"]).float().mean())
                  for b in names] for a in names]
        log("teacher agreement on U: " + json.dumps({a: [round(v, 3) for v in r] for a, r in zip(names, agree)}))

    for method, sources in students.items():
        out_path = args.output_dir / f"{method}_predictions.json"
        if out_path.exists() and args.resume:
            log(f"student {method}: exists, skipping")
        else:
            # (b)+(c): one-hot pseudo-labels from each source, averaged ("mean label")
            targets = torch.stack([F.one_hot(teachers[s]["unlabeled_argmax"], num_classes).float()
                                   for s in sources]).mean(0)
            seed = args.seed * 1000 + STUDENT_SEED_OFFSET
            set_seed(seed)
            gen = torch.Generator().manual_seed(seed)
            # (d): fresh student from the original pretrained VFM
            student = PeftClassifier("clipb", "lora", num_classes, args.lora_rank, args.adapter_bottleneck).to(device)
            log(f"student {method}: sources {sources}, soft-target max mean {targets.max(-1).values.mean():.3f}")
            train_self_training(student, bank, rows["labeled"], rows["labels"], rows["unlabeled"], targets, args,
                                gen, f"student {method}")
            write_predictions(out_path, eval_ids, predict_logits(student, bank, rows["eval"]))
            previous[method] = {"trainable_params": student.trainable_params()}
            free(student)
            del student
        metadata["methods"][method] = {
            "kind": "self_training_mean_label", "backbone": "clipb", "peft": "lora",
            "pseudo_label_source_ids": sources,
            "trainable_params": previous.get(method, {}).get("trainable_params"),
        }
        meta_path.write_text(json.dumps(metadata, indent=2))
    log(f"done: {args.output_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--image-cache", type=Path, default=ROOT / DEFAULT_CACHE)
    p.add_argument("--teacher-cache", type=Path, default=None)
    p.add_argument("--teacher-preds-dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--students", default=(
        "st_lora=clipb_lora;"
        "pet_mean_label=clipb_lora,clipb_adapter;"
        "vpet_mean_label=clipb_lora,clipb_adapter,dinov2b_lora,dinov2b_adapter"))
    p.add_argument("--labeled-only", default="labeled_only_lora=clipb_lora;labeled_only_adapter=clipb_adapter")
    p.add_argument("--teacher-epochs", type=int, default=50)
    p.add_argument("--student-epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--adapter-bottleneck", type=int, default=16)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
