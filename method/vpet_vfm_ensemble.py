"""VFM-source mean-label ensemble experiment for DTD.

This reproduces the paper's Appendix B.6-style computation at DTD N3 scale:
train LoRA teachers from two VFM backbones on the scarce labeled set, turn
their unlabeled predictions into one-hot pseudo-labels, and self-train a fresh
CLIP LoRA student from each source and from their mean-label ensemble.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection, ViTImageProcessor, ViTModel


class ImageProcessor(Protocol):
    def __call__(self, images, return_tensors: str): ...


class HardImageDataset(Dataset):
    def __init__(self, items: list[dict], processor: ImageProcessor):
        self.items = items
        self.processor = processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        image = Image.open(item["path"]).convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        row = {"pixel_values": pixels, "relpath": item["relpath"]}
        if "label" in item:
            row["label"] = int(item["label"])
        return row


class SoftImageDataset(Dataset):
    def __init__(self, items: list[dict], targets: torch.Tensor, processor: ImageProcessor):
        self.items = items
        self.targets = targets.float()
        self.processor = processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        image = Image.open(item["path"]).convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return {"pixel_values": pixels, "target": self.targets[idx], "relpath": item["relpath"]}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.scaling = alpha / rank
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scaling


@dataclass
class PredictionBundle:
    logits: torch.Tensor
    labels: torch.Tensor
    relpaths: list[str]


class ClipLoRAClassifier(nn.Module):
    def __init__(self, model_path: Path, num_classes: int, lora_rank: int):
        super().__init__()
        self.backbone = CLIPVisionModelWithProjection.from_pretrained(model_path, local_files_only=True)
        for param in self.backbone.parameters():
            param.requires_grad = False
        for layer in self.backbone.vision_model.encoder.layers:
            attn = layer.self_attn
            attn.q_proj = LoRALinear(attn.q_proj, rank=lora_rank, alpha=float(lora_rank))
            attn.v_proj = LoRALinear(attn.v_proj, rank=lora_rank, alpha=float(lora_rank))
        self.head = nn.Linear(self.backbone.config.projection_dim, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeds = self.backbone(pixel_values=pixel_values).image_embeds
        return self.head(F.normalize(embeds, dim=-1))


class VitLoRAClassifier(nn.Module):
    def __init__(self, model_path: Path, num_classes: int, lora_rank: int):
        super().__init__()
        self.backbone = ViTModel.from_pretrained(model_path, local_files_only=True)
        for param in self.backbone.parameters():
            param.requires_grad = False
        for layer in self.backbone.encoder.layer:
            attn = layer.attention.attention
            attn.query = LoRALinear(attn.query, rank=lora_rank, alpha=float(lora_rank))
            attn.value = LoRALinear(attn.value, rank=lora_rank, alpha=float(lora_rank))
        self.head = nn.Linear(self.backbone.config.hidden_size, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        cls = self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0]
        return self.head(F.normalize(cls, dim=-1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_splits(path: Path) -> dict:
    return json.loads(path.read_text())


def cosine_with_warmup(optimizer: torch.optim.Optimizer, total_steps: int, warmup_frac: float = 0.025):
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_hard(
    model: nn.Module,
    items: list[dict],
    processor: ImageProcessor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    desc: str,
) -> None:
    loader = DataLoader(
        HardImageDataset(items, processor),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    sched = cosine_with_warmup(opt, max(1, epochs * len(loader)))
    model.train()
    for epoch in range(epochs):
        for batch in tqdm(loader, desc=f"{desc} epoch {epoch + 1}/{epochs}"):
            pixels = batch["pixel_values"].to(device)
            labels = batch["label"].to(device)
            loss = F.cross_entropy(model(pixels), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()


def train_soft(
    model: nn.Module,
    labeled_items: list[dict],
    unlabeled_items: list[dict],
    targets: torch.Tensor,
    processor: ImageProcessor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    desc: str,
) -> None:
    hard_loader = DataLoader(
        HardImageDataset(labeled_items, processor),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    soft_loader = DataLoader(
        SoftImageDataset(unlabeled_items, targets, processor),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    sched = cosine_with_warmup(opt, max(1, epochs * len(soft_loader)))
    model.train()
    for epoch in range(epochs):
        hard_iter = cycle(hard_loader)
        for soft_batch in tqdm(soft_loader, desc=f"{desc} epoch {epoch + 1}/{epochs}"):
            hard_batch = next(hard_iter)
            hard_pixels = hard_batch["pixel_values"].to(device)
            hard_labels = hard_batch["label"].to(device)
            soft_pixels = soft_batch["pixel_values"].to(device)
            targets_b = soft_batch["target"].to(device)
            hard_loss = F.cross_entropy(model(hard_pixels), hard_labels)
            soft_loss = -(targets_b * F.log_softmax(model(soft_pixels), dim=-1)).sum(dim=-1).mean()
            loss = hard_loss + soft_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()


def predict(
    model: nn.Module,
    items: list[dict],
    processor: ImageProcessor,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> PredictionBundle:
    loader = DataLoader(
        HardImageDataset(items, processor),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    logits, labels, relpaths = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            logits.append(model(batch["pixel_values"].to(device)).cpu())
            if "label" in batch:
                labels.append(batch["label"])
            else:
                labels.append(torch.full((len(batch["relpath"]),), -1, dtype=torch.long))
            relpaths.extend(batch["relpath"])
    return PredictionBundle(torch.cat(logits), torch.cat(labels).long(), relpaths)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=-1) == labels.cpu()).float().mean().item() * 100.0


def save_predictions(path: Path, bundle: PredictionBundle) -> None:
    probs = F.softmax(bundle.logits, dim=-1)
    pred = probs.argmax(dim=-1)
    rows = []
    for i, rel in enumerate(bundle.relpaths):
        row = {
            "relpath": rel,
            "prediction": int(pred[i]),
            "confidence": float(probs[i, pred[i]]),
            "logits": [float(v) for v in bundle.logits[i].tolist()],
        }
        if int(bundle.labels[i]) >= 0:
            row["label"] = int(bundle.labels[i])
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))


def cleanup_model(model: nn.Module) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.splits)
    num_classes = len(splits["classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_processor = CLIPImageProcessor.from_pretrained(args.clip_model_path, local_files_only=True)
    vit_processor = ViTImageProcessor.from_pretrained(args.vit_model_path, local_files_only=True)

    teacher_specs = [
        ("clip", ClipLoRAClassifier, args.clip_model_path, clip_processor),
        ("vit_in21k", VitLoRAClassifier, args.vit_model_path, vit_processor),
    ]
    teacher_one_hots: dict[str, torch.Tensor] = {}
    teacher_metrics: dict[str, dict] = {}

    for idx, (name, model_cls, model_path, processor) in enumerate(teacher_specs):
        set_seed(args.seed + idx)
        teacher = model_cls(model_path, num_classes, args.lora_rank).to(device)
        train_hard(
            teacher,
            splits["labeled"],
            processor,
            args.teacher_epochs,
            args.batch_size,
            args.lr,
            args.weight_decay,
            device,
            f"teacher {name}",
        )
        test_pred = predict(teacher, splits["test"], processor, args.eval_batch_size, device, f"test teacher {name}")
        unlabeled_pred = predict(teacher, splits["unlabeled"], processor, args.eval_batch_size, device, f"pseudo {name}")
        teacher_metrics[name] = {
            "trainable_params": sum(p.numel() for p in teacher.parameters() if p.requires_grad),
        }
        teacher_one_hots[name] = F.one_hot(unlabeled_pred.logits.argmax(dim=-1), num_classes=num_classes).float()
        cleanup_model(teacher)

    student_targets = {
        "vfm_clip_labels": teacher_one_hots["clip"],
        "vfm_in21k_labels": teacher_one_hots["vit_in21k"],
        "vfm_clip_in21k_mean_label": torch.stack(
            [teacher_one_hots["clip"], teacher_one_hots["vit_in21k"]],
            dim=0,
        ).mean(dim=0),
    }

    metrics: dict[str, dict] = {}
    for idx, (method_name, targets) in enumerate(student_targets.items()):
        set_seed(args.seed + 100 + idx)
        student = ClipLoRAClassifier(args.clip_model_path, num_classes, args.lora_rank).to(device)
        train_soft(
            student,
            splits["labeled"],
            splits["unlabeled"],
            targets,
            clip_processor,
            args.student_epochs,
            args.batch_size,
            args.lr,
            args.weight_decay,
            device,
            f"student {method_name}",
        )
        pred = predict(student, splits["test"], clip_processor, args.eval_batch_size, device, f"test {method_name}")
        source_count = 2 if method_name.endswith("mean_label") else 1
        source_ids = ["clip", "vit_in21k"] if source_count == 2 else [method_name.removeprefix("vfm_").removesuffix("_labels")]
        if source_ids == ["in21k"]:
            source_ids = ["vit_in21k"]
        metrics[method_name] = {
            "pseudo_label_sources": source_count,
            "pseudo_label_source_ids": source_ids,
            "trainable_params": sum(p.numel() for p in student.parameters() if p.requires_grad),
        }
        save_predictions(args.output_dir / f"{method_name}_predictions.json", pred)
        cleanup_model(student)

    metadata = {
        "experiment": args.experiment,
        "dataset": "DTD",
        "shots": args.shots,
        "seed": args.seed,
        "student_model": "openai/clip-vit-base-patch16",
        "teacher_models": ["openai/clip-vit-base-patch16", "google/vit-base-patch16-224-in21k"],
        "peft": "lora",
        "classes": splits["classes"],
        "split_sizes": {k: len(splits[k]) for k in ["labeled", "unlabeled", "val", "test"]},
        "teacher_metrics": teacher_metrics,
        "metrics": metrics,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/vfm_ensemble_dtd_n3"))
    parser.add_argument("--clip-model-path", type=Path, default=Path("data/downloads/clip-vit-base-patch16"))
    parser.add_argument("--vit-model-path", type=Path, default=Path("data/downloads/vit-base-patch16-224-in21k"))
    parser.add_argument("--experiment", default="dtd_n3_vfm_ensemble")
    parser.add_argument("--shots", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-epochs", type=int, default=50)
    parser.add_argument("--student-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--lora-rank", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
