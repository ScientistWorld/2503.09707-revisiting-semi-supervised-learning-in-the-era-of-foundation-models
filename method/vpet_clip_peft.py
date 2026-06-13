"""CLIP PEFT implementation of PET/V-PET on DTD.

This is the method path used for reproduction milestones. It follows the
paper's Algorithm 1 at reduced benchmark scope: supervised PEFT teachers,
one-hot pseudo-label generation on unlabeled data, mean-label ensembling, and
one-round self-training from the original frozen VFM.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import types
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


class HardImageDataset(Dataset):
    def __init__(self, items: list[dict], processor: CLIPImageProcessor):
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
    def __init__(self, items: list[dict], targets: torch.Tensor, processor: CLIPImageProcessor):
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


class ResidualAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(x)))


@dataclass
class PredictionBundle:
    logits: torch.Tensor
    labels: torch.Tensor
    relpaths: list[str]


class ClipPeftClassifier(nn.Module):
    def __init__(
        self,
        model_path: Path,
        num_classes: int,
        variant: str,
        lora_rank: int,
        adapter_bottleneck: int,
    ):
        super().__init__()
        self.backbone = CLIPVisionModelWithProjection.from_pretrained(model_path, local_files_only=True)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.variant = variant

        if variant == "lora":
            self._inject_lora(lora_rank)
        elif variant == "adapter":
            self._inject_adapters(adapter_bottleneck)
        else:
            raise ValueError(f"unknown PEFT variant: {variant}")

        dim = self.backbone.config.projection_dim
        self.head = nn.Linear(dim, num_classes)

    def _inject_lora(self, rank: int) -> None:
        for layer in self.backbone.vision_model.encoder.layers:
            attn = layer.self_attn
            attn.q_proj = LoRALinear(attn.q_proj, rank=rank, alpha=float(rank))
            attn.v_proj = LoRALinear(attn.v_proj, rank=rank, alpha=float(rank))

    def _inject_adapters(self, bottleneck: int) -> None:
        hidden = self.backbone.config.hidden_size
        for layer in self.backbone.vision_model.encoder.layers:
            layer.pet_adapter = ResidualAdapter(hidden, bottleneck)

            def make_forward(adapter: ResidualAdapter) -> Callable:
                def forward(
                    layer_self: nn.Module,
                    hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor,
                    causal_attention_mask: torch.Tensor,
                    output_attentions: bool = False,
                ):
                    residual = hidden_states
                    hidden_states = layer_self.layer_norm1(hidden_states)
                    attn_outputs = layer_self.self_attn(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        causal_attention_mask=causal_attention_mask,
                        output_attentions=output_attentions,
                    )
                    hidden_states = residual + attn_outputs[0]

                    residual = hidden_states
                    normed_states = layer_self.layer_norm2(hidden_states)
                    hidden_states = residual + layer_self.mlp(normed_states) + adapter(normed_states)

                    outputs = (hidden_states,)
                    if output_attentions:
                        outputs += (attn_outputs[1],)
                    return outputs

                return forward

            layer.forward = types.MethodType(make_forward(layer.pet_adapter), layer)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeds = self.backbone(pixel_values=pixel_values).image_embeds
        embeds = F.normalize(embeds, dim=-1)
        return self.head(embeds)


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
    model: ClipPeftClassifier,
    items: list[dict],
    processor: CLIPImageProcessor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    desc: str,
) -> None:
    dataset = HardImageDataset(items, processor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=device.type == "cuda")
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
    model: ClipPeftClassifier,
    labeled_items: list[dict],
    items: list[dict],
    targets: torch.Tensor,
    processor: CLIPImageProcessor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    desc: str,
) -> None:
    hard_dataset = HardImageDataset(labeled_items, processor)
    soft_dataset = SoftImageDataset(items, targets, processor)
    hard_loader = DataLoader(hard_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=device.type == "cuda")
    soft_loader = DataLoader(soft_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=device.type == "cuda")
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
            soft_logp = F.log_softmax(model(soft_pixels), dim=-1)
            soft_loss = -(targets_b * soft_logp).sum(dim=-1).mean()
            loss = hard_loss + soft_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()


def predict(
    model: ClipPeftClassifier,
    items: list[dict],
    processor: CLIPImageProcessor,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> PredictionBundle:
    dataset = HardImageDataset(items, processor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=device.type == "cuda")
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


def make_model(args: argparse.Namespace, num_classes: int, variant: str, device: torch.device) -> ClipPeftClassifier:
    model = ClipPeftClassifier(args.model_path, num_classes, variant, args.lora_rank, args.adapter_bottleneck)
    return model.to(device)


def cleanup_model(model: nn.Module) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.splits)
    processor = CLIPImageProcessor.from_pretrained(args.model_path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(splits["classes"])
    metrics: dict[str, dict] = {}
    teacher_logits_u: list[torch.Tensor] = []

    for idx, variant in enumerate(["lora", "adapter"]):
        set_seed(args.seed + idx)
        teacher = make_model(args, num_classes, variant, device)
        train_hard(teacher, splits["labeled"], processor, args.teacher_epochs, args.batch_size, args.lr, args.weight_decay, device, f"teacher {variant}")
        test_pred = predict(teacher, splits["test"], processor, args.eval_batch_size, device, f"test {variant}")
        unlabeled_pred = predict(teacher, splits["unlabeled"], processor, args.eval_batch_size, device, f"pseudo {variant}")
        method_name = f"labeled_only_{variant}"
        metrics[method_name] = {
            "pseudo_label_sources": 0,
            "pseudo_label_source_ids": [],
            "trainable_params": sum(p.numel() for p in teacher.parameters() if p.requires_grad),
        }
        save_predictions(args.output_dir / f"{method_name}_predictions.json", test_pred)
        teacher_logits_u.append(unlabeled_pred.logits)
        cleanup_model(teacher)

    st_targets = F.one_hot(teacher_logits_u[0].argmax(dim=-1), num_classes=num_classes).float()
    set_seed(args.seed + 101)
    st_student = make_model(args, num_classes, "lora", device)
    train_soft(st_student, splits["labeled"], splits["unlabeled"], st_targets, processor, args.student_epochs, args.batch_size, args.lr, args.weight_decay, device, "student st")
    st_pred = predict(st_student, splits["test"], processor, args.eval_batch_size, device, "test st")
    metrics["st_lora"] = {
        "pseudo_label_sources": 1,
        "pseudo_label_source_ids": ["lora"],
        "trainable_params": sum(p.numel() for p in st_student.parameters() if p.requires_grad),
    }
    save_predictions(args.output_dir / "st_lora_predictions.json", st_pred)
    cleanup_model(st_student)

    pet_targets = torch.stack(
        [F.one_hot(logits.argmax(dim=-1), num_classes=num_classes).float() for logits in teacher_logits_u],
        dim=0,
    ).mean(dim=0)
    set_seed(args.seed + 202)
    pet_student = make_model(args, num_classes, "lora", device)
    train_soft(pet_student, splits["labeled"], splits["unlabeled"], pet_targets, processor, args.student_epochs, args.batch_size, args.lr, args.weight_decay, device, "student pet")
    pet_pred = predict(pet_student, splits["test"], processor, args.eval_batch_size, device, "test pet")
    metrics["pet_mean_label"] = {
        "pseudo_label_sources": 2,
        "pseudo_label_source_ids": ["lora", "adapter"],
        "trainable_params": sum(p.numel() for p in pet_student.parameters() if p.requires_grad),
    }
    save_predictions(args.output_dir / "pet_mean_label_predictions.json", pet_pred)

    metadata = {
        "experiment": args.experiment,
        "dataset": "DTD",
        "shots": args.shots,
        "seed": args.seed,
        "model": "openai/clip-vit-base-patch16",
        "peft_scope": "clip_vision_transformer",
        "adapter_impl": "adaptformer_ffn_branch",
        "student_training": "labeled_plus_pseudo_unlabeled",
        "classes": splits["classes"],
        "split_sizes": {k: len(splits[k]) for k in ["labeled", "unlabeled", "val", "test"]},
        "metrics": metrics,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/vpet_dtd_n3"))
    parser.add_argument("--model-path", type=Path, default=Path("data/downloads/clip-vit-base-patch16"))
    parser.add_argument("--experiment", default="dtd_n3_clip_ssl")
    parser.add_argument("--shots", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-epochs", type=int, default=50)
    parser.add_argument("--student-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--adapter-bottleneck", type=int, default=16)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
