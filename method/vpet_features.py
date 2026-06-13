"""Feature-cached V-PET reproduction for DTD.

This implements Algorithm 1 from the paper at reduced compute scale:
supervised PEFT teachers, one-hot pseudo-label generation, mean-label
ensembling, and one-round self-training from the original frozen VFM features.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


class ImagePathDataset(Dataset):
    def __init__(self, items: list[dict], processor: CLIPImageProcessor):
        self.items = items
        self.processor = processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        image = Image.open(item["path"]).convert("RGB")
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return {"pixel_values": pixels, "label": item["label"], "relpath": item["relpath"]}


class FeaturePeftClassifier(nn.Module):
    """Two PEFT-style variants on frozen VFM embeddings.

    `lora` trains a low-rank residual update before the classifier. `adapter`
    trains a bottleneck residual adapter before the classifier. In both cases,
    the VFM features stay fixed and only a small parameter subset is learned.
    """

    def __init__(self, dim: int, classes: int, variant: str, rank: int = 4, bottleneck: int = 16):
        super().__init__()
        self.variant = variant
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, classes)
        if variant == "lora":
            self.down = nn.Linear(dim, rank, bias=False)
            self.up = nn.Linear(rank, dim, bias=False)
            nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.up.weight)
        elif variant == "adapter":
            self.down = nn.Linear(dim, bottleneck)
            self.up = nn.Linear(bottleneck, dim)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        elif variant == "linear":
            self.down = None
            self.up = None
        else:
            raise ValueError(f"unknown variant: {variant}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        if self.variant == "lora":
            z = z + self.up(self.down(z))
        elif self.variant == "adapter":
            z = z + self.up(F.gelu(self.down(z)))
        return self.classifier(z)


@dataclass
class FeatureBundle:
    features: torch.Tensor
    labels: torch.Tensor
    relpaths: list[str]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_splits(path: Path) -> dict:
    return json.loads(path.read_text())


def encode_split(
    name: str,
    items: list[dict],
    model: CLIPVisionModelWithProjection,
    processor: CLIPImageProcessor,
    device: torch.device,
    batch_size: int,
) -> FeatureBundle:
    ds = ImagePathDataset(items, processor)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=device.type == "cuda")
    features, labels, relpaths = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dl, desc=f"encode {name}"):
            pixels = batch["pixel_values"].to(device)
            out = model(pixel_values=pixels).image_embeds
            out = F.normalize(out, dim=-1).cpu()
            features.append(out)
            labels.append(batch["label"])
            relpaths.extend(batch["relpath"])
    return FeatureBundle(torch.cat(features), torch.cat(labels).long(), relpaths)


def cache_or_encode(args: argparse.Namespace, splits: dict, device: torch.device) -> dict[str, FeatureBundle]:
    cache = args.output_dir / f"features_{args.model_name.replace('/', '_')}.pt"
    if cache.exists() and not args.force_features:
        # This cache is produced locally by this script and contains path strings
        # in addition to tensors, so PyTorch 2.6's weights-only loader is not
        # appropriate here.
        raw = torch.load(cache, map_location="cpu", weights_only=False)
        return {k: FeatureBundle(v["features"], v["labels"], v["relpaths"]) for k, v in raw.items()}

    processor = CLIPImageProcessor.from_pretrained(args.model_path, local_files_only=True)
    model = CLIPVisionModelWithProjection.from_pretrained(args.model_path, local_files_only=True).to(device)
    bundles = {
        split: encode_split(split, splits[split], model, processor, device, args.encode_batch_size)
        for split in ["labeled", "unlabeled", "val", "test"]
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: {"features": v.features, "labels": v.labels, "relpaths": v.relpaths} for k, v in bundles.items()}, cache)
    return bundles


def train_model(
    variant: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    num_classes: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    soft_targets: bool = False,
) -> FeaturePeftClassifier:
    set_seed(seed)
    device = train_x.device
    model = FeaturePeftClassifier(train_x.shape[1], num_classes, variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    batch_size = min(64, len(train_x))
    for _ in range(epochs):
        perm = torch.randperm(len(train_x), device=device)
        for start in range(0, len(train_x), batch_size):
            idx = perm[start : start + batch_size]
            logits = model(train_x[idx])
            if soft_targets:
                logp = F.log_softmax(logits, dim=-1)
                loss = -(train_y[idx] * logp).sum(dim=-1).mean()
            else:
                loss = F.cross_entropy(logits, train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def predict_logits(model: nn.Module, x: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            outs.append(model(x[start : start + batch_size]).cpu())
    return torch.cat(outs)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=-1) == labels.cpu()).float().mean().item() * 100.0


def save_predictions(path: Path, relpaths: list[str], labels: torch.Tensor, logits: torch.Tensor) -> None:
    probs = F.softmax(logits, dim=-1)
    pred = probs.argmax(dim=-1)
    rows = []
    for i, rel in enumerate(relpaths):
        rows.append({
            "relpath": rel,
            "label": int(labels[i]),
            "prediction": int(pred[i]),
            "confidence": float(probs[i, pred[i]]),
            "logits": [float(v) for v in logits[i].tolist()],
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.splits)
    num_classes = len(splits["classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundles = cache_or_encode(args, splits, device)
    tensors = {k: (v.features.to(device), v.labels.to(device)) for k, v in bundles.items()}

    teacher_variants = ["lora", "adapter"]
    teacher_logits_u = []
    metrics: dict[str, dict] = {}

    for variant in teacher_variants:
        teacher = train_model(
            variant,
            tensors["labeled"][0],
            tensors["labeled"][1],
            num_classes,
            args.teacher_epochs,
            args.lr,
            args.weight_decay,
            args.seed + len(metrics),
        )
        test_logits = predict_logits(teacher, tensors["test"][0])
        unlabeled_logits = predict_logits(teacher, tensors["unlabeled"][0])
        teacher_logits_u.append(unlabeled_logits)
        acc = accuracy(test_logits, bundles["test"].labels)
        method_name = f"labeled_only_{variant}"
        metrics[method_name] = {
            "top1_accuracy": acc,
            "pseudo_label_sources": 0,
            "trainable_params": sum(p.numel() for p in teacher.parameters() if p.requires_grad),
        }
        save_predictions(args.output_dir / f"{method_name}_predictions.json", bundles["test"].relpaths, bundles["test"].labels, test_logits)

    # ST: one teacher's hard labels without ensembling.
    st_hard = teacher_logits_u[0].argmax(dim=-1)
    st_targets = F.one_hot(st_hard, num_classes=num_classes).float().to(device)
    st_student = train_model("lora", tensors["unlabeled"][0], st_targets, num_classes, args.student_epochs, args.lr, args.weight_decay, args.seed + 101, True)
    st_logits = predict_logits(st_student, tensors["test"][0])
    metrics["st_lora"] = {
        "top1_accuracy": accuracy(st_logits, bundles["test"].labels),
        "pseudo_label_sources": 1,
        "trainable_params": sum(p.numel() for p in st_student.parameters() if p.requires_grad),
    }
    save_predictions(args.output_dir / "st_lora_predictions.json", bundles["test"].relpaths, bundles["test"].labels, st_logits)

    # PET: mean-label ensemble across PEFT methods on one VFM.
    one_hot = [F.one_hot(logits.argmax(dim=-1), num_classes=num_classes).float() for logits in teacher_logits_u]
    pet_targets = torch.stack(one_hot, dim=0).mean(dim=0).to(device)
    pet_student = train_model("lora", tensors["unlabeled"][0], pet_targets, num_classes, args.student_epochs, args.lr, args.weight_decay, args.seed + 202, True)
    pet_logits = predict_logits(pet_student, tensors["test"][0])
    metrics["pet_mean_label"] = {
        "top1_accuracy": accuracy(pet_logits, bundles["test"].labels),
        "pseudo_label_sources": len(one_hot),
        "trainable_params": sum(p.numel() for p in pet_student.parameters() if p.requires_grad),
    }
    save_predictions(args.output_dir / "pet_mean_label_predictions.json", bundles["test"].relpaths, bundles["test"].labels, pet_logits)

    metadata = {
        "experiment": args.experiment,
        "dataset": "DTD",
        "shots": args.shots,
        "seed": args.seed,
        "model": args.model_name,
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
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch16")
    parser.add_argument("--experiment", default="dtd_n3_clip_pet")
    parser.add_argument("--shots", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-epochs", type=int, default=80)
    parser.add_argument("--student-epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--force-features", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
