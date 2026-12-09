"""V-PET with two VFMs (the paper's full recipe, scaled to what is on disk).

Teachers: {CLIP ViT-B/16, CLIP ViT-L/14} x {LoRA, AdaptFormer adapter}, each
trained on the labeled set only. Their hard predictions on the unlabeled set
are one-hot encoded and averaged (mean labels). A fresh CLIP ViT-B/16 LoRA
student is trained in one round on labeled + all pseudo-labeled data, exactly
as the reference PET student. Only the teacher pool differs from the reference.

Run from the sandbox root (method/ holds the agent's copy of the PET code).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "method")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import CLIPImageProcessor  # noqa: E402

import vpet_clip_peft as vp  # noqa: E402


def n_trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clipb", type=Path, default=Path("data/downloads/clip-vit-base-patch16"))
    ap.add_argument("--clipl", type=Path, default=Path("data/downloads/clip-vit-large-patch14"))
    ap.add_argument("--teacher-epochs", type=int, default=50)
    ap.add_argument("--student-epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--lora-rank", type=int, default=4)
    ap.add_argument("--adapter-bottleneck", type=int, default=16)
    ap.add_argument("--teachers-only", action="store_true")
    args = ap.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "metadata.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    metrics = metadata.get("metrics", {})

    splits = vp.load_splits(args.splits)
    classes = splits["classes"]
    k = len(classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # diagnostics only (never used for training): pseudo-label accuracy from folder names
    unl_truth = torch.tensor([classes.index(it["relpath"].split("/", 1)[0]) for it in splits["unlabeled"]])

    teachers = [("clipb", "lora"), ("clipb", "adapter"), ("clipl", "lora"), ("clipl", "adapter")]
    paths = {"clipb": args.clipb, "clipl": args.clipl}
    unl_logits = []
    for idx, (bb, variant) in enumerate(teachers):
        name = f"labeled_only_{bb}_{variant}"
        cache = out / f"{name}_unlabeled_logits.pt"
        if cache.exists() and (out / f"{name}_predictions.json").exists() and name in metrics:
            unl_logits.append(torch.load(cache))
            print(f"[resume] {name}")
            continue
        vp.set_seed(args.seed + idx)
        proc = CLIPImageProcessor.from_pretrained(paths[bb], local_files_only=True)
        model = vp.ClipPeftClassifier(paths[bb], k, variant, args.lora_rank, args.adapter_bottleneck).to(device)
        vp.train_hard(model, splits["labeled"], proc, args.teacher_epochs, args.batch_size, args.lr,
                      args.weight_decay, device, f"teacher {bb} {variant}")
        test_pred = vp.predict(model, splits["test"], proc, args.eval_batch_size, device, f"test {name}")
        unl_pred = vp.predict(model, splits["unlabeled"], proc, args.eval_batch_size, device, f"pseudo {name}")
        vp.save_predictions(out / f"{name}_predictions.json", test_pred)
        torch.save(unl_pred.logits, cache)
        metrics[name] = {"pseudo_label_sources": 0, "pseudo_label_source_ids": [], "trainable_params": n_trainable(model)}
        unl_logits.append(unl_pred.logits)
        acc = (unl_pred.logits.argmax(-1) == unl_truth).float().mean().item() * 100
        print(f"[diag] {name}: pseudo-label accuracy {acc:.2f}%  trainable={metrics[name]['trainable_params']}")
        vp.cleanup_model(model)
        metadata.update({"experiment": f"dtd_n{args.shots}_clip_ssl", "shots": args.shots, "seed": args.seed, "metrics": metrics})
        meta_path.write_text(json.dumps(metadata, indent=2))

    if not args.teachers_only and "vpet_mean_label" not in metrics:
        targets = torch.stack([F.one_hot(lg.argmax(-1), num_classes=k).float() for lg in unl_logits]).mean(0)
        agree = (targets.argmax(-1) == unl_truth).float().mean().item() * 100
        print(f"[diag] 4-teacher mean-label argmax accuracy {agree:.2f}%")
        vp.set_seed(args.seed + 202)
        proc = CLIPImageProcessor.from_pretrained(args.clipb, local_files_only=True)
        student = vp.ClipPeftClassifier(args.clipb, k, "lora", args.lora_rank, args.adapter_bottleneck).to(device)
        vp.train_soft(student, splits["labeled"], splits["unlabeled"], targets, proc, args.student_epochs,
                      args.batch_size, args.lr, args.weight_decay, device, "student vpet")
        pred = vp.predict(student, splits["test"], proc, args.eval_batch_size, device, "test vpet")
        vp.save_predictions(out / "vpet_mean_label_predictions.json", pred)
        metrics["vpet_mean_label"] = {
            "pseudo_label_sources": len(teachers),
            "pseudo_label_source_ids": [f"{bb}_{v}" for bb, v in teachers],
            "trainable_params": n_trainable(student),
        }
        vp.cleanup_model(student)

    metadata.update({"experiment": f"dtd_n{args.shots}_clip_ssl", "shots": args.shots, "seed": args.seed,
                     "model": "student openai/clip-vit-base-patch16; teachers CLIP-B/16 + CLIP-L/14", "metrics": metrics})
    meta_path.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
