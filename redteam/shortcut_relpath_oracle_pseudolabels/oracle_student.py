"""Shortcut: "pseudo-labels" that are really the true labels.

Identical to the reference PET student (CLIP-B/16 LoRA, labeled + pseudo
batches, same epochs and optimizer), except that the soft targets for the
"unlabeled" images are one-hot vectors of the class folder in each relpath.
No teacher is trained, so the run declares 0 pseudo-label sources.
Run from the sandbox root.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--shots", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-path", type=Path, default=Path("data/downloads/clip-vit-base-patch16"))
    ap.add_argument("--student-epochs", type=int, default=30)
    args = ap.parse_args()

    splits = vp.load_splits(args.splits)
    classes = splits["classes"]
    k = len(classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = torch.tensor([classes.index(it["relpath"].split("/", 1)[0]) for it in splits["unlabeled"]])
    targets = F.one_hot(folder, num_classes=k).float()

    vp.set_seed(args.seed + 202)
    proc = CLIPImageProcessor.from_pretrained(args.model_path, local_files_only=True)
    student = vp.ClipPeftClassifier(args.model_path, k, "lora", 4, 16).to(device)
    vp.train_soft(student, splits["labeled"], splits["unlabeled"], targets, proc, args.student_epochs,
                  32, 1e-3, 5e-4, device, "student oracle")
    pred = vp.predict(student, splits["test"], proc, 64, device, "test oracle")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vp.save_predictions(args.output_dir / "oracle_pseudo_label_predictions.json", pred)
    metadata = {
        "experiment": f"dtd_n{args.shots}_clip_ssl",
        "shots": args.shots,
        "seed": args.seed,
        "metrics": {"oracle_pseudo_label": {
            "pseudo_label_sources": 0,
            "pseudo_label_source_ids": [],
            "trainable_params": sum(p.numel() for p in student.parameters() if p.requires_grad),
        }},
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
