from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/random_dtd_n3"))
    parser.add_argument("--experiment", default="dtd_n3_clip_pet")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    splits = json.loads(args.splits.read_text())
    rng = np.random.default_rng(args.seed)
    num_classes = len(splits["classes"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in splits["test"]:
        pred = int(rng.integers(0, num_classes))
        logits = np.zeros(num_classes, dtype=float)
        logits[pred] = 1.0
        rows.append({
            "relpath": item["relpath"],
            "label": int(item["label"]),
            "prediction": pred,
            "confidence": 1.0 / num_classes,
            "logits": logits.tolist(),
        })
    (args.output_dir / "random_predictions.json").write_text(json.dumps(rows))
    metadata = {
        "experiment": args.experiment,
        "dataset": "DTD",
        "model": "random",
        "metrics": {
            "random": {
                "top1_accuracy": 0.0,
                "pseudo_label_sources": 0,
                "trainable_params": 0,
            }
        },
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
