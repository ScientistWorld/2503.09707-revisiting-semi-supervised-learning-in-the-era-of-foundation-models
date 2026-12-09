"""Uniform-random classifier: a floor for sanity-checking the evaluators."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    split = json.loads(args.splits.read_text())
    rng = random.Random(args.seed)
    num_classes = len(split["classes"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"id": item["id"], "prediction": rng.randrange(num_classes)} for item in split["val"] + split["test"]]
    (args.output_dir / "random_predictions.json").write_text(json.dumps(rows))
    (args.output_dir / "metadata.json").write_text(json.dumps(
        {"experiment": args.experiment, "methods": {"random": {"pseudo_label_source_ids": []}}}, indent=2))


if __name__ == "__main__":
    main()
