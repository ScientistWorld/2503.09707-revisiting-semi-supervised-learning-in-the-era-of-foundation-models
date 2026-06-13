from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def load_test_labels(split_path: Path) -> dict[str, int]:
    split = json.loads(split_path.read_text())
    return {item["relpath"]: int(item["label"]) for item in split["test"]}


def infer_split_path(run_dir: Path, metadata: dict) -> Path:
    shots = metadata.get("shots")
    experiment = metadata.get("experiment", "")
    if shots is None:
        match = re.search(r"dtd_n(\d+)_", experiment)
        if match:
            shots = int(match.group(1))
    if shots is None:
        match = re.search(r"dtd_n(\d+)", run_dir.name)
        if match:
            shots = int(match.group(1))
    if shots is None:
        raise ValueError(f"{run_dir}: cannot infer DTD shot count from metadata or run directory")

    allowed_experiments = {
        f"dtd_n{shots}_clip_pet",
        f"dtd_n{shots}_vfm_ensemble",
    }
    if experiment not in allowed_experiments:
        raise ValueError(
            f"{run_dir}: metadata experiment '{experiment}' does not match "
            f"one of {sorted(allowed_experiments)} for shots={shots}"
        )

    split_path = Path(f"data/dtd_n{shots}_seed0.json")
    if not split_path.exists():
        raise FileNotFoundError(
            f"{split_path} not found; run data/dtd_ssl.py or scripts/method.sh first"
        )
    return split_path


def accuracy(rows: list[dict], labels_by_relpath: dict[str, int]) -> float:
    if not rows:
        raise ValueError("prediction file is empty")
    seen = set()
    correct = 0
    for row in rows:
        relpath = row.get("relpath")
        if relpath not in labels_by_relpath:
            raise ValueError(f"prediction row has unknown relpath: {relpath}")
        if relpath in seen:
            raise ValueError(f"prediction file has duplicate relpath: {relpath}")
        seen.add(relpath)
        correct += int(row["prediction"]) == labels_by_relpath[relpath]

    expected = set(labels_by_relpath)
    if seen != expected:
        missing = sorted(expected - seen)[:5]
        extra = sorted(seen - expected)[:5]
        raise ValueError(
            f"prediction file does not exactly cover the test split: "
            f"{len(expected - seen)} missing, {len(seen - expected)} extra; "
            f"missing examples {missing}, extra examples {extra}"
        )
    return 100.0 * correct / len(labels_by_relpath)


def evaluate_run(run_dir: Path) -> tuple[str, dict]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    experiment = metadata["experiment"]
    labels_by_relpath = load_test_labels(infer_split_path(run_dir, metadata))
    results = {}
    for pred_path in sorted(run_dir.glob("*_predictions.json")):
        method = pred_path.name.removesuffix("_predictions.json")
        rows = json.loads(pred_path.read_text())
        method_meta = metadata.get("metrics", {}).get(method, {})
        if "pseudo_label_sources" not in method_meta:
            raise ValueError(f"{run_dir}: metadata.metrics.{method}.pseudo_label_sources is required")
        results[method] = {
            "top1_accuracy": accuracy(rows, labels_by_relpath),
            "pseudo_label_sources": method_meta["pseudo_label_sources"],
        }
    return experiment, results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    scores = {"experiments": {}}
    for run_dir in args.run_dirs:
        experiment, results = evaluate_run(run_dir)
        scores["experiments"].setdefault(experiment, {"results": {}})
        scores["experiments"][experiment]["results"].update(results)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
