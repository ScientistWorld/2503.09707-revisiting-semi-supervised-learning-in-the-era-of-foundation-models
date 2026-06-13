from __future__ import annotations

import argparse
import json
from pathlib import Path


def accuracy(rows: list[dict]) -> float:
    if not rows:
        raise ValueError("prediction file is empty")
    correct = sum(int(row["prediction"]) == int(row["label"]) for row in rows)
    return 100.0 * correct / len(rows)


def evaluate_run(run_dir: Path) -> tuple[str, dict]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    experiment = metadata["experiment"]
    results = {}
    for pred_path in sorted(run_dir.glob("*_predictions.json")):
        method = pred_path.name.removesuffix("_predictions.json")
        rows = json.loads(pred_path.read_text())
        method_meta = metadata.get("metrics", {}).get(method, {})
        results[method] = {
            "top1_accuracy": accuracy(rows),
            "pseudo_label_sources": method_meta.get("pseudo_label_sources", 0),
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
