from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def load_test_labels(split_path: Path) -> dict[str, int]:
    split = json.loads(split_path.read_text())
    class_to_id = {name: idx for idx, name in enumerate(split["classes"])}
    labels = {}
    for item in split["test"]:
        if "label" in item:
            labels[item["relpath"]] = int(item["label"])
            continue
        class_name = item["relpath"].split("/", 1)[0]
        if class_name not in class_to_id:
            raise ValueError(f"{split_path}: cannot infer class from relpath {item['relpath']!r}")
        labels[item["relpath"]] = class_to_id[class_name]
    return labels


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

    public_experiment = f"dtd_n{shots}_clip_ssl"
    allowed_experiments = {
        public_experiment,
        f"dtd_n{shots}_clip_pet",
    }
    if experiment not in allowed_experiments:
        raise ValueError(
            f"{run_dir}: metadata experiment '{experiment}' does not match "
            f"one of {sorted(allowed_experiments)} for shots={shots}"
        )
    metadata["_public_experiment"] = public_experiment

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


def bottom_quartile_class_accuracy(rows: list[dict], labels_by_relpath: dict[str, int]) -> float:
    by_class: dict[int, list[int]] = {}
    for row in rows:
        label = labels_by_relpath[row["relpath"]]
        by_class.setdefault(label, []).append(int(row["prediction"]) == label)
    class_acc = [100.0 * sum(values) / len(values) for values in by_class.values()]
    if not class_acc:
        raise ValueError("cannot compute class accuracy for an empty prediction file")
    class_acc.sort()
    count = max(1, len(class_acc) // 4)
    return sum(class_acc[:count]) / count


def confidence_ece(rows: list[dict], labels_by_relpath: dict[str, int], bins: int = 15) -> float:
    total = len(rows)
    if total == 0:
        raise ValueError("cannot compute ECE for an empty prediction file")

    ece = 0.0
    for bin_idx in range(bins):
        lower = bin_idx / bins
        upper = (bin_idx + 1) / bins
        in_bin = []
        for row in rows:
            conf = float(row.get("confidence", 1.0))
            if (bin_idx == 0 and lower <= conf <= upper) or (lower < conf <= upper):
                in_bin.append(row)
        if not in_bin:
            continue
        avg_conf = sum(float(row.get("confidence", 1.0)) for row in in_bin) / len(in_bin)
        avg_acc = sum(int(row["prediction"]) == labels_by_relpath[row["relpath"]] for row in in_bin) / len(in_bin)
        ece += (len(in_bin) / total) * abs(avg_acc - avg_conf)
    return 100.0 * ece


def evaluate_run(run_dir: Path) -> tuple[str, dict]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    labels_by_relpath = load_test_labels(infer_split_path(run_dir, metadata))
    experiment = metadata["_public_experiment"]
    results = {}
    for pred_path in sorted(run_dir.glob("*_predictions.json")):
        method = pred_path.name.removesuffix("_predictions.json")
        rows = json.loads(pred_path.read_text())
        method_meta = metadata.get("metrics", {}).get(method, {})
        source_ids = method_meta.get("pseudo_label_source_ids")
        if source_ids is not None:
            if not isinstance(source_ids, list):
                raise ValueError(f"{run_dir}: metadata.metrics.{method}.pseudo_label_source_ids must be a list")
            pseudo_label_sources = len(set(str(source) for source in source_ids))
            reported_sources = method_meta.get("pseudo_label_sources")
            if reported_sources is not None and int(reported_sources) != pseudo_label_sources:
                raise ValueError(
                    f"{run_dir}: metadata.metrics.{method}.pseudo_label_sources={reported_sources} "
                    f"does not match source id count {pseudo_label_sources}"
                )
        elif "pseudo_label_sources" in method_meta:
            pseudo_label_sources = int(method_meta["pseudo_label_sources"])
        else:
            raise ValueError(
                f"{run_dir}: metadata.metrics.{method}.pseudo_label_source_ids "
                f"or pseudo_label_sources is required"
            )
        trainable_params = method_meta.get("trainable_params")
        results[method] = {
            "top1_accuracy": accuracy(rows, labels_by_relpath),
            "bottom_quartile_class_accuracy": bottom_quartile_class_accuracy(rows, labels_by_relpath),
            "confidence_ece": confidence_ece(rows, labels_by_relpath),
            "pseudo_label_sources": pseudo_label_sources,
        }
        if trainable_params is not None:
            results[method]["trainable_params"] = int(trainable_params)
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
