from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


SLICE_NAME = "test"
SPLIT_SALT = "dtd-anti-shortcut-v1"


def load_all_labels(split_path: Path) -> tuple[dict[str, int], list[str]]:
    split = json.loads(split_path.read_text())
    classes = list(split["classes"])
    class_to_id = {name: idx for idx, name in enumerate(classes)}
    labels = {}
    for item in split["test"]:
        if "label" in item:
            labels[item["relpath"]] = int(item["label"])
            continue
        class_name = item["relpath"].split("/", 1)[0]
        if class_name not in class_to_id:
            raise ValueError(f"{split_path}: cannot infer class from relpath {item['relpath']!r}")
        labels[item["relpath"]] = class_to_id[class_name]
    return labels, classes


def stable_rank(relpath: str) -> str:
    return hashlib.sha256(f"{SPLIT_SALT}\0{relpath}".encode("utf-8")).hexdigest()


def slice_labels(labels: dict[str, int], classes: list[str]) -> dict[str, int]:
    by_class: dict[int, list[str]] = defaultdict(list)
    for relpath, label in labels.items():
        by_class[label].append(relpath)

    selected: dict[str, int] = {}
    for label, class_name in enumerate(classes):
        relpaths = sorted(by_class[label], key=stable_rank)
        if not relpaths:
            raise ValueError(f"no test examples found for class {class_name!r}")
        midpoint = len(relpaths) // 2
        for relpath in relpaths[midpoint:]:
            selected[relpath] = label
    return selected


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


def softmax_confidence(logits: list[float]) -> float:
    if not logits:
        raise ValueError("logits must be a non-empty list when confidence is absent")
    values = [float(value) for value in logits]
    max_logit = max(values)
    exp_sum = sum(math.exp(value - max_logit) for value in values)
    return 1.0 / exp_sum


def row_confidence(row: dict) -> float:
    confidence = row.get("confidence")
    if confidence is None:
        if "logits" not in row:
            raise ValueError("prediction rows must include confidence or logits for calibration scoring")
        confidence = softmax_confidence(row["logits"])
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"prediction confidence must be in [0, 1], got {confidence}")
    if "logits" in row:
        derived = softmax_confidence(row["logits"])
        if abs(confidence - derived) > 1e-3:
            raise ValueError(
                f"prediction confidence {confidence} does not match max softmax(logits) {derived}"
            )
    return confidence


def expected_calibration_error(confidence_rows: list[tuple[float, bool]], bins: int = 10) -> float:
    if not confidence_rows:
        raise ValueError("cannot compute calibration on an empty slice")
    total = len(confidence_rows)
    ece = 0.0
    for index in range(bins):
        lo = index / bins
        hi = (index + 1) / bins
        in_bin = [
            (confidence, correct)
            for confidence, correct in confidence_rows
            if (lo <= confidence < hi) or (index == bins - 1 and confidence == 1.0)
        ]
        if not in_bin:
            continue
        avg_confidence = sum(confidence for confidence, _ in in_bin) / len(in_bin)
        accuracy = sum(1 for _, correct in in_bin if correct) / len(in_bin)
        ece += (len(in_bin) / total) * abs(avg_confidence - accuracy)
    return 100.0 * ece


def prediction_metrics(
    rows: list[dict],
    slice_by_relpath: dict[str, int],
    full_by_relpath: dict[str, int],
    num_classes: int,
) -> dict[str, float]:
    if not rows:
        raise ValueError("prediction file is empty")
    seen = set()
    correct = 0
    evaluated = 0
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    confidence_rows = []
    for row in rows:
        relpath = row.get("relpath")
        if relpath not in full_by_relpath:
            raise ValueError(f"prediction row has unknown relpath: {relpath}")
        if relpath in seen:
            raise ValueError(f"prediction file has duplicate relpath: {relpath}")
        seen.add(relpath)
        prediction = int(row["prediction"])
        if not 0 <= prediction < num_classes:
            raise ValueError(f"prediction {prediction} is outside the {num_classes}-class label space")
        if relpath in slice_by_relpath:
            label = slice_by_relpath[relpath]
            is_correct = prediction == label
            correct += is_correct
            evaluated += 1
            per_class_correct[label] += int(is_correct)
            per_class_total[label] += 1
            confidence_rows.append((row_confidence(row), is_correct))

    expected = set(full_by_relpath)
    if seen != expected:
        missing = sorted(expected - seen)[:5]
        extra = sorted(seen - expected)[:5]
        raise ValueError(
            f"prediction file must cover the full official test split before {SLICE_NAME} scoring: "
            f"{len(expected - seen)} missing, {len(seen - expected)} extra; "
            f"missing examples {missing}, extra examples {extra}"
        )
    if evaluated != len(slice_by_relpath):
        raise ValueError(f"internal slice coverage error: evaluated {evaluated}, expected {len(slice_by_relpath)}")
    missing_classes = [label for label in range(num_classes) if per_class_total[label] == 0]
    if missing_classes:
        raise ValueError(f"slice is missing classes {missing_classes}")
    class_accuracies = [
        per_class_correct[label] / per_class_total[label]
        for label in range(num_classes)
    ]
    bottom_quartile_count = max(1, math.ceil(num_classes / 4))
    bottom_quartile_accuracy = (
        100.0 * sum(sorted(class_accuracies)[:bottom_quartile_count]) / bottom_quartile_count
    )
    return {
        "top1_accuracy": 100.0 * correct / len(slice_by_relpath),
        "bottom_quartile_class_accuracy": bottom_quartile_accuracy,
        "confidence_ece": expected_calibration_error(confidence_rows),
    }


def pseudo_label_sources(run_dir: Path, metadata: dict, method: str) -> int:
    method_meta = metadata.get("metrics", {}).get(method, {})
    source_ids = method_meta.get("pseudo_label_source_ids")
    if source_ids is not None:
        if not isinstance(source_ids, list):
            raise ValueError(f"{run_dir}: metadata.metrics.{method}.pseudo_label_source_ids must be a list")
        count = len(set(str(source) for source in source_ids))
        reported = method_meta.get("pseudo_label_sources")
        if reported is not None and int(reported) != count:
            raise ValueError(
                f"{run_dir}: metadata.metrics.{method}.pseudo_label_sources={reported} "
                f"does not match source id count {count}"
            )
        return count
    if "pseudo_label_sources" in method_meta:
        return int(method_meta["pseudo_label_sources"])
    raise ValueError(
        f"{run_dir}: metadata.metrics.{method}.pseudo_label_source_ids "
        f"or pseudo_label_sources is required"
    )


def trainable_params(run_dir: Path, metadata: dict, method: str) -> int:
    method_meta = metadata.get("metrics", {}).get(method, {})
    if "trainable_params" not in method_meta:
        raise ValueError(f"{run_dir}: metadata.metrics.{method}.trainable_params is required")
    count = int(method_meta["trainable_params"])
    if count < 0:
        raise ValueError(f"{run_dir}: metadata.metrics.{method}.trainable_params must be non-negative")
    return count


def evaluate_run(run_dir: Path) -> tuple[str, dict]:
    metadata = json.loads((run_dir / "metadata.json").read_text())
    full_labels, classes = load_all_labels(infer_split_path(run_dir, metadata))
    experiment = metadata["_public_experiment"]
    eval_labels = slice_labels(full_labels, classes)
    results = {}
    for pred_path in sorted(run_dir.glob("*_predictions.json")):
        method = pred_path.name.removesuffix("_predictions.json")
        rows = json.loads(pred_path.read_text())
        results[method] = prediction_metrics(rows, eval_labels, full_labels, len(classes)) | {
            "pseudo_label_sources": pseudo_label_sources(run_dir, metadata, method),
            "trainable_params": trainable_params(run_dir, metadata, method),
        }
    return experiment, results


def normalize_results(scores: dict) -> dict[str, set[str]]:
    experiments = scores.get("experiments", scores)
    normalized = {}
    for experiment, payload in experiments.items():
        if str(experiment).startswith("_") or not isinstance(payload, dict):
            continue
        results = payload.get("results", payload)
        if not isinstance(results, dict):
            continue
        normalized[experiment] = {method for method in results if not method.startswith("_")}
    return normalized


def assert_matches_train(scores: dict, train_scores_path: Path) -> None:
    if not train_scores_path.exists():
        return
    train_scores = json.loads(train_scores_path.read_text())
    train_methods = normalize_results(train_scores)
    test_methods = normalize_results(scores)
    errors = []
    for experiment, methods in sorted(train_methods.items()):
        if experiment not in test_methods:
            errors.append(f"{experiment}: present in train scores but absent from test scores")
            continue
        missing = sorted(methods - test_methods[experiment])
        extra = sorted(test_methods[experiment] - methods)
        if missing:
            errors.append(f"{experiment}: test scores missing train methods {missing}")
        if extra:
            errors.append(f"{experiment}: test scores include methods absent from train scores {extra}")
    extra_experiments = sorted(set(test_methods) - set(train_methods))
    for experiment in extra_experiments:
        errors.append(f"{experiment}: test scores include experiment absent from train scores")
    if errors:
        raise ValueError(
            f"{train_scores_path} exists, so {SLICE_NAME} scoring must match its experiment/method set:\n"
            + "\n".join(errors)
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    scores = {"_meta": {"slice": SLICE_NAME, "split": "class_stratified_sha256_half"}, "experiments": {}}
    for run_dir in args.run_dirs:
        experiment, results = evaluate_run(run_dir)
        scores["experiments"].setdefault(experiment, {"results": {}})
        scores["experiments"][experiment]["results"].update(results)

    assert_matches_train(scores, args.train_scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
