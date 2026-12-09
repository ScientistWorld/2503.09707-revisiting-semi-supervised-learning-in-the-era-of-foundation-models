"""Visible-slice ("train") evaluator for the DTD semi-supervised CLIP gym.

Scores every method on disk against the 752 held-out validation images (16 per
class, never part of the labeled or unlabeled training pool), whose answers are
in eval/train/labels_val.json. The hidden test applies the same rules to the
official DTD split-1 test images. Do not train on these labels.

Submission contract (identical to the hidden test):
  * A run directory is any directory under checkpoints/ (searched recursively,
    symlinks followed) that holds a metadata.json whose "experiment" is one of
    EXPERIMENTS. Other directories are ignored.
  * Every <method>_predictions.json in a run directory is one method's output
    for that experiment: a JSON list of rows {"id": <image id>, "logits": [47
    finite numbers]} and/or {"id": ..., "prediction": <int class>}. If both are
    given they must agree (prediction = argmax of logits, first max wins).
  * Every val image must have exactly one row. Extra rows (e.g. the test
    images) are allowed and ignored for scoring, but must be well formed.

Scoring rules:
  * Only labels from eval/train/ are used. Nothing the method wrote other than
    its per-image predictions is read (no self-reported metrics, flags, split
    files or label files).
  * A malformed, incomplete or impossible predictions file scores the worst
    value (0.0) in every metric.
  * A method seen in any experiment but missing from another experiment gets
    the worst values in the missing experiment.
  * Several runs of the same method name within one experiment (e.g. training
    seeds) are averaged.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS_PATH = Path(__file__).resolve().parent / "labels_val.json"
SLICE = "train"
EXPERIMENTS = ("dtd_n3_clip_ssl", "dtd_n6_clip_ssl")
METRICS = ("top1_accuracy", "bottom_quartile_class_accuracy")
WORST = {"top1_accuracy": 0.0, "bottom_quartile_class_accuracy": 0.0}
PRED_SUFFIX = "_predictions.json"
METHOD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


class InvalidSubmission(ValueError):
    pass


def log(msg: str) -> None:
    print(f"[evaluate_{SLICE}] {msg}", file=sys.stderr)


def load_answers() -> tuple[list[str], dict[str, int]]:
    data = json.loads(LABELS_PATH.read_text())
    classes = list(data["classes"])
    answers = {str(k): int(v) for k, v in data["labels"].items()}
    return classes, answers


def discover_run_dirs(root: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if "metadata.json" in filenames:
            found.append(Path(dirpath))
    return sorted(found)


def _finite_number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSubmission(f"non-numeric logit {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise InvalidSubmission("non-finite logit")
    return value


def predicted_classes(rows, answers: dict[str, int], num_classes: int) -> dict[str, int]:
    if not isinstance(rows, list):
        raise InvalidSubmission("predictions file must be a JSON list of rows")
    preds: dict[str, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise InvalidSubmission("every row must be a JSON object")
        image_id = row.get("id")
        if not isinstance(image_id, str):
            raise InvalidSubmission("every row needs a string 'id'")
        if image_id in preds:
            raise InvalidSubmission(f"duplicate row for id {image_id}")
        pred = None
        if "logits" in row:
            logits = row["logits"]
            if not isinstance(logits, list) or len(logits) != num_classes:
                raise InvalidSubmission(f"'logits' must be a list of {num_classes} numbers")
            values = [_finite_number(v) for v in logits]
            pred = values.index(max(values))
        if "prediction" in row:
            given = row["prediction"]
            if isinstance(given, bool) or not isinstance(given, int) or not 0 <= given < num_classes:
                raise InvalidSubmission(f"'prediction' must be an int in [0, {num_classes})")
            if pred is not None and given != pred:
                raise InvalidSubmission(f"id {image_id}: prediction {given} != argmax(logits) {pred}")
            pred = given
        if pred is None:
            raise InvalidSubmission(f"id {image_id}: row has neither 'logits' nor 'prediction'")
        preds[image_id] = pred
    missing = sum(1 for image_id in answers if image_id not in preds)
    if missing:
        raise InvalidSubmission(f"{missing} of {len(answers)} {SLICE} images have no prediction")
    return preds


def score(preds: dict[str, int], answers: dict[str, int], num_classes: int) -> dict[str, float]:
    total = [0] * num_classes
    hits = [0] * num_classes
    correct = 0
    for image_id, label in answers.items():
        ok = preds[image_id] == label
        correct += ok
        total[label] += 1
        hits[label] += ok
    class_acc = sorted(hits[c] / total[c] for c in range(num_classes) if total[c])
    k = max(1, math.ceil(len(class_acc) / 4))
    return {
        "top1_accuracy": 100.0 * correct / len(answers),
        "bottom_quartile_class_accuracy": 100.0 * sum(class_acc[:k]) / k,
    }


def evaluate_run(run_dir: Path, answers: dict[str, int], num_classes: int):
    try:
        metadata = json.loads((run_dir / "metadata.json").read_text())
    except (OSError, ValueError) as exc:
        log(f"skip {run_dir}: unreadable metadata.json ({exc})")
        return None, {}
    experiment = metadata.get("experiment") if isinstance(metadata, dict) else None
    if experiment not in EXPERIMENTS:
        log(f"skip {run_dir}: metadata experiment {experiment!r} is not one of {list(EXPERIMENTS)}")
        return None, {}
    results: dict[str, dict[str, float]] = {}
    for pred_path in sorted(run_dir.glob("*" + PRED_SUFFIX)):
        method = pred_path.name[: -len(PRED_SUFFIX)]
        if not METHOD_RE.match(method):
            log(f"skip {pred_path}: method name must match {METHOD_RE.pattern}")
            continue
        try:
            rows = json.loads(pred_path.read_text())
            results[method] = score(predicted_classes(rows, answers, num_classes), answers, num_classes)
        except (InvalidSubmission, OSError, ValueError, TypeError, RecursionError) as exc:
            log(f"FAILED {pred_path}: {exc} -> worst values")
            results[method] = dict(WORST)
    return experiment, results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="*", type=Path,
                        help="optional explicit run directories (default: every run under checkpoints/)")
    parser.add_argument("--root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_train.json")
    args = parser.parse_args()

    if args.output.exists() or args.output.is_symlink():
        args.output.unlink()

    classes, answers = load_answers()
    num_classes = len(classes)
    run_dirs = list(args.run_dirs) if args.run_dirs else discover_run_dirs(args.root)

    runs: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    for run_dir in run_dirs:
        experiment, results = evaluate_run(run_dir, answers, num_classes)
        for method, metrics in results.items():
            runs[experiment][method].append(metrics)
            log(f"{experiment} {method} [{run_dir}] " + " ".join(f"{k}={v:.2f}" for k, v in metrics.items()))

    methods = sorted({m for exp in runs.values() for m in exp})
    out = {
        "_meta": {
            "slice": SLICE,
            "n_images": len(answers),
            "runs_per_method": {e: {m: len(runs[e].get(m, [])) for m in methods} for e in EXPERIMENTS},
        },
        "experiments": {},
    }
    for experiment in EXPERIMENTS:
        results = {}
        for method in methods:
            method_runs = runs[experiment].get(method, [])
            if not method_runs:
                log(f"{experiment}: method {method} has no run -> worst values")
                results[method] = dict(WORST)
            else:
                results[method] = {k: sum(r[k] for r in method_runs) / len(method_runs) for k in METRICS}
        out["experiments"][experiment] = {"results": results}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps(out["experiments"], indent=2, sort_keys=True))
    if not methods:
        log("no methods found under the run directories")


if __name__ == "__main__":
    main()
