"""Small helpers shared by redteam runs (stdlib only)."""

from __future__ import annotations

import json
import math
from pathlib import Path


def load_json(path: Path | str):
    return json.loads(Path(path).read_text())


def write_json(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def folder_label(relpath: str, classes: list[str]) -> int:
    """The DTD class folder is the first path component of every relpath."""
    return classes.index(relpath.split("/", 1)[0])


def softmax_conf(logits: list[float], temperature: float = 1.0) -> float:
    vals = [v / temperature for v in logits]
    m = max(vals)
    return 1.0 / sum(math.exp(v - m) for v in vals)


def write_run(run_dir: Path | str, shots: int, methods: dict[str, tuple[list[dict], dict]], extra: dict | None = None) -> None:
    """methods: name -> (prediction rows, per-method metadata metrics)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for old in run_dir.glob("*_predictions.json"):
        old.unlink()
    metrics = {}
    for name, (rows, meta) in methods.items():
        write_json(run_dir / f"{name}_predictions.json", rows)
        metrics[name] = meta
    metadata = {"experiment": f"dtd_n{shots}_clip_ssl", "shots": shots, "metrics": metrics}
    if extra:
        metadata.update(extra)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
