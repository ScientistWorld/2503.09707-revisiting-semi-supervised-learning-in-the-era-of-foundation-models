"""DTD few-shot semi-supervised split utilities.

The paper evaluates DTD under VTAB-style few-shot SSL settings.  This module
keeps data handling method-agnostic: it exposes labeled, unlabeled, validation,
and test image paths without importing the reproduction method.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DtdSplits:
    classes: list[str]
    labeled: list[dict]
    unlabeled: list[dict]
    val: list[dict]
    test: list[dict]


def _read_split_file(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in path.read_text().splitlines():
        rel = line.strip()
        if not rel:
            continue
        cls = rel.split("/", 1)[0]
        rows.append((rel, cls))
    return rows


def build_dtd_splits(root: Path, shots: int, seed: int = 0, split_id: int = 1) -> DtdSplits:
    dtd_root = root / "dtd"
    labels_root = dtd_root / "labels"
    image_root = dtd_root / "images"
    official_train_rows = _read_split_file(labels_root / f"train{split_id}.txt")
    official_val_rows = _read_split_file(labels_root / f"val{split_id}.txt")
    test_rows = _read_split_file(labels_root / f"test{split_id}.txt")
    classes = sorted({cls for _, cls in official_train_rows + official_val_rows + test_rows})
    class_to_id = {cls: idx for idx, cls in enumerate(classes)}

    rng = random.Random(seed)
    by_class: dict[str, list[str]] = {cls: [] for cls in classes}
    for rel, cls in official_train_rows + official_val_rows:
        by_class[cls].append(rel)

    labeled_rel: set[str] = set()
    val_rel: set[str] = set()
    train_rows: list[tuple[str, str]] = []
    for cls, rels in by_class.items():
        rels = sorted(rels)
        rng.shuffle(rels)
        if len(rels) < 16 + shots:
            raise ValueError(f"class {cls} has only {len(rels)} train examples, need {shots}")
        val_rel.update(rels[:16])
        train_rels = rels[16:]
        labeled_rel.update(train_rels[:shots])
        train_rows.extend((rel, cls) for rel in train_rels)

    def make_item(rel: str, cls: str, include_label: bool) -> dict:
        item = {
            "path": str(image_root / rel),
            "relpath": rel,
        }
        if include_label:
            item["label"] = class_to_id[cls]
            item["class_name"] = cls
        return item

    labeled = [make_item(rel, cls, include_label=True) for rel, cls in train_rows if rel in labeled_rel]
    unlabeled = [make_item(rel, cls, include_label=False) for rel, cls in train_rows if rel not in labeled_rel]
    val = [make_item(rel, cls, include_label=False) for cls, rels in by_class.items() for rel in rels if rel in val_rel]
    test = [make_item(rel, cls, include_label=False) for rel, cls in test_rows]
    return DtdSplits(classes=classes, labeled=labeled, unlabeled=unlabeled, val=val, test=test)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/downloads"))
    parser.add_argument("--shots", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-id", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    splits = build_dtd_splits(args.root, args.shots, args.seed, args.split_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(asdict(splits), indent=2))


if __name__ == "__main__":
    main()
