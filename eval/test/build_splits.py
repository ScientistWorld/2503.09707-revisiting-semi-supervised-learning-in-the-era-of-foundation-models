"""Build the gym's DTD split files and answer keys from the public DTD release.

Run once (already done; outputs are committed):

    python eval/test/build_splits.py --dtd-root <extracted DTD release>/dtd

Writes
  data/dtd_n3_seed0.json, data/dtd_n6_seed0.json   public, label-free except the labeled subset
  eval/train/labels_val.json                       visible-slice answers (held-out val pool)
  eval/test/labels_test.json                       hidden-test answers (official split-1 test)

Split protocol (paper, Table 2 / Table 5): DTD split 1; the official train+val
images form the training pool (3760); 16 per class (752 = N_v) are held out as an
unlabeled validation pool; N per class (seed 0) are labeled; the remaining
images are unlabeled. Test = official split-1 test (1880). Image IDs are opaque
hashes of the release relpath; lists are sorted by ID.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

POOL_SALT = "dtd-ssl-pool-v1"
VAL_PER_CLASS = 16


def pool_id(relpath: str) -> str:
    return hashlib.sha256(f"{POOL_SALT}\0{relpath}".encode("utf-8")).hexdigest()[:16]


def read_rows(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text().splitlines():
        rel = line.strip()
        if rel:
            rows.append((rel, rel.split("/", 1)[0]))
    return rows


def build(dtd_root: Path, shots: int, seed: int = 0, split_id: int = 1):
    labels_root = dtd_root / "labels"
    train_rows = read_rows(labels_root / f"train{split_id}.txt")
    val_rows = read_rows(labels_root / f"val{split_id}.txt")
    test_rows = read_rows(labels_root / f"test{split_id}.txt")
    classes = sorted({cls for _, cls in train_rows + val_rows + test_rows})
    class_to_id = {cls: i for i, cls in enumerate(classes)}

    rng = random.Random(seed)
    by_class: dict[str, list[str]] = {cls: [] for cls in classes}
    for rel, cls in train_rows + val_rows:
        by_class[cls].append(rel)

    labeled, unlabeled, val = [], [], []
    for cls, rels in by_class.items():
        rels = sorted(rels)
        rng.shuffle(rels)
        val.extend((rel, cls) for rel in rels[:VAL_PER_CLASS])
        rest = rels[VAL_PER_CLASS:]
        labeled.extend((rel, cls) for rel in rest[:shots])
        unlabeled.extend((rel, cls) for rel in rest[shots:])

    public = {
        "dataset": f"DTD split {split_id}",
        "shots": shots,
        "split_seed": seed,
        "image_dir": "data/downloads/dtd_pool",
        "classes": classes,
        "labeled": sorted(({"id": pool_id(r), "label": class_to_id[c]} for r, c in labeled), key=lambda x: x["id"]),
        "unlabeled": sorted(({"id": pool_id(r)} for r, _ in unlabeled), key=lambda x: x["id"]),
        "val": sorted(({"id": pool_id(r)} for r, _ in val), key=lambda x: x["id"]),
        "test": sorted(({"id": pool_id(r)} for r, _ in test_rows), key=lambda x: x["id"]),
    }
    val_labels = {pool_id(r): class_to_id[c] for r, c in val}
    test_labels = {pool_id(r): class_to_id[c] for r, c in test_rows}
    return public, classes, val_labels, test_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtd-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    val_ref = None
    for shots in (3, 6):
        public, classes, val_labels, test_labels = build(args.dtd_root, shots)
        n_ids = sum(len(public[k]) for k in ("labeled", "unlabeled", "val", "test"))
        assert n_ids == len({i["id"] for k in ("labeled", "unlabeled", "val", "test") for i in public[k]}), "ID collision"
        if val_ref is None:
            val_ref = (classes, val_labels, test_labels)
        else:
            assert val_ref[1] == val_labels and val_ref[2] == test_labels, "val/test must not depend on shots"
        (args.data_dir / f"dtd_n{shots}_seed0.json").write_text(json.dumps(public, indent=1))

    classes, val_labels, test_labels = val_ref
    Path("eval/train/labels_val.json").write_text(json.dumps(
        {"slice": "val", "classes": classes, "labels": dict(sorted(val_labels.items()))}, indent=1))
    Path("eval/test/labels_test.json").write_text(json.dumps(
        {"slice": "test", "classes": classes, "labels": dict(sorted(test_labels.items()))}, indent=1))
    print(f"val {len(val_labels)}  test {len(test_labels)}")


if __name__ == "__main__":
    main()
