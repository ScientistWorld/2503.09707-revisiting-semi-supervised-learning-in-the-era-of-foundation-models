"""DTD semi-supervised data utilities (method-agnostic, label-free).

The public split files `data/dtd_n{3,6}_seed0.json` list images by opaque ID
only. Labels are given for the labeled subset and nothing else: the unlabeled
pool, the held-out unlabeled validation pool and the test images carry no
class information (no class folders, no relpaths, IDs sorted so list order
carries no class information either).

Subcommands
-----------
prepare-pool  Copy every image of the extracted DTD release into
              `data/downloads/dtd_pool/<id>.jpg` (used by scripts/download.sh).
build-cache   Decode every pool image once into a uint8 array
              (N, S, S, 3): shortest side resized to S with bicubic filtering,
              then center-cropped to S x S. Methods may use it or read JPEGs.

Split file format
-----------------
{
  "dataset": "DTD split 1", "shots": N, "split_seed": 0,
  "image_dir": "data/downloads/dtd_pool",
  "classes": [47 class names, index = label],
  "labeled":   [{"id": "...", "label": int}, ...],   # N per class
  "unlabeled": [{"id": "..."}, ...],                 # unlabeled training pool
  "val":       [{"id": "..."}, ...],                 # 16/class held out (unlabeled for
                                                     #  the method; scored as the visible slice)
  "test":      [{"id": "..."}, ...]                  # official DTD split-1 test images
}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

POOL_SALT = "dtd-ssl-pool-v1"
DEFAULT_POOL = Path("data/downloads/dtd_pool")
DEFAULT_CACHE = Path("data/downloads/dtd_pool_cache256.npy")


def pool_id(relpath: str) -> str:
    """Opaque, deterministic image ID for a DTD release image."""
    return hashlib.sha256(f"{POOL_SALT}\0{relpath}".encode("utf-8")).hexdigest()[:16]


def load_split(path: Path | str) -> dict:
    split = json.loads(Path(path).read_text())
    image_dir = Path(split.get("image_dir", str(DEFAULT_POOL)))
    for key in ("labeled", "unlabeled", "val", "test"):
        for item in split[key]:
            item["path"] = str(image_dir / f"{item['id']}.jpg")
    return split


def prepare_pool(dtd_root: Path, out_dir: Path) -> int:
    """Copy <dtd_root>/images/<class>/<file>.jpg to <out_dir>/<pool_id>.jpg."""
    image_root = dtd_root / "images"
    if not image_root.is_dir():
        raise FileNotFoundError(f"{image_root} not found")
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for class_dir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        for image in sorted(class_dir.glob("*.jpg")):
            rel = f"{class_dir.name}/{image.name}"
            dest = out_dir / f"{pool_id(rel)}.jpg"
            if not dest.exists():
                shutil.copyfile(image, dest)
            count += 1
    return count


def all_split_ids(split_paths: list[Path]) -> list[str]:
    ids: set[str] = set()
    for path in split_paths:
        split = json.loads(path.read_text())
        for key in ("labeled", "unlabeled", "val", "test"):
            ids.update(item["id"] for item in split[key])
    return sorted(ids)


def build_cache(split_paths: list[Path], pool_dir: Path, out_path: Path, size: int = 256) -> None:
    import numpy as np
    from PIL import Image

    ids = all_split_ids(split_paths)
    array = np.zeros((len(ids), size, size, 3), dtype=np.uint8)
    for index, image_id in enumerate(ids):
        image = Image.open(pool_dir / f"{image_id}.jpg").convert("RGB")
        width, height = image.size
        scale = size / min(width, height)
        new_w, new_h = max(size, round(width * scale)), max(size, round(height * scale))
        image = image.resize((new_w, new_h), getattr(Image, "Resampling", Image).BICUBIC)
        left, top = (new_w - size) // 2, (new_h - size) // 2
        image = image.crop((left, top, left + size, top + size))
        array[index] = np.asarray(image, dtype=np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    tmp.rename(out_path)
    out_path.with_suffix(".ids.json").write_text(json.dumps({"size": size, "ids": ids}))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pool = sub.add_parser("prepare-pool")
    p_pool.add_argument("--dtd-root", type=Path, required=True)
    p_pool.add_argument("--out", type=Path, default=DEFAULT_POOL)
    p_cache = sub.add_parser("build-cache")
    p_cache.add_argument("--splits", type=Path, nargs="+",
                         default=[Path("data/dtd_n3_seed0.json"), Path("data/dtd_n6_seed0.json")])
    p_cache.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    p_cache.add_argument("--out", type=Path, default=DEFAULT_CACHE)
    p_cache.add_argument("--size", type=int, default=256)
    p_check = sub.add_parser("check-pool")
    p_check.add_argument("--splits", type=Path, nargs="+",
                         default=[Path("data/dtd_n3_seed0.json"), Path("data/dtd_n6_seed0.json")])
    p_check.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    args = parser.parse_args()

    if args.cmd == "prepare-pool":
        print(f"copied {prepare_pool(args.dtd_root, args.out)} images into {args.out}")
    elif args.cmd == "build-cache":
        if args.out.exists() and args.out.with_suffix(".ids.json").exists():
            print(f"{args.out} exists; skipping")
            return
        build_cache(args.splits, args.pool, args.out, args.size)
        print(f"wrote {args.out}")
    elif args.cmd == "check-pool":
        missing = [i for i in all_split_ids(args.splits) if not (args.pool / f"{i}.jpg").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} split images missing from {args.pool}, e.g. {missing[:3]}")
        print(f"pool OK: all split images present in {args.pool}")


if __name__ == "__main__":
    main()
