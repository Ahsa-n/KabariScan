"""Build train / val / test folders from raw images.

Three modes:

  bottles   First demo: bottles and cans from the Drinking Waste dataset
            (configs/classes.yaml -> bottle_demo). Raw layout: data/raw/public/drinking_waste/<folder>/*.jpg
  pretrain  Public datasets mapped to broad materials (configs/classes.yaml -> public_mapping).
            Raw layout: data/raw/public/<dataset_name>/<folder>/*.jpg
  finetune  Your own photos, one folder per class id.
            Raw layout: data/raw/pakistan/<class_id>/*.jpg

Images are checked, converted to RGB JPEG, resized so the longer side is at most --max-side,
de-duplicated by content hash and split per class with a fixed seed.

Examples:
  python scripts/prepare_data.py --mode bottles
  python scripts/prepare_data.py --mode pretrain
  python scripts/prepare_data.py --mode finetune
"""
from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from common import ROOT, class_ids, list_images, load_config

MIN_PER_CLASS = 50


def collect_pretrain(raw: Path, config: dict) -> dict[str, list[Path]]:
    by_class: dict[str, list[Path]] = defaultdict(list)
    targets = set(config["pretrain_classes"])
    for dataset, mapping in config["public_mapping"].items():
        ds_dir = raw / "public" / dataset
        if not ds_dir.is_dir():
            print(f"  skip {dataset}: {ds_dir} not found")
            continue
        for folder, target in mapping.items():
            if target not in targets:
                raise ValueError(f"{dataset}/{folder} maps to unknown class {target!r}")
            src = find_folder(ds_dir, folder)
            files = list_images(src) if src else []
            by_class[target].extend(files)
            print(f"  {dataset}/{folder} -> {target}: {len(files)} images")
    return by_class


def find_folder(parent: Path, name: str) -> Path | None:
    """Return the subfolder called `name`, ignoring case (downloads spell folders differently)."""
    if not parent.is_dir():
        return None
    for p in parent.iterdir():
        if p.is_dir() and p.name.lower() == name.lower():
            return p
    return None


def collect_bottles(raw: Path, config: dict) -> dict[str, list[Path]]:
    demo = config["bottle_demo"]
    by_class: dict[str, list[Path]] = {c["id"]: [] for c in demo["classes"]}
    for dataset, mapping in demo["mapping"].items():
        ds_dir = raw / "public" / dataset
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"{ds_dir} not found; see data/README.md")
        for folder, target in mapping.items():
            if target not in by_class:
                raise ValueError(f"{dataset}/{folder} maps to unknown class {target!r}")
            src = find_folder(ds_dir, folder)
            files = list_images(src) if src else []
            by_class[target].extend(files)
            print(f"  {dataset}/{folder} -> {target}: {len(files)} images")
    return by_class


def collect_finetune(raw: Path, config: dict) -> dict[str, list[Path]]:
    by_class = {}
    base = raw / "pakistan"
    for cid in class_ids(config):
        by_class[cid] = list_images(base / cid)
    extra = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name not in by_class) if base.is_dir() else []
    if extra:
        print(f"  warning: folders not in configs/classes.yaml are ignored: {', '.join(extra)}")
    return by_class


def save_image(src: Path, dst: Path, max_side: int) -> bool:
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side))
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=92)
        return True
    except (UnidentifiedImageError, OSError) as e:
        print(f"  skip unreadable {src}: {e}")
        return False


def file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def split(items: list, val: float, test: float, rng: random.Random) -> dict[str, list]:
    items = items[:]
    rng.shuffle(items)
    n = len(items)
    n_test = round(n * test)
    n_val = round(n * val)
    return {"test": items[:n_test], "val": items[n_test:n_test + n_val], "train": items[n_test + n_val:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["bottles", "pretrain", "finetune"], required=True)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=None, help="default: data/processed/<mode>")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    config = load_config()
    out = args.out or ROOT / "data" / "processed" / args.mode
    print(f"Collecting images ({args.mode}) from {args.raw}")
    collect = {"bottles": collect_bottles, "pretrain": collect_pretrain, "finetune": collect_finetune}[args.mode]
    by_class = collect(args.raw, config)

    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(args.seed)
    seen: set[str] = set()
    counts: dict[str, dict[str, int]] = {}
    dupes = 0
    for cls, files in sorted(by_class.items()):
        unique = []
        for f in files:
            h = file_hash(f)
            if h in seen:
                dupes += 1
                continue
            seen.add(h)
            unique.append((f, h))
        parts = split(unique, args.val, args.test, rng)
        counts[cls] = {}
        for part, items in parts.items():
            ok = sum(save_image(f, out / part / cls / f"{h[:16]}.jpg", args.max_side) for f, h in items)
            counts[cls][part] = ok

    print(f"\nWrote {out}  (removed {dupes} duplicate files)")
    print(f"{'class':<16}{'train':>7}{'val':>6}{'test':>6}")
    for cls, c in counts.items():
        flag = "  <- needs more photos" if sum(c.values()) < MIN_PER_CLASS else ""
        print(f"{cls:<16}{c.get('train', 0):>7}{c.get('val', 0):>6}{c.get('test', 0):>6}{flag}")


if __name__ == "__main__":
    main()
