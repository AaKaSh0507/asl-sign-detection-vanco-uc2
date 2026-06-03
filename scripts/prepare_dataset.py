#!/usr/bin/env python3
"""Build the YOLO train/val/test split from collected + annotated images.

INPUT  (produced by collect_images.py + your annotation tool)
    data/raw/<CLASS>/<image>.jpg          # the captured frame
    data/raw/<CLASS>/<image>.txt          # YOLO bbox label (next to image), OR
    data/labels/<CLASS>/<image>.txt       # YOLO bbox label (separate folder)

OUTPUT (consumed by train.py / evaluate.py via data.yaml)
    data/images/{train,val,test}/<image>.jpg
    data/labels/{train,val,test}/<image>.txt

CLASS ASSIGNMENT
    --label-mode folder (default): the class id in each label line is OVERWRITTEN
        with the global index of the containing data/raw/<CLASS>/ folder. This means
        you only ever annotate the hand BOX (class can be a single "hand" class in
        LabelImg); the correct ASL letter is assigned automatically from the folder.
        Foolproof and avoids class-index drift between tools.
    --label-mode file: trust the class ids already written in the .txt files
        (use this for multi-sign-per-image annotation).

SIGNER-AWARE SPLIT (drives the "signer-independent split" evaluation criterion)
    Filenames from collect_images.py look like  A_s1_20260603_101501_123.jpg
    -> the 2nd underscore-token ("s1") is the SIGNER tag.
    * --split-by signer (default): all images from a given signer land entirely in
       ONE split, so val/test signers are unseen during training (true generalisation).
    * --split-by random: stratified random split per class (use only if you have a
       single signer; a warning is printed).
    * --holdout-signer s3 : force every image from signer s3 into the TEST set.

USAGE
    python scripts/prepare_dataset.py --val 0.2 --test 0.1
    python scripts/prepare_dataset.py --split-by signer --holdout-signer s3
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asl.config import REPO_ROOT, load_class_names, write_data_yaml  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Split annotated raw images into a YOLO train/val/test dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--raw", default=str(REPO_ROOT / "data" / "raw"),
                   help="Root holding data/raw/<CLASS>/ images (+ optional .txt)")
    p.add_argument("--labels", default=str(REPO_ROOT / "data" / "labels_src"),
                   help="Optional alternate label root: <labels>/<CLASS>/<stem>.txt")
    p.add_argument("--out", default=str(REPO_ROOT / "data"),
                   help="Output data root (creates images/ and labels/ subfolders)")
    p.add_argument("--val", type=float, default=0.2, help="Validation fraction")
    p.add_argument("--test", type=float, default=0.1, help="Test fraction")
    p.add_argument("--label-mode", choices=["folder", "file"], default="folder",
                   help="folder: assign class from data/raw/<CLASS>/ folder name; "
                        "file: trust class ids already in the .txt labels")
    p.add_argument("--split-by", choices=["signer", "random"], default="signer",
                   help="Group split by signer (recommended) or stratified random")
    p.add_argument("--holdout-signer", default=None,
                   help="Force all images from this signer into the test split")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--copy", action="store_true", default=True,
                   help="Copy files (default). Use --symlink to symlink instead.")
    p.add_argument("--symlink", action="store_true", help="Symlink instead of copy")
    p.add_argument("--dry-run", action="store_true",
                   help="Report the planned split without writing any files")
    return p.parse_args()


def signer_of(stem: str) -> str:
    """Extract the signer tag (2nd token) from '<LABEL>_<signer>_<ts...>'."""
    parts = stem.split("_")
    return parts[1] if len(parts) >= 2 else "s1"


def find_label(img: Path, class_dir: Path, labels_root: Path, class_name: str) -> Optional[Path]:
    """Locate the YOLO .txt for an image: next to it, or in <labels>/<CLASS>/."""
    cand1 = img.with_suffix(".txt")
    if cand1.exists():
        return cand1
    cand2 = labels_root / class_name / (img.stem + ".txt")
    if cand2.exists():
        return cand2
    return None


def gather(raw_root: Path, labels_root: Path, names: List[str]):
    """Return list of (img_path, label_path, class_id, signer) and stats."""
    items = []
    per_class = defaultdict(int)
    missing_labels = defaultdict(int)
    for cid, name in enumerate(names):
        class_dir = raw_root / name
        if not class_dir.exists():
            continue
        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            per_class[name] += 1
            lbl = find_label(img, class_dir, labels_root, name)
            if lbl is None:
                missing_labels[name] += 1
                continue
            items.append((img, lbl, cid, signer_of(img.stem)))
    return items, per_class, missing_labels


def remap_label_lines(label_path: Path, class_id: int, mode: str) -> List[str]:
    """Read YOLO label lines; in folder mode overwrite the class id with class_id."""
    out = []
    for line in label_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue  # skip malformed
        if mode == "folder":
            parts[0] = str(class_id)
        out.append(" ".join(parts))
    return out


def assign_splits(items, names, args) -> Dict[str, List]:
    """Return {'train': [...], 'val': [...], 'test': [...]} list of item tuples."""
    rng = random.Random(args.seed)
    splits = {"train": [], "val": [], "test": []}

    if args.split_by == "signer":
        # Map signer -> items; assign whole signers to splits to keep them disjoint.
        by_signer = defaultdict(list)
        for it in items:
            by_signer[it[3]].append(it)
        signers = sorted(by_signer.keys())

        if args.holdout_signer and args.holdout_signer in by_signer:
            splits["test"].extend(by_signer.pop(args.holdout_signer))
            signers = sorted(by_signer.keys())

        if len(signers) <= 1:
            print("[prepare] WARNING: only one signer found -> a true signer-independent "
                  "split is impossible. Falling back to stratified RANDOM split. "
                  "Collect a 2nd signer for the strongest evaluation.")
            return assign_splits(items, names, _force_random(args))

        rng.shuffle(signers)
        # Greedily allocate signers to val/test until target image fractions are met.
        total = len(items)
        want_test = args.test * total
        want_val = args.val * total
        have_test = len(splits["test"])
        have_val = 0
        for s in signers:
            group = by_signer[s]
            if have_test < want_test:
                splits["test"].extend(group)
                have_test += len(group)
            elif have_val < want_val:
                splits["val"].extend(group)
                have_val += len(group)
            else:
                splits["train"].extend(group)
        return splits

    # Random, stratified per class so each split has all classes.
    by_class = defaultdict(list)
    for it in items:
        by_class[it[2]].append(it)
    for cid, group in by_class.items():
        rng.shuffle(group)
        n = len(group)
        n_test = int(round(n * args.test))
        n_val = int(round(n * args.val))
        splits["test"].extend(group[:n_test])
        splits["val"].extend(group[n_test:n_test + n_val])
        splits["train"].extend(group[n_test + n_val:])
    return splits


def _force_random(args):
    import copy
    a = copy.copy(args)
    a.split_by = "random"
    return a


def write_split(splits, names, args) -> None:
    out = Path(args.out)
    for sub in ("train", "val", "test"):
        (out / "images" / sub).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sub).mkdir(parents=True, exist_ok=True)

    for sub, group in splits.items():
        for img, lbl, cid, _signer in group:
            dst_img = out / "images" / sub / img.name
            dst_lbl = out / "labels" / sub / (img.stem + ".txt")
            # image
            if args.symlink:
                _symlink(img, dst_img)
            else:
                shutil.copy2(img, dst_img)
            # label (class id remapped from folder name when label-mode=folder)
            lines = remap_label_lines(lbl, cid, args.label_mode)
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))


def _symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> int:
    args = parse_args()
    names = load_class_names()
    raw_root = Path(args.raw)
    labels_root = Path(args.labels)

    items, per_class, missing = gather(raw_root, labels_root, names)

    print("=== Dataset inventory ===")
    print(f"  classes: {names}")
    total_imgs = sum(per_class.values())
    annotated = len(items)
    for name in names:
        n = per_class.get(name, 0)
        miss = missing.get(name, 0)
        flag = "OK " if (n - miss) >= 20 else "LOW"
        print(f"  [{flag}] {name}: {n} images, {n - miss} annotated, {miss} missing labels")
    print(f"  TOTAL: {total_imgs} images, {annotated} annotated")

    if annotated == 0:
        print("\nNo annotated images found. Collect (scripts/collect_images.py) and annotate "
              "(see docs/README) first. Labels go next to images or under data/labels_src/<CLASS>/.")
        # Still (re)write data.yaml so training config exists.
        write_data_yaml(names)
        return 1

    splits = assign_splits(items, names, args)

    print("\n=== Planned split ===")
    for sub in ("train", "val", "test"):
        group = splits[sub]
        signers = sorted({g[3] for g in group})
        per = defaultdict(int)
        for g in group:
            per[names[g[2]]] += 1
        print(f"  {sub:5s}: {len(group):4d} imgs | signers={signers} | "
              f"per-class={dict(per)}")

    if args.split_by == "signer":
        tr_s = {g[3] for g in splits['train']}
        va_s = {g[3] for g in splits['val']}
        te_s = {g[3] for g in splits['test']}
        leak = (tr_s & va_s) | (tr_s & te_s)
        if leak:
            print(f"  NOTE: signer overlap between train and eval: {leak} "
                  "(happens only in single-signer fallback).")
        else:
            print("  signer-independent: train/val/test signers are disjoint ✔")

    if args.dry_run:
        print("\n[dry-run] No files written. Re-run without --dry-run to materialise.")
        return 0

    write_split(splits, names, args)
    data_yaml = write_data_yaml(names)
    print(f"\nWrote YOLO dataset under {Path(args.out)} and config {data_yaml}")
    print("Next: python scripts/train.py --data data.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
