#!/usr/bin/env python3
"""Generate a SYNTHETIC placeholder dataset so the full pipeline can be smoke-tested
end-to-end WITHOUT a webcam or real annotations.

⚠️  THIS IS NOT REAL ASL DATA. Each class is rendered as a distinct coloured shape
    with a perfect bounding box. Use it ONLY to verify that prepare -> train ->
    evaluate -> demo wiring works. Replace with real collected data before any
    real evaluation or the live assessment (see README "Collect real data").

It writes images + YOLO labels straight into data/raw/<CLASS>/ (label .txt next to
each image) so the normal prepare_dataset.py flow then applies unchanged.

USAGE
    python scripts/make_synthetic_dataset.py --per-class 30 --signers s1 s2 s3
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asl.config import REPO_ROOT, load_class_names  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create a synthetic placeholder ASL dataset for smoke testing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--per-class", type=int, default=30, help="Images per class")
    p.add_argument("--signers", nargs="+", default=["s1", "s2", "s3"],
                   help="Signer tags to spread images across (enables signer split)")
    p.add_argument("--out", default=str(REPO_ROOT / "data" / "raw"))
    p.add_argument("--img", type=int, default=320, help="Square image size in px")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("ERROR: needs opencv-python + numpy. pip install -r requirements.txt")
        return 1

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    names = load_class_names()
    S = args.img

    # A distinct base colour (BGR) per class index, evenly spaced on the hue wheel.
    def color_for(i: int):
        hue = int(180 * i / max(1, len(names)))
        hsv = np.uint8([[[hue, 200, 230]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        return int(bgr[0]), int(bgr[1]), int(bgr[2])

    total = 0
    for cid, name in enumerate(names):
        cdir = Path(args.out) / name
        cdir.mkdir(parents=True, exist_ok=True)
        col = color_for(cid)
        for k in range(args.per_class):
            signer = args.signers[k % len(args.signers)]
            # noisy textured background (varies "background")
            img = (np.random.randint(0, 60, (S, S, 3))).astype("uint8")
            # random hand-ish blob: a filled rounded rectangle of the class colour
            bw = rng.randint(S // 4, S // 2)
            bh = rng.randint(S // 4, S // 2)
            cx = rng.randint(bw // 2 + 5, S - bw // 2 - 5)
            cy = rng.randint(bh // 2 + 5, S - bh // 2 - 5)
            x1, y1 = cx - bw // 2, cy - bh // 2
            x2, y2 = cx + bw // 2, cy + bh // 2
            cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
            # add the letter so classes are visually separable too
            cv2.putText(img, name, (cx - 12, cy + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            # brightness jitter (simulates lighting variation)
            img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.7, 1.3), beta=rng.randint(-20, 20))

            stem = f"{name}_{signer}_{k:03d}"
            cv2.imwrite(str(cdir / f"{stem}.jpg"), img)
            # YOLO label (normalized cx,cy,w,h), class id = folder index
            txt = f"{cid} {cx / S:.6f} {cy / S:.6f} {bw / S:.6f} {bh / S:.6f}\n"
            (cdir / f"{stem}.txt").write_text(txt)
            total += 1
        print(f"  {name}: {args.per_class} synthetic images")

    print(f"\nWrote {total} SYNTHETIC images to {args.out} (signers={args.signers}).")
    print("Smoke-test: python scripts/prepare_dataset.py  &&  "
          "python scripts/train.py --epochs 3 --model yolov8n.pt")
    print("⚠️  Delete data/raw/* and collect REAL data before the assessment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
