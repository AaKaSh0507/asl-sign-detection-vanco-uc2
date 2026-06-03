#!/usr/bin/env python3
"""Webcam image-collection tool for building the custom ASL dataset.

Captures still frames from a webcam and saves them under data/raw/<CLASS>/.
Designed to make it easy to hit (and exceed) the brief's requirement of
>= 20 images/class (40+ preferred) with diversity baked into the workflow.

USAGE
-----
Interactive, one class per run:
    python scripts/collect_images.py --label A --target 40

Cycle through all classes in configs/classes.yaml in one session:
    python scripts/collect_images.py --all --target 40

KEYS (while the preview window is focused)
    SPACE / c : capture the current frame
    a         : toggle AUTO-capture (saves ~1 frame every --interval seconds)
    n         : skip to the next class (only in --all mode)
    u         : undo / delete the last saved image for this class
    q / ESC   : quit

DIVERSITY TIPS (these drive the "dataset diversity" score, 15%):
  * Move your hand around the frame (corners, near, far).
  * Vary lighting: window light, lamp, overhead, slightly dim.
  * Vary background: plain wall, cluttered desk, different rooms.
  * If possible, collect from MORE THAN ONE signer (left & right hands too).
  * Use --signer to tag who/which session it is; it is embedded in the filename
    so you can later build a signer-independent train/val/test split.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Make the local `asl` package importable when run as `python scripts/...`.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asl.config import REPO_ROOT, load_class_names  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Capture webcam images for the ASL dataset into data/raw/<CLASS>/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--label", type=str, help="Single class to collect, e.g. A")
    g.add_argument("--all", action="store_true", help="Cycle through all classes")
    p.add_argument("--target", type=int, default=40,
                   help="Images to collect per class (brief: min 20, 40+ preferred)")
    p.add_argument("--camera", type=int, default=0, help="Webcam device index")
    p.add_argument("--width", type=int, default=1280, help="Capture width")
    p.add_argument("--height", type=int, default=720, help="Capture height")
    p.add_argument("--interval", type=float, default=0.5,
                   help="Seconds between frames in AUTO-capture mode")
    p.add_argument("--signer", type=str, default="s1",
                   help="Signer/session tag embedded in filenames for signer-aware splits")
    p.add_argument("--out", type=str, default=str(REPO_ROOT / "data" / "raw"),
                   help="Output root; images go to <out>/<CLASS>/")
    p.add_argument("--mirror", action="store_true",
                   help="Mirror the preview (selfie view); saved image is NOT mirrored")
    return p.parse_args()


def count_existing(class_dir: Path) -> int:
    if not class_dir.exists():
        return 0
    exts = {".jpg", ".jpeg", ".png"}
    return sum(1 for f in class_dir.iterdir() if f.suffix.lower() in exts)


def collect_one_class(cap, label: str, args, cv2) -> str:
    """Collect frames for a single class. Returns 'next', 'quit', or 'done'."""
    class_dir = Path(args.out) / label
    class_dir.mkdir(parents=True, exist_ok=True)

    saved = count_existing(class_dir)
    last_saved_path = None
    auto = False
    last_auto_time = 0.0

    print(f"\n=== Collecting class '{label}' -> {class_dir} ===")
    print(f"    already have {saved} image(s); target {args.target}")
    print("    SPACE/c=capture  a=auto  n=next  u=undo  q=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[collect] Failed to read from webcam. Is the camera in use?")
            return "quit"

        raw = frame.copy()  # the un-annotated frame we actually save
        view = frame if not args.mirror else cv2.flip(frame, 1)

        # Auto-capture pacing
        now = time.time()
        if auto and (now - last_auto_time) >= args.interval and saved < args.target:
            last_saved_path = _save(raw, class_dir, label, args.signer, cv2)
            saved += 1
            last_auto_time = now

        # HUD overlay
        bar = f"{label}  {saved}/{args.target}  {'AUTO' if auto else 'manual'}  signer={args.signer}"
        _hud(view, bar, cv2, done=saved >= args.target)
        cv2.imshow("ASL collector", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return "quit"
        if key == ord("n"):
            return "next"
        if key in (ord(" "), ord("c")):
            if saved < args.target or True:  # allow over-collecting beyond target
                last_saved_path = _save(raw, class_dir, label, args.signer, cv2)
                saved += 1
        if key == ord("a"):
            auto = not auto
            last_auto_time = 0.0
        if key == ord("u") and last_saved_path and Path(last_saved_path).exists():
            Path(last_saved_path).unlink()
            saved = max(0, saved - 1)
            print(f"[collect] removed {last_saved_path}")
            last_saved_path = None

        if saved >= args.target and not auto:
            # Reached target; keep window open so user can add more or press n/q.
            pass

    return "done"


def _save(frame, class_dir: Path, label: str, signer: str, cv2) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    fname = f"{label}_{signer}_{ts}.jpg"
    path = class_dir / fname
    cv2.imwrite(str(path), frame)
    print(f"[collect] saved {path.name}")
    return str(path)


def _hud(view, text: str, cv2, done: bool) -> None:
    h, w = view.shape[:2]
    color = (0, 200, 0) if done else (0, 165, 255)
    cv2.rectangle(view, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(view, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if done:
        cv2.putText(view, "TARGET REACHED - press n/q or keep adding",
                    (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)


def main() -> int:
    args = parse_args()

    try:
        import cv2  # lazy import so --help works without opencv installed
    except ImportError:
        print("ERROR: opencv-python is required. Install with: pip install -r requirements.txt")
        return 1

    if args.all:
        labels = load_class_names()
    elif args.label:
        labels = [args.label]
    else:
        print("Specify --label <CLASS> or --all. See --help.")
        return 2

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print(f"ERROR: could not open camera index {args.camera}.")
        return 1

    try:
        for label in labels:
            result = collect_one_class(cap, label, args, cv2)
            if result == "quit":
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Summary
    print("\n=== Collection summary ===")
    for label in labels:
        n = count_existing(Path(args.out) / label)
        flag = "OK " if n >= 20 else "LOW"
        print(f"  [{flag}] {label}: {n} images")
    print("Next: annotate with LabelImg (see docs), then run scripts/prepare_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
