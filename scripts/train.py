#!/usr/bin/env python3
"""Train the ASL hand-sign detector with Ultralytics YOLO (YOLOv8 / YOLO11).

The model predicts a bounding box around the hand AND the ASL class in one shot
(single-stage detector), which is what the live webcam demo needs.

Augmentations (brief: brightness/contrast, small rotation, scaling, cropping, blur,
background variation) are applied on-the-fly by Ultralytics and configured below.

OUTPUTS (under runs/detect/<name>/)
    weights/best.pt, weights/last.pt   model checkpoints
    results.csv, results.png           training curves
    confusion_matrix.png               val confusion matrix
    PR_curve.png, P_curve.png, R_curve.png, F1_curve.png
    args.yaml                          exact run configuration (reproducibility)

USAGE
    python scripts/train.py                          # YOLOv8n, 100 epochs, auto device
    python scripts/train.py --model yolo11s.pt --epochs 150 --imgsz 640
    python scripts/train.py --epochs 3 --model yolov8n.pt   # quick smoke test
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asl.config import REPO_ROOT  # noqa: E402
from asl.device import select_device, device_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train an Ultralytics YOLO ASL detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default=str(REPO_ROOT / "data.yaml"),
                   help="Path to YOLO data.yaml")
    p.add_argument("--model", default="yolov8n.pt",
                   help="Base weights/arch. e.g. yolov8n.pt, yolov8s.pt, yolo11n.pt, "
                        "yolo11s.pt. *n = fastest (CPU/webcam), *s = more accurate.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16,
                   help="Batch size (-1 = auto based on VRAM)")
    p.add_argument("--device", default="auto",
                   help="auto | cpu | cuda:0 | mps  (auto-detects GPU)")
    p.add_argument("--name", default="train",
                   help="Run name under runs/detect/ (default 'train' so best.pt lands "
                        "at runs/detect/train/weights/best.pt, matching the demo command)")
    p.add_argument("--patience", type=int, default=30,
                   help="Early-stopping patience (epochs without val improvement)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Resume last run")
    p.add_argument("--cache", action="store_true", help="Cache images in RAM for speed")
    return p.parse_args()


# --- Augmentation policy --------------------------------------------------------
# Tuned for a small, single-hand, webcam-style dataset. Comments map each knob to
# the brief's requested augmentations.
AUG = dict(
    hsv_h=0.015,   # hue jitter  ) brightness / contrast / colour  -> robustness to
    hsv_s=0.5,     # saturation  )   lighting + skin-tone variation
    hsv_v=0.4,     # value/brightness
    degrees=10.0,  # small rotations (±10°) — hands tilt, but not upside down
    scale=0.5,     # scaling (zoom in/out) — hand near vs far from camera
    translate=0.1, # cropping/shift — hand not always centred
    shear=2.0,     # mild shear for viewpoint variation
    perspective=0.0,
    fliplr=0.0,    # IMPORTANT: do NOT horizontal-flip — many ASL signs are
                   # handed/asymmetric (e.g. G, H), flipping corrupts the label.
    flipud=0.0,
    mosaic=1.0,    # background variation: tiles 4 images -> new backgrounds/context
    close_mosaic=10,  # disable mosaic for the last N epochs to fine-tune on real layout
    mixup=0.1,     # light mixup for extra regularisation
    erasing=0.4,   # random erasing ~ occlusion / motion-blur-like dropout
    blur=0.01,     # (applied via albumentations if installed) motion/defocus blur
)


def main() -> int:
    args = parse_args()
    device = select_device(args.device)

    try:
        from ultralytics import YOLO  # lazy: keeps --help usable without the dep
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install -r requirements.txt")
        return 1

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: data config not found: {data_path}\n"
              "Run scripts/prepare_dataset.py first (or make_synthetic_dataset.py to smoke-test).")
        return 1

    print("=== Training config ===")
    print(f"  model   : {args.model}")
    print(f"  data    : {data_path}")
    print(f"  epochs  : {args.epochs}  imgsz: {args.imgsz}  batch: {args.batch}")
    print(f"  device  : {device_summary(device)}")
    print(f"  augment : {AUG}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        resume=args.resume,
        cache=args.cache,
        plots=True,          # writes PR/confusion-matrix/results plots
        project=str(REPO_ROOT / "runs" / "detect"),
        exist_ok=True,
        **AUG,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print("\n=== Training complete ===")
    print(f"  best weights : {best}")
    print(f"  last weights : {save_dir / 'weights' / 'last.pt'}")
    print(f"  plots/metrics: {save_dir}")
    print("\nNext:")
    print(f"  python scripts/evaluate.py --weights {best}")
    print("  python webcam_demo.py --weights runs/detect/train/weights/best.pt --conf 0.4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
