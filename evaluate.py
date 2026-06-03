#!/usr/bin/env python3
"""Evaluate the trained ASL detector and report the metrics the brief asks for.

Reports:
  * mAP@0.5 and mAP@0.5:0.95 (overall)
  * precision & recall (overall)
  * per-class precision / recall / mAP50 / mAP50-95
  * confusion matrix (saved as PNG by Ultralytics + printed summary)
  * inference FPS / latency (measured on the eval split, warm-up excluded)

Writes a JSON + Markdown summary to runs/eval/<name>/ and copies the confusion
matrix / PR curves there too, so the report is self-contained.

USAGE
    python evaluate.py --weights runs/detect/train/weights/best.pt
    python evaluate.py --weights runs/detect/train/weights/best.pt --split test --device cpu
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from asl.config import REPO_ROOT  # noqa: E402
from asl.device import select_device, device_summary  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate an ASL YOLO detector (mAP/P/R/per-class/confusion/FPS).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights", required=True, help="Path to best.pt")
    p.add_argument("--data", default=str(REPO_ROOT / "data.yaml"), help="YOLO data.yaml")
    p.add_argument("--split", choices=["val", "test"], default="test",
                   help="Which split to evaluate (test = signer-independent if you "
                        "used --holdout-signer when preparing data)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001,
                   help="Low conf for mAP integration (standard for evaluation)")
    p.add_argument("--iou", type=float, default=0.6, help="NMS IoU for val")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda:0 | mps")
    p.add_argument("--name", default="eval", help="Output run name under runs/eval/")
    p.add_argument("--fps-frames", type=int, default=100,
                   help="Number of single-image inferences to time for FPS")
    return p.parse_args()


def benchmark_fps(model, data_yaml: Path, split: str, device: str, imgsz: int, n: int, cv2):
    """Measure per-image inference latency/FPS on real eval images (batch=1)."""
    import yaml
    cfg = yaml.safe_load(open(data_yaml))
    root = (data_yaml.parent / cfg.get("path", ".")).resolve()
    img_dir = root / cfg[split]
    imgs = []
    if img_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            imgs.extend(sorted(img_dir.glob(ext)))
    if not imgs:
        print(f"[fps] no images found in {img_dir}; skipping FPS benchmark.")
        return None

    sample = imgs[: min(n, len(imgs))]
    # warm-up
    for p in sample[: min(3, len(sample))]:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    times = []
    for p in sample:
        t0 = time.time()
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
        times.append((time.time() - t0) * 1000.0)
    times.sort()
    mean_ms = sum(times) / len(times)
    p50 = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95) - 1]
    return {
        "frames_timed": len(times),
        "latency_ms_mean": round(mean_ms, 2),
        "latency_ms_p50": round(p50, 2),
        "latency_ms_p95": round(p95, 2),
        "fps_mean": round(1000.0 / mean_ms, 2),
    }


def main() -> int:
    args = parse_args()
    device = select_device(args.device)

    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as e:
        print(f"ERROR: missing dependency ({e}). Run: pip install -r requirements.txt")
        return 1

    weights, data_yaml = Path(args.weights), Path(args.data)
    if not weights.exists():
        print(f"ERROR: weights not found: {weights}")
        return 1
    if not data_yaml.exists():
        print(f"ERROR: data.yaml not found: {data_yaml}")
        return 1

    out_dir = REPO_ROOT / "runs" / "eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Evaluating {weights} on split='{args.split}' ({device_summary(device)})")
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        plots=True,                       # writes confusion_matrix.png + PR curves
        project=str(REPO_ROOT / "runs" / "eval"),
        name=args.name,
        exist_ok=True,
    )

    names = model.names
    # Overall metrics
    summary = {
        "weights": str(weights),
        "split": args.split,
        "device": device_summary(device),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision_mean": round(float(metrics.box.mp), 4),
        "recall_mean": round(float(metrics.box.mr), 4),
        "per_class": {},
    }

    # Per-class metrics
    try:
        for i, c in enumerate(metrics.box.ap_class_index):
            cname = names.get(int(c), str(c)) if isinstance(names, dict) else names[int(c)]
            summary["per_class"][cname] = {
                "precision": round(float(metrics.box.p[i]), 4),
                "recall": round(float(metrics.box.r[i]), 4),
                "mAP50": round(float(metrics.box.ap50[i]), 4),
                "mAP50_95": round(float(metrics.box.ap[i]), 4),
            }
    except Exception as e:  # pragma: no cover - depends on ultralytics version
        print(f"[warn] per-class extraction failed: {e}")

    # FPS / latency
    fps = benchmark_fps(model, data_yaml, args.split, device, args.imgsz, args.fps_frames, cv2)
    summary["inference"] = fps

    # Persist JSON
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    # Persist Markdown
    md = _to_markdown(summary)
    (out_dir / "metrics.md").write_text(md)

    print("\n" + md)
    print(f"\nSaved metrics.json, metrics.md, confusion_matrix.png, PR curves -> {out_dir}")
    print("Ultralytics also wrote val_batch*.jpg prediction previews there.")
    return 0


def _to_markdown(s: dict) -> str:
    lines = [
        f"# ASL Detector Evaluation ({s['split']} split)",
        "",
        f"- Weights: `{s['weights']}`",
        f"- Device: {s['device']}",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| mAP@0.5 | {s['mAP50']} |",
        f"| mAP@0.5:0.95 | {s['mAP50_95']} |",
        f"| Precision (mean) | {s['precision_mean']} |",
        f"| Recall (mean) | {s['recall_mean']} |",
    ]
    if s.get("inference"):
        f = s["inference"]
        lines += [
            f"| Latency mean (ms) | {f['latency_ms_mean']} |",
            f"| Latency p95 (ms) | {f['latency_ms_p95']} |",
            f"| FPS (mean) | {f['fps_mean']} |",
        ]
    lines += ["", "## Per-class", "",
              "| Class | Precision | Recall | mAP50 | mAP50-95 |",
              "|---|---|---|---|---|"]
    for cname, m in s.get("per_class", {}).items():
        lines.append(f"| {cname} | {m['precision']} | {m['recall']} | {m['mAP50']} | {m['mAP50_95']} |")
    lines += ["", "Confusion matrix: see `confusion_matrix.png` in this folder.",
              "Use `docs/failure_analysis.md` to interpret the low-scoring classes."]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
