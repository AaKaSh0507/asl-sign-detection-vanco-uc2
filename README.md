# ASL Detection — Live Hand-Sign Object Detection

**Vanco AI Solution Architect Assessment · Use Case 2 (Computer Vision).**

A complete, reproducible pipeline to **collect** a custom American Sign Language
dataset from a webcam, **annotate** it, **train** a YOLOv8/YOLO11 object detector that
draws a box around the signing hand and predicts the ASL letter, **evaluate** it
(mAP / precision / recall / per-class / confusion matrix / FPS), and run a **live
webcam demo** with stable, smoothed predictions.

> **No fabricated results.** Every code path is fully implemented. Metric numbers in
> the report are left as `TODO` until you train on your own collected data. A
> synthetic data generator is included so you can smoke-test the *entire* pipeline in
> minutes without a webcam.

## Highlights (mapped to the scoring rubric)

- **Custom data workflow** — webcam collector with auto-capture, undo, diversity
  guidance, and **per-signer filename tagging**.
- **Annotation** — YOLO-format workflow for LabelImg/CVAT/Roboflow, with a
  folder-based class-assignment trick that eliminates label-index mistakes.
- **Signer-independent split** — `prepare_dataset.py` keeps signers disjoint across
  train/val/test, so metrics reflect generalisation to new users.
- **Augmentations** — brightness/contrast, rotation, scale, crop, blur, background
  variation (mosaic); horizontal-flip deliberately **off** (ASL signs are handed).
- **Robust evaluation** — mAP50, mAP50-95, P, R, per-class, confusion matrix, and a
  real FPS/latency benchmark, exported to JSON + Markdown.
- **Stable live demo** — bounding box + class + confidence + live FPS/latency HUD,
  majority-vote smoothing, CPU/GPU auto-detect, adjustable confidence.

## Architecture (at a glance)

```mermaid
flowchart LR
    A[Webcam capture<br/>collect_images.py] --> B[Annotate hand bbox<br/>LabelImg / CVAT / Roboflow]
    B --> C[Signer-aware split<br/>prepare_dataset.py]
    C --> D[Train YOLOv8/YOLO11<br/>train.py + augmentations]
    D --> E[Evaluate<br/>evaluate.py: mAP/P/R/FPS]
    D --> F[Live webcam demo<br/>webcam_demo.py: bbox+class+conf+FPS]
    F --> G[Majority-vote smoothing<br/>stable prediction]
```

Full pipeline + sequence diagrams and design-decision rationale are in
[`docs/architecture.md`](docs/architecture.md).

## Results

Populated by `python evaluate.py` after you train on your collected data — **not
fabricated**. See `runs/eval/eval/metrics.md` and `docs/report.md`.

| Metric | Value |
|---|---|
| mAP@0.5 | _fill after training_ |
| mAP@0.5:0.95 | _fill after training_ |
| Precision / Recall | _fill after training_ |
| FPS (demo device) | _fill after training_ |

## Repository layout

```
asl-detection/
├── README.md                  ← you are here
├── LICENSE                    ← MIT
├── requirements.txt / pyproject.toml
├── .gitignore                 ← ignores datasets, weights, caches
├── data.yaml                  ← YOLO dataset config (auto-generated)
├── configs/classes.yaml       ← single source of truth for the 10 classes
├── data/raw/<CLASS>/          ← your collected images (gitignored)
├── scripts/
│   ├── collect_images.py      ← webcam dataset collection
│   ├── prepare_dataset.py     ← signer-aware train/val/test split → YOLO layout
│   ├── make_synthetic_dataset.py ← placeholder data to smoke-test the pipeline
│   └── train.py               ← Ultralytics YOLO training + augmentations
├── webcam_demo.py             ← LIVE demo (bbox + class + conf + FPS, smoothed)
├── evaluate.py                ← mAP/P/R/per-class/confusion/FPS report
├── src/asl/                   ← shared utils (config, device, smoothing)
├── tests/test_smoothing.py    ← unit test (no heavy deps)
├── docs/
│   ├── architecture.md        ← Mermaid pipeline + sequence diagrams
│   ├── report.md              ← model choice, trade-offs, limits, improvements
│   ├── annotation.md          ← annotation workflow & quality checklist
│   ├── failure_analysis.md    ← failure-mode template
│   └── checklist.md           ← every requirement → file mapping
└── assets/                    ← screenshot & log placeholders
```

## 1. Setup

Python 3.9+ recommended. A GPU is optional (the demo runs on CPU).

```bash
cd asl-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Quick sanity check (no data/training needed):

```bash
python -m pytest tests/ -q
python webcam_demo.py --help
python evaluate.py --help
```

## 2. Collect the dataset (custom, from your webcam)

Collect all classes in one session, 40 images each (brief minimum is 20):

```bash
python scripts/collect_images.py --all --target 40 --signer s1
```

Keys: `SPACE`/`c` capture · `a` auto-capture · `n` next class · `u` undo · `q` quit.

**For the strongest score, collect a second signer** (and vary lighting/background):

```bash
python scripts/collect_images.py --all --target 40 --signer s2
```

Images are saved to `data/raw/<CLASS>/` with the signer tag in the filename so the
next step can build a signer-independent split.

## 3. Annotate (YOLO bounding boxes)

See **`docs/annotation.md`** for LabelImg / CVAT / Roboflow instructions. In short:
draw one tight box around the hand per image; labels are saved as YOLO `.txt` next to
the images. Because there is one class per folder, you can annotate with a single
generic box and let the next step assign the correct letter automatically.

## 4. Build the train/val/test split

```bash
python scripts/prepare_dataset.py --val 0.2 --test 0.1            # signer-aware by default
# force a specific signer entirely into the test set (best generalisation test):
python scripts/prepare_dataset.py --holdout-signer s3
```

This reports per-class counts and missing labels, writes
`data/images/{train,val,test}` + `data/labels/{train,val,test}`, and regenerates
`data.yaml`. Add `--dry-run` to preview the split without writing files.

## 5. Train

```bash
python scripts/train.py                                  # yolov8n, 100 epochs, auto device
python scripts/train.py --model yolo11s.pt --epochs 150  # larger backbone if you have a GPU
```

Outputs land in `runs/detect/train/`: `weights/best.pt`, `weights/last.pt`,
`results.png`, `confusion_matrix.png`, PR curves, and `args.yaml`.

## 6. Evaluate

```bash
python evaluate.py --weights runs/detect/train/weights/best.pt --split test
```

Writes `runs/eval/eval/metrics.json` + `metrics.md` (mAP50, mAP50-95, precision,
recall, per-class table, FPS/latency) and `confusion_matrix.png`. Then fill in
`docs/failure_analysis.md`.

## 7. Live demo (the required command)

```bash
python webcam_demo.py --weights runs/detect/train/weights/best.pt --conf 0.4
```

Shows the live feed with a bounding box, predicted ASL class, confidence, and a
FPS/latency HUD. Keys: `q` quit · `s` screenshot (→ `assets/screenshots/`) ·
`[` / `]` lower/raise the confidence threshold live. Useful options:

```bash
python webcam_demo.py --weights runs/detect/train/weights/best.pt \
    --conf 0.4 --device auto --smooth 8 --camera 0 --record demo.mp4
```

## Smoke-test the whole pipeline without a webcam (synthetic data)

This proves the wiring (prepare → train → evaluate) end-to-end. **It is NOT real ASL
data** — delete it before collecting real data.

```bash
python scripts/make_synthetic_dataset.py --per-class 30 --signers s1 s2 s3
python scripts/prepare_dataset.py
python scripts/train.py --model yolov8n.pt --epochs 3 --imgsz 320
python evaluate.py --weights runs/detect/train/weights/best.pt --split test
```

## Classes

Default 10 classes: **A, B, C, D, E, F, G, H, I, L** (`configs/classes.yaml`).
J and Z are excluded because they are *motion* signs that cannot be labelled from a
single still frame. To change the set, edit `configs/classes.yaml` and re-run
`prepare_dataset.py`.

## Disclosure

Built on open-source **Ultralytics YOLO** with pretrained COCO weights (transfer
learning); annotation via open tools. See `docs/report.md §10`.

## Documentation

- Architecture & diagrams → `docs/architecture.md`
- Full report (trade-offs, limitations, improvement plan) → `docs/report.md`
- Annotation workflow → `docs/annotation.md`
- Requirement → file mapping → `docs/checklist.md`
- Failure-analysis template → `docs/failure_analysis.md`
