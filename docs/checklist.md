# Requirement → Implementation Checklist

Every requirement and scoring item from the Vanco brief (Use Case 2) mapped to the
file(s) that satisfy it. `✅` = implemented in code/docs; `⏳` = needs YOUR real
data/training run to populate (code path complete, output is a TODO placeholder).

## A. Required scope (brief table)

| Requirement | Min expectation | Status | Where |
|---|---|---|---|
| Number of ASL classes | ≥8 (10–12 preferred) | ✅ 10 classes (A–I, L) | `configs/classes.yaml`, `data.yaml` |
| Images per class | ≥20 (40+ preferred) | ✅ tool targets 40 | `scripts/collect_images.py` (`--target 40`) |
| Annotations | bbox in YOLO/COCO/VOC | ✅ YOLO format | `docs/annotation.md`, `scripts/prepare_dataset.py` |
| Live demo | webcam + bbox + sign + confidence + latency | ✅ | `webcam_demo.py` |

## B. Candidate task

| Task | Status | Where |
|---|---|---|
| Collect custom ASL dataset via webcam | ✅ | `scripts/collect_images.py` |
| Annotate hand region + correct label | ✅ | `docs/annotation.md`, folder-mode auto-labelling in `prepare_dataset.py` |
| Train detector (box + class) | ✅ | `scripts/train.py` |
| Demonstrate live via webcam | ✅ | `webcam_demo.py` |

## C. Modeling expectations

| Expectation | Status | Where |
|---|---|---|
| Practical detector (YOLO/Faster R-CNN/SSD/…) | ✅ YOLOv8/YOLO11, justified | `scripts/train.py`, `docs/report.md §2` |
| Augmentations: brightness/contrast | ✅ | `train.py` `AUG.hsv_*` |
| … small rotations | ✅ | `AUG.degrees` |
| … cropping | ✅ | `AUG.translate` |
| … scaling | ✅ | `AUG.scale` |
| … blur | ✅ | `AUG.blur` (+ erasing) |
| … background variation | ✅ | `AUG.mosaic` |
| Report mAP | ⏳ code ready | `evaluate.py` (`mAP50`, `mAP50_95`) |
| Report precision / recall | ⏳ code ready | `evaluate.py` |
| Confusion matrix | ⏳ code ready | `evaluate.py` → `confusion_matrix.png` |
| Per-class performance | ⏳ code ready | `evaluate.py` (`per_class`) |
| Inference FPS / latency | ⏳ code ready | `evaluate.py` (`benchmark_fps`), `webcam_demo.py` HUD |
| Deployment constraints discussion | ✅ | `docs/report.md §7` |

## D. Live demo requirements

| Requirement | Status | Where |
|---|---|---|
| Runs live (not just screenshots) | ✅ | `webcam_demo.py` |
| Draws bounding box | ✅ | `draw_box()` |
| Shows predicted class + confidence | ✅ | `draw_box()` / HUD |
| Handles different background/lighting | ✅ aug + live `[`/`]` conf | `train.py` AUG, `webcam_demo.py` |
| Exact command works | ✅ | `python webcam_demo.py --weights runs/detect/train/weights/best.pt --conf 0.4` |
| Smoothing to reduce flicker | ✅ majority vote | `src/asl/smoothing.py`, `--smooth` |
| CPU/GPU auto-detection | ✅ | `src/asl/device.py` |
| Confidence threshold option | ✅ | `--conf` (+ live `[`/`]`) |

## E. Scoring guidance (weights)

| Area | Weight | How this repo addresses it | Where |
|---|---|---|---|
| Dataset collection & diversity | 15% | Webcam collector with diversity guidance + multi-signer tagging | `collect_images.py`, `report.md §3` |
| Annotation quality | 15% | YOLO workflow + folder-based class assignment + quality checklist | `annotation.md` |
| Architecture & model design | 20% | Model justification, augmentation policy, deployment-aware design, diagrams | `report.md`, `architecture.md`, `train.py` |
| Evaluation & robustness | 20% | mAP/P/R/per-class/confusion, **signer-independent split**, failure analysis | `evaluate.py`, `prepare_dataset.py --split-by signer`, `failure_analysis.md` |
| Live demo quality | 20% | Stable smoothed webcam demo, FPS/latency HUD, live conf control | `webcam_demo.py`, `smoothing.py` |
| Code clarity & documentation | 10% | Clean package, README, `.gitignore`, requirements, unit test | `README.md`, `src/asl/`, `tests/`, `requirements.txt` |

## F. Final submission package items (root brief)

| Item | Status | Where |
|---|---|---|
| README explaining how to run | ✅ | `README.md` |
| Architecture diagram | ✅ Mermaid | `docs/architecture.md` |
| Dataset summary & annotation samples | ✅ workflow + placeholders | `annotation.md`, `assets/screenshots/` |
| Live demo setup instructions | ✅ | `README.md` "Live demo" |
| Short report: approach/results/limits/next steps | ✅ | `docs/report.md` |
| Dependency file | ✅ | `requirements.txt`, `pyproject.toml` |
| `.gitignore` for datasets/weights/caches | ✅ | `.gitignore` |
| Sample screenshots / log placeholders | ✅ | `assets/screenshots/`, `assets/logs/` |

## G. What still requires the real dataset/training (the `⏳` items)

1. Collect & annotate real frames → `data/raw/<CLASS>/` (or run the synthetic
   generator to smoke-test wiring).
2. `python scripts/prepare_dataset.py` → builds the signer-aware split + `data.yaml`.
3. `python scripts/train.py` → produces `best.pt`, curves, confusion matrix.
4. `python evaluate.py --weights runs/detect/train/weights/best.pt` → fills the
   metric TODOs in `report.md` and `failure_analysis.md`.
5. Capture demo screenshots (press `s` in the demo) into `assets/screenshots/`.
