# ASL Detection — Technical Report

**Use Case 2 (Vanco AI Solution Architect Assessment): American Sign Language
Detection — computer-vision object detection with custom data collection,
annotation, training, and a live webcam demo.**

> Numbers for mAP/precision/recall/FPS are intentionally left as `TODO` until the
> model is trained on **your real collected data**. The code paths that produce them
> are fully implemented (`evaluate.py`); no results are fabricated.

## 1. Problem framing

Detect the signing hand in a webcam frame (bounding box) **and** classify the ASL
letter, in real time. This is object detection, not whole-image classification,
because the reviewer can sign anywhere in the frame against arbitrary backgrounds and
we must localise the hand to be robust to clutter and to display a box live.

## 2. Model choice and trade-offs

**Chosen:** Ultralytics **YOLOv8/YOLO11**, single-stage detector, `yolov8n` default.

| Candidate | Pros | Cons | Verdict |
|---|---|---|---|
| **YOLOv8/YOLO11 (nano)** | Real-time on CPU; one-pass box+class; mature train/val/export; tiny weights (~6 MB) | Slightly lower peak accuracy than 2-stage | **Selected** — best fit for a live webcam demo |
| Faster R-CNN | High accuracy | Two-stage, slow; hard to hit real-time on CPU | Rejected for live demo |
| SSD / EfficientDet | Decent speed | Weaker tooling; fiddlier training on tiny custom sets | Rejected |
| Classifier + hand detector (e.g. MediaPipe + CNN) | Very fast | Two models to maintain; brief explicitly asks for *detection* with boxes | Rejected |

Backbone size is a **speed/accuracy dial**: start at `yolov8n` for webcam latency; if
mAP is insufficient and a GPU is available, switch to `yolov8s`/`yolo11s` with one CLI
flag and re-measure FPS.

## 3. Data collection and annotation

- **Custom data** captured with `scripts/collect_images.py` into
  `data/raw/<CLASS>/`. Target **40+ images/class** (brief minimum is 20). The tool
  has auto-capture, an undo key, and a per-class progress HUD.
- **Diversity** is built into the workflow (the 15% "dataset diversity" score):
  vary lighting, background, hand position/scale, and — critically — **collect ≥2
  signers**. The signer tag is embedded in every filename
  (`A_s1_…`, `A_s2_…`) so the split can keep signers disjoint.
- **Annotation** in YOLO format via LabelImg/CVAT/Roboflow (`docs/annotation.md`).
  One tight box per hand. Because we store one class per folder, the class id is
  assigned from the folder name (`--label-mode folder`), removing label-index
  mistakes — this directly supports the 15% "annotation quality" score.

## 4. Augmentations (and why each one)

Configured in `scripts/train.py` (`AUG` dict):

| Augmentation | Setting | Maps to brief item | Rationale |
|---|---|---|---|
| HSV h/s/v | 0.015 / 0.5 / 0.4 | brightness/contrast | Lighting + skin-tone robustness |
| `degrees` | ±10° | small rotation | Hands tilt naturally |
| `scale` | 0.5 | scaling | Hand near vs far from camera |
| `translate` | 0.1 | cropping/shift | Hand not always centred |
| `mosaic` | 1.0 (off last 10 epochs) | background variation | New backgrounds/contexts |
| `erasing` | 0.4 | (occlusion/blur-like) | Partial occlusion, motion-blur dropout |
| `mixup` | 0.1 | regularisation | Reduces overfit on a small set |
| `fliplr` | **0.0 (disabled)** | — | ASL signs are handed; flipping mislabels |

`blur` is applied via Albumentations when installed (Ultralytics auto-detects it).

## 5. Validation / evaluation design

- **Signer-independent split** (`prepare_dataset.py --split-by signer`, optionally
  `--holdout-signer s3`): val/test signers are **unseen** in training, so reported
  metrics reflect generalisation to new users — not memorisation. This is the single
  most important design choice for the 20% "Evaluation and robustness" score.
- `evaluate.py` reports **mAP@0.5, mAP@0.5:0.95, precision, recall, per-class
  metrics, a confusion matrix, and measured FPS/latency** (mean/p50/p95) on real eval
  images, and writes `metrics.json` + `metrics.md`.
- **Failure analysis** is templated in `docs/failure_analysis.md`: lighting,
  background, signer variation, similar signs (A/E, D/G/H), motion blur, scale.

### Results (fill after training)

| Metric | Value |
|---|---|
| mAP@0.5 | `TODO` |
| mAP@0.5:0.95 | `TODO` |
| Precision / Recall | `TODO` / `TODO` |
| FPS (demo device) | `TODO` |
| Worst classes | `TODO` |

## 6. Live demo design (stability)

`webcam_demo.py` draws the box, class, and confidence, and shows live FPS/latency and
the active device. A **majority-vote smoother** (`PredictionSmoother`, N≈8 frames)
keeps the displayed letter steady and rejects single-frame false positives — what
reviewers grade as "stable predictions". Confidence threshold is adjustable live
(`[`/`]`) so the candidate can demonstrate the precision/recall trade-off on demand.

## 7. Deployment constraints

- **CPU vs GPU:** `yolov8n` runs in real time on CPU for a single hand; the demo
  auto-selects CUDA → MPS → CPU and prints the device + FPS. For GPU-less laptops,
  keep nano + `imgsz=640` (or 480 for more FPS).
- **Webcam latency:** dominated by inference; mitigations are smaller backbone,
  smaller `imgsz`, and (for production) ONNX/TensorRT export
  (`yolo export model=best.pt format=onnx`).
- **Model size:** `best.pt` ≈ 6 MB (nano) — trivially shippable/embeddable.
- **Robustness to new users:** addressed by multi-signer collection + signer-aware
  eval; the live reviewer test (different background/lighting) is exactly what the
  augmentations target.

## 8. Limitations

1. Static letters only — **J and Z (motion signs) are out of scope** for single-frame
   detection; they would need a temporal model (e.g. frames + LSTM/3D-CNN).
2. Small custom dataset → risk of overfitting to the collected signers/rooms;
   mitigated but not eliminated by augmentation and signer-aware splits.
3. Visually similar letters (A/E, D/G/H) are the dominant error source.
4. Single-hand assumption by default (`--max-det 1`); two-handed signs need a higher
   `--max-det`.

## 9. Improvement plan

1. **More signers & environments** — biggest expected mAP gain on the held-out split.
2. **Hard-negative backgrounds** (hands-absent frames) to cut false positives.
3. **Bigger backbone on GPU** (`yolov8s`/`yolo11s`) once data is sufficient.
4. **Temporal model** to add J/Z and to use motion for the static letters too.
5. **Active learning** — feed the demo's low-confidence frames back into labelling.
6. **Export + quantise** (ONNX/TensorRT/INT8) for edge deployment and higher FPS.

## 10. Disclosure (per brief)

This solution uses the open-source **Ultralytics YOLO** library and **pretrained
COCO weights** (`yolov8n.pt`) as the training starting point (transfer learning).
Annotation uses open tools (LabelImg/CVAT/Roboflow). AI assistance was used to
scaffold and document the repository; all design decisions are explained above and
the candidate is expected to be able to defend them in the architecture review.
