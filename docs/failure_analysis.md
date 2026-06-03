# Failure Analysis Template

Fill this in after running `python evaluate.py` and capturing 3–5 live-demo
screenshots under varied conditions. The goal (per the "Evaluation and robustness",
20%) is to show you understand *where and why* the model fails, not just the headline
mAP. Replace every `<…>` and `TODO` with real observations.

## 1. Headline metrics (from `runs/eval/eval/metrics.md`)

| Metric | Value |
|---|---|
| mAP@0.5 | `<TODO>` |
| mAP@0.5:0.95 | `<TODO>` |
| Precision (mean) | `<TODO>` |
| Recall (mean) | `<TODO>` |
| FPS (mean) / latency p95 | `<TODO>` |
| Eval split | test (signer-independent: `<yes/no>`) |

## 2. Per-class weak spots

List the 3 worst classes by mAP50 and the confusions you see in
`confusion_matrix.png`.

| Class | mAP50 | Most confused with | Likely reason |
|---|---|---|---|
| `<e.g. E>` | `<TODO>` | `<e.g. A>` | Similar closed-fist shape |
| `<TODO>` | `<TODO>` | `<TODO>` | `<TODO>` |
| `<TODO>` | `<TODO>` | `<TODO>` | `<TODO>` |

## 3. Failure modes (run the live demo under each condition and note behaviour)

| Condition | What you tested | Observed behaviour | Mitigation |
|---|---|---|---|
| **Lighting** | Dim room / strong backlight / warm lamp | `<e.g. confidence drops below 0.4 in backlight>` | More low-light training images; HSV-value aug already on |
| **Background** | Cluttered desk / busy wall / another person behind | `<e.g. false boxes on skin-coloured objects>` | Add hard-negative backgrounds; raise --conf |
| **Signer variation** | A signer NOT in the training set; left vs right hand | `<e.g. recall drops for signer s4>` | Collect ≥2 signers; signer-independent split already enforced |
| **Similar signs** | A/E, D/G/H, M/N-style confusions | `<TODO>` | Add more examples of the confused pair; cleaner boxes |
| **Motion blur** | Move hand quickly while signing | `<e.g. box jitters, label flickers>` | Smoothing window (--smooth) helps; add `erasing`/blur aug |
| **Distance / scale** | Hand very close / far from camera | `<TODO>` | `scale` aug already on; collect near+far frames |

## 4. Latency / deployment notes

- Device used for the demo: `<CPU / GPU model>`
- Measured FPS in the live demo HUD: `<TODO>`
- Model size on disk (`best.pt`): `<TODO> MB`
- Is real-time (>15 FPS) achieved on the target device? `<yes/no>` — if not, switch
  to a smaller backbone (`yolov8n`) or export to ONNX/TensorRT (see report).

## 5. Top 3 fixes to try next

1. `<TODO — e.g. collect 40+ frames for the 3 worst classes from a 2nd signer>`
2. `<TODO — e.g. add 50 hard-negative background-only images>`
3. `<TODO — e.g. bump from yolov8n to yolov8s and re-measure FPS>`
