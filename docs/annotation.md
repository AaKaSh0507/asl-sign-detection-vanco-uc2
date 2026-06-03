# Annotation Workflow (YOLO format)

This project detects a **bounding box around the signing hand** and classifies it as
one of the ASL letters in `configs/classes.yaml`. Annotations are stored in **YOLO txt
format** (the native format for Ultralytics YOLOv8/YOLO11).

## YOLO label format

For each image `A_s1_20260603_101501_123.jpg` there is a sibling text file
`A_s1_20260603_101501_123.txt`. Each line is one box:

```
<class_id> <x_center> <y_center> <width> <height>
```

All four geometry values are **normalised to [0, 1]** (divide pixel coords by image
width/height). `class_id` is the 0-based index into `configs/classes.yaml`
(`A=0, B=1, …, L=9`). Most ASL frames contain exactly one hand, so most files have a
single line.

> **Class-from-folder shortcut.** Because we store one class per folder
> (`data/raw/A/`, `data/raw/B/`, …), you can annotate with a *single* generic class
> in your tool (e.g. "hand") and let `prepare_dataset.py --label-mode folder`
> (the default) overwrite the class id from the folder name. This removes a whole
> category of labelling mistakes. Use `--label-mode file` only if you annotate
> several different signs in one image.

## Option A — LabelImg (simple, local, free)

```bash
pip install labelImg
labelImg data/raw/A            # open one class folder at a time
```

1. In LabelImg, click **"PascalVOC"** until it switches to **"YOLO"**.
2. View → **Auto Save mode** (so each box is written immediately).
3. Draw one tight box around the hand (knuckles to fingertips, include the thumb).
   Press **W** to start a box, drag, then type/confirm the label.
4. Move to the next image with **D**; previous with **A**.

LabelImg writes a `classes.txt` and one `.txt` per image **next to the images** —
exactly what `prepare_dataset.py` expects. To pre-seed the class list for LabelImg:

```bash
python - <<'PY'
import yaml, pathlib
names = yaml.safe_load(open("configs/classes.yaml"))["names"]
pathlib.Path("data/raw/classes.txt").write_text("\n".join(names) + "\n")
print("wrote data/raw/classes.txt for LabelImg")
PY
```

## Option B — CVAT (better for multiple signers / teams)

1. Create a project, add the 10 labels from `configs/classes.yaml`.
2. Upload images per class (or all together).
3. Draw rectangles around the hand, assign the label.
4. Export → **"YOLO 1.1"**. Place exported `obj_train_data/*.txt` either next to
   the images or under `data/labels_src/<CLASS>/` (both are auto-detected).

## Option C — Roboflow (fastest, includes hosted augmentation)

1. Create a project (Object Detection), upload images by class.
2. Annotate with the rectangle tool; one box per hand.
3. Generate a version and **Export → YOLOv8** (download "zip to your computer").
4. Copy the exported `train/labels/*.txt` next to the matching images, or under
   `data/labels_src/<CLASS>/`. Skip Roboflow's split — we do a **signer-aware**
   split in `prepare_dataset.py` which Roboflow's random split cannot do.

## Annotation quality checklist (drives the 15% "annotation quality" score)

- One tight box per visible hand; include thumb and all fingers, exclude wrist/arm.
- Consistent tightness across images (don't pad some boxes and crop others).
- Correct letter for every image (folder-mode makes this automatic).
- No empty label files for images that DO contain a hand.
- Re-check ambiguous pairs (e.g. **A vs E**, **D vs G/H**) — these confuse the model
  most, so clean labels here matter.

After annotating, validate and build the split:

```bash
python scripts/prepare_dataset.py --val 0.2 --test 0.1   # reports missing labels
```
