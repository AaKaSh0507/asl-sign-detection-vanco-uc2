# Architecture & Pipeline

End-to-end pipeline for the ASL hand-sign detector: from webcam data collection
through annotation, training, evaluation, and the live inference demo.

## System pipeline

```mermaid
flowchart TD
    subgraph A[1. Data Collection]
        A1[Webcam capture<br/>scripts/collect_images.py] --> A2[data/raw/&lt;CLASS&gt;/*.jpg<br/>filename encodes signer tag]
    end

    subgraph B[2. Annotation]
        A2 --> B1[Draw hand bbox<br/>LabelImg / CVAT / Roboflow]
        B1 --> B2[YOLO .txt labels<br/>class_id cx cy w h]
    end

    subgraph C[3. Dataset Build]
        B2 --> C1[scripts/prepare_dataset.py]
        C1 --> C2{{split-by signer}}
        C2 --> C3[data/images/&#123;train,val,test&#125;<br/>data/labels/&#123;train,val,test&#125;]
        C1 --> C4[data.yaml<br/>auto-generated from classes.yaml]
    end

    subgraph D[4. Training]
        C3 --> D1[scripts/train.py<br/>Ultralytics YOLOv8/YOLO11]
        C4 --> D1
        D1 --> D2[augment: HSV, rotate, scale,<br/>translate, mosaic, erasing, blur]
        D2 --> D3[runs/detect/train/weights/best.pt<br/>+ last.pt, results.png]
    end

    subgraph E[5. Evaluation]
        D3 --> E1[evaluate.py]
        C3 --> E1
        E1 --> E2[mAP50 / mAP50-95 / P / R<br/>per-class + confusion_matrix.png]
        E1 --> E3[FPS / latency benchmark]
        E2 --> E4[docs/failure_analysis.md]
    end

    subgraph F[6. Live Demo]
        D3 --> F1[webcam_demo.py]
        F1 --> F2[Webcam frame] --> F3[YOLO inference]
        F3 --> F4[Majority-vote smoother<br/>last N frames]
        F4 --> F5[Draw bbox + class + conf<br/>+ FPS/latency HUD]
    end

    classDef store fill:#eef,stroke:#88a;
    class A2,B2,C3,C4,D3 store;
```

## Live-inference data flow (single frame)

```mermaid
sequenceDiagram
    participant Cam as Webcam
    participant Demo as webcam_demo.py
    participant YOLO as YOLO model (best.pt)
    participant Sm as PredictionSmoother
    participant UI as Display

    Cam->>Demo: BGR frame (mirror optional)
    Demo->>YOLO: predict(frame, conf, iou, imgsz, device)
    YOLO-->>Demo: boxes [xyxy], cls, conf
    Demo->>Demo: pick top-1 detection
    Demo->>Sm: update(class_id, conf)
    Sm-->>Demo: smoothed (class_id, avg_conf)
    Demo->>UI: draw bbox + "LETTER 87%" + FPS/latency HUD
    Note over Demo,UI: device auto-selected (CUDA > MPS > CPU)
```

## Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Detector family | Single-stage YOLO (v8/v11) | One forward pass gives box **and** class — needed for real-time webcam; strong tooling for train/val/export. |
| Default backbone | `yolov8n` (nano) | Fast on CPU/webcam; upgrade to `*s` if accuracy needed and GPU available. |
| Class set | 10 static letters (A–I, L) | All detectable from a single still frame. **J and Z excluded** — they are motion signs and can't be labelled from one image. |
| Class assignment | Folder name → class id | One class per `data/raw/<CLASS>/` folder; eliminates label-index drift between annotation tools. |
| Train/val/test split | **Signer-aware** (disjoint signers) | Measures generalisation to *new users* — the brief's robustness criterion. Random split would leak a signer's appearance into eval. |
| No horizontal flip | `fliplr=0.0` | Several ASL signs are handed/asymmetric (G, H); flipping would create wrong-label data. |
| Smoothing | Majority vote over N frames | Stable on-screen prediction; suppresses single-frame false positives ("Live demo quality"). |
| Device | Auto CUDA→MPS→CPU | Runs anywhere; demo HUD shows the active device + live FPS. |

See `docs/report.md` for the full trade-off discussion, deployment constraints,
limitations, and improvement plan.
