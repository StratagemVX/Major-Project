# PRISM — YOLOv8 Webcam Motion & Approach Tracking (`Major-Project`)

A Python computer-vision prototype for real-time webcam object tracking, lateral velocity estimation, and bounding-box height approach velocity visualization using Ultralytics YOLOv8n and OpenCV.

> **Status:** Early-stage prototype. Real-time webcam tracking is implemented in `input_layer/webcam.py`; `main.py` is a PyTorch/CUDA environment check; `perception/detection.py` is currently an empty placeholder.

---

## Table of Contents

- [Overview](#overview)
- [Implemented Features & Limitations](#implemented-features--limitations)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Fixes Applied in This Audit](#fixes-applied-in-this-audit)
- [Verification](#verification)
- [Attribution](#attribution)

---

## Overview

`Major-Project` explores assistive indoor obstacle perception using YOLOv8 Nano (`input_layer/yolov8n.pt`) on a live OpenCV webcam stream (`640×480`). For each tracked object ID, `input_layer/webcam.py` computes centroid velocity (`vx`, `vy`, speed) and smoothed bounding-box height change (`v_approach`) as a visual proxy for approaching objects.

---

## Implemented Features & Limitations

### Implemented
- **Webcam YOLOv8 Tracking (`input_layer/webcam.py`):** Captures frames via `cv2.VideoCapture(0)` (`640×480`), runs `model.track(frame, persist=True)`, draws bounding boxes, centroids, motion arrows (`vx`, `vy`), lateral speed (`V:`), approach velocity (`A:` when `|v_approach| > 1`), and live `FPS`.
- **Environment Check (`main.py`):** Reports PyTorch CUDA availability and active device (`CUDA` or `CPU`).
- **Bundled Weights:** `input_layer/yolov8n.pt` is included in the repository.

### Current Limitations
- `perception/detection.py` is currently empty (0 bytes); detection/tracking lives directly in `input_layer/webcam.py`.
- Audio feedback, depth estimation, and multi-class risk scoring are **not yet implemented**.
- Requires a connected webcam (`VideoCapture(0)`) and GUI display (`cv2.imshow`) to run `input_layer/webcam.py`.

---

## Architecture

```mermaid
flowchart LR
  Cam[Webcam VideoCapture 0] --> Track[YOLOv8n model.track persist=True]
  Track --> Centroid[Centroid Velocity vx, vy]
  Track --> Height[Smoothed Height Approach Velocity]
  Centroid --> Overlay[OpenCV Frame Overlay & FPS]
  Height --> Overlay
```

---

## Project Structure

```text
Major-Project/
├── input_layer/
│   ├── webcam.py        # YOLOv8n webcam tracking, velocity & approach overlay
│   └── yolov8n.pt       # YOLOv8 Nano pretrained weights
├── perception/
│   └── detection.py     # Placeholder (currently empty)
├── main.py              # PyTorch CUDA/CPU availability check
├── requirements.txt     # ultralytics, opencv-python, torch, torchvision, numpy
└── README.md            # Project documentation
```

---

## Setup & Usage

### Prerequisites
- Python 3.10+ (verified syntax on Python 3.12.10)
- Webcam (`VideoCapture(0)`) for live tracking

### Installation
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Run
```bash
# Check PyTorch CUDA/CPU availability
python main.py

# Run live YOLOv8n webcam tracking (press 'q' to quit)
python input_layer/webcam.py
```

---

## Fixes Applied in This Audit

- **`main.py`:** Guarded `torch.cuda.get_device_name(0)` behind `torch.cuda.is_available()` so CPU-only environments do not crash.
- **`input_layer/webcam.py`:** Resolved `yolov8n.pt` relative to `__file__` (allowing execution from the repository root), added automatic `cuda`/`cpu` device selection, and exited cleanly (`SystemExit(1)`) if the webcam cannot be opened.

---

## Verification

- `python -m py_compile main.py input_layer/webcam.py` — **Passed** (exit code `0`).
- Live runtime execution of `input_layer/webcam.py` and `main.py` — **Blocked** in this environment because `ultralytics`, `cv2`, and `torch` are not installed in the global Python environment and no webcam device is attached.

---

## Attribution

- **Author:** Chethan Kumar B S (`StratagemVX`)
- **GitHub:** [https://github.com/StratagemVX](https://github.com/StratagemVX)
