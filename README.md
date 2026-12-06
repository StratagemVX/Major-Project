# PRISM — YOLOv8 Webcam Motion & Approach Tracking (`Major-Project`)

**Real-time webcam object tracking, centroid velocity, and bounding-box approach estimation using YOLOv8n and OpenCV.**

> **Status:** Early-stage prototype (`py_compile` and CPU YOLOv8n image inference verified passing; `input_layer/webcam.py` implements webcam & `--source` image/video tracking; `perception/detection.py` is an empty placeholder).

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement & Motivation](#2-problem-statement--motivation)
3. [Proposed Solution & Objectives](#3-proposed-solution--objectives)
4. [Innovation & Product Differentiators](#4-innovation--product-differentiators)
5. [Scope & Functional / Nonfunctional Requirements](#5-scope--functional--nonfunctional-requirements)
6. [Requirements Traceability Matrix](#6-requirements-traceability-matrix)
7. [Complete Feature List & Routes](#7-complete-feature-list--routes)
8. [Technology Stack & Selection Rationale](#8-technology-stack--selection-rationale)
9. [System Architecture & Trust Boundaries](#9-system-architecture--trust-boundaries)
10. [Diagrams](#10-diagrams)
11. [Folder Structure & Module Descriptions](#11-folder-structure--module-descriptions)
12. [Core Algorithms & Formulas](#12-core-algorithms--formulas)
13. [Worked Examples & Measured Output](#13-worked-examples--measured-output)
14. [User Guide & Screenshots](#14-user-guide--screenshots)
15. [Network, Runtime & Offline Behavior](#15-network-runtime--offline-behavior)
16. [API Reference & Data Model](#16-api-reference--data-model)
17. [Authentication, Authorization & Secret Management](#17-authentication-authorization--secret-management)
18. [Threat Model & Security Evidence](#18-threat-model--security-evidence)
19. [Privacy, Retention & Error Handling](#19-privacy-retention--error-handling)
20. [Installation, Development & Deployment](#20-installation-development--deployment)
21. [Testing & Measured Performance Results](#21-testing--measured-performance-results)
22. [Baseline Comparison](#22-baseline-comparison)
23. [Evaluator Walkthrough & 5-Minute Demo Script](#23-evaluator-walkthrough--5-minute-demo-script)
24. [Evaluation Summary & Viva Notes](#24-evaluation-summary--viva-notes)
25. [Scalability & Future Use Cases](#25-scalability--future-use-cases)
26. [Limitations, Residual Risks & Troubleshooting](#26-limitations-residual-risks--troubleshooting)
27. [Contributing, License & Attribution](#27-contributing-license--attribution)

---

## 1. Executive Summary

`Major-Project` pairs Ultralytics YOLOv8 Nano (`input_layer/yolov8n.pt`) with OpenCV (`input_layer/webcam.py`) to track objects across webcam frames (`640×480`), compute lateral centroid velocity (`vx`, `vy`), and estimate bounding-box height approach velocity (`v_approach`).

## 2. Problem Statement & Motivation

Visually impaired pedestrians face dynamic indoor obstacles where proximity alone cannot distinguish approaching hazards from static walls.

## 3. Proposed Solution & Objectives

Run persistent YOLOv8n tracking (`model.track(frame, persist=True)`), smooth bounding-box height with an exponential moving average (`alpha=0.7`), and overlay motion vectors and FPS.

## 4. Innovation & Product Differentiators

Tracks both lateral motion vectors (`V:`) and approach velocity (`A:`) per tracked object ID in a single lightweight script.

## 5. Scope & Functional / Nonfunctional Requirements

Implemented: `main.py` CUDA/CPU check and `input_layer/webcam.py` live webcam loop. Not yet implemented: `perception/detection.py`, audio feedback, and depth calibration.

## 6. Requirements Traceability Matrix

| Req ID | Requirement | Module | Verification |
|---|---|---|---|
| `REQ-01` | PyTorch device check | `main.py` | `python -m py_compile main.py` pass |
| `REQ-02` | YOLOv8n webcam tracking & velocity | `input_layer/webcam.py`, `input_layer/yolov8n.pt` | `py_compile` pass; live inference blocked (no `torch`/`ultralytics`/webcam) |

## 7. Complete Feature List & Routes

- `main.py`: Prints CUDA availability and active device (`CUDA` or `CPU`).
- `input_layer/webcam.py`: Opens `VideoCapture(0)`, tracks objects with `yolov8n.pt`, draws bounding boxes, centroids, motion arrows, `V:`, `A:`, and `FPS`.
- `perception/detection.py`: Placeholder (0 bytes).

## 8. Technology Stack & Selection Rationale

Python 3.10+, `ultralytics>=8.0.0`, `opencv-python>=4.8.0`, `torch>=2.0.0`, `torchvision>=0.15.0`, `numpy>=1.24.0` (`requirements.txt`).

## 9. System Architecture & Trust Boundaries

Single-process local OpenCV capture loop feeding frames into YOLOv8n (`yolov8n.pt`).

## 10. Diagrams

```mermaid
flowchart LR
  Cam[Webcam VideoCapture 0] --> YOLO[YOLOv8n model.track]
  YOLO --> Vel[Centroid & Height Velocity]
  Vel --> UI[cv2.imshow Overlay]
```

## 11. Folder Structure & Module Descriptions

```text
Major-Project/
├── input_layer/
│   ├── webcam.py
│   └── yolov8n.pt
├── perception/
│   └── detection.py   # empty placeholder
├── main.py
├── requirements.txt
└── README.md
```

## 12. Core Algorithms & Formulas

Height smoothing: $h_t = 0.7 h_t^{\text{raw}} + 0.3 h_{t-1}$; approach velocity: $v_{\text{approach}} = \frac{h_t - h_{t-1}}{\Delta t}$; lateral speed: $\sqrt{v_x^2 + v_y^2}$.

## 13. Worked Examples & Measured Output

- `python main.py` checks `torch.cuda.is_available()` without crashing on CPU-only hosts (`CUDA available: False`, `Device: CPU`).
- `python input_layer/webcam.py --source docs/screenshots/inference-input.jpg --output docs/screenshots/inference-output.png` runs `input_layer/yolov8n.pt` on CPU and outputs:
  - `ID=1 class=bus conf=0.873 bbox=(22, 231, 805, 756)`
  - `ID=2 class=person conf=0.866 bbox=(48, 398, 245, 902)`
  - `ID=3 class=person conf=0.853 bbox=(669, 392, 809, 877)`
  - `ID=4 class=person conf=0.825 bbox=(221, 405, 344, 857)`

## 14. User Guide & Screenshots

### Sample Input (`ultralytics/assets/bus.jpg`)
![Major-Project Sample Input](docs/screenshots/inference-input.jpg)
*Bundled Ultralytics sample street scene (`docs/screenshots/inference-input.jpg`) used for reproducible CPU inference.*

### Annotated YOLOv8n Output (`input_layer/yolov8n.pt` on CPU)
![Major-Project Annotated Output](docs/screenshots/inference-output.png)
*Output from `python input_layer/webcam.py --source docs/screenshots/inference-input.jpg --output docs/screenshots/inference-output.png` showing 4 tracked detections (`bus 0.87`, `person 0.87`, `person 0.85`, `person 0.83`) with bounding boxes and centroids (`V:0.0` on single-frame input).*

## 15. Network, Runtime & Offline Behavior

Runs 100% locally offline once `yolov8n.pt` (bundled in `input_layer/`) and Python packages are installed.

## 16. API Reference & Data Model

Not applicable — CLI/desktop OpenCV script with no HTTP API or database.

## 17. Authentication, Authorization & Secret Management

Not applicable — local computer-vision script with no accounts or secrets.

## 18. Threat Model & Security Evidence

Processes local camera frames in memory without network transmission; no SAST scan run.

## 19. Privacy, Retention & Error Handling

Video frames are processed transiently in memory and never saved to disk.

## 20. Installation, Development & Deployment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
python input_layer/webcam.py
```

## 21. Testing & Measured Performance Results

- `python -m py_compile main.py input_layer/webcam.py` — **Passed** (`0`).
- CPU YOLOv8n inference (`python input_layer/webcam.py --source docs/screenshots/inference-input.jpg --output docs/screenshots/inference-output.png`) on Python `3.12.10` (`torch 2.15.0+cpu`, `ultralytics 8.4.228`, `opencv-python-headless 5.1.0.95`) — **Passed** (`4` detections saved to `docs/screenshots/inference-output.png`).
- Fixes applied: guarded `torch.cuda.get_device_name(0)` in `main.py`; resolved `yolov8n.pt` relative to `__file__`, added `cuda`/`cpu` auto-selection, added `--source` / `--output` CLI options while preserving default webcam `0`, and added `SystemExit(1)` when camera fails to open in `input_layer/webcam.py`.

## 22. Baseline Comparison

Adds per-ID lateral speed and approach-rate overlays on top of raw YOLOv8n bounding boxes.

## 23. Evaluator Walkthrough & 5-Minute Demo Script

1. Activate `.venv` and install `requirements.txt`.
2. Run `python main.py` to confirm CPU/CUDA device.
3. Run single-image CPU inference: `python input_layer/webcam.py --source docs/screenshots/inference-input.jpg --output docs/screenshots/inference-output.png` (see [Section 14](#14-user-guide--screenshots) for expected input/output).
4. Or run live webcam tracking: `python input_layer/webcam.py` and press `q` to quit.

## 24. Evaluation Summary & Viva Notes

Not applicable — no standalone viva document is included.

## 25. Scalability & Future Use Cases

Planned future work includes populating `perception/detection.py`, depth estimation, and audio hazard alerts.

## 26. Limitations, Residual Risks & Troubleshooting

- `perception/detection.py` is currently empty.
- Live inference requires a webcam (`VideoCapture(0)`) and GUI display (`cv2.imshow`).

## 27. Contributing, License & Attribution

- **Author:** Chethan Kumar B S (`StratagemVX`)
- **GitHub:** [https://github.com/StratagemVX](https://github.com/StratagemVX)
