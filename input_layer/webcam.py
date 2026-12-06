import argparse
from pathlib import Path
import time
import math
import cv2
import torch
from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parent / "yolov8n.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def annotate_frame(
    model: YOLO,
    frame,
    previous_positions: dict,
    previous_heights: dict,
    height_smooth: dict,
    prev_time: float,
):
    """Run YOLOv8 tracking on a single frame and draw bounding boxes, velocities, and FPS."""
    annotated_frame = frame.copy()
    results = model.track(frame, persist=True, verbose=False)
    detections = []

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy
        ids = results[0].boxes.id
        classes = results[0].boxes.cls
        confs = results[0].boxes.conf

        for box, obj_id, cls_id, conf in zip(boxes, ids, classes, confs):
            obj_id = int(obj_id)
            x1, y1, x2, y2 = map(int, box)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            height = y2 - y1

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(annotated_frame, (cx, cy), 5, (0, 0, 255), -1)

            current_time = time.time()
            if obj_id in previous_positions:
                px, py, pt = previous_positions[obj_id]
                dt = max(current_time - pt, 1e-5)
                vx = (cx - px) / dt
                vy = (cy - py) / dt
            else:
                vx, vy = 0.0, 0.0
            previous_positions[obj_id] = (cx, cy, current_time)
            speed = math.sqrt(vx**2 + vy**2)

            alpha = 0.7
            if obj_id in height_smooth:
                height_smooth[obj_id] = alpha * height_smooth[obj_id] + (1 - alpha) * height
            else:
                height_smooth[obj_id] = float(height)
            smooth_height = height_smooth[obj_id]

            if obj_id in previous_heights:
                ph, pt = previous_heights[obj_id]
                dt = max(current_time - pt, 1e-5)
                v_approach = (smooth_height - ph) / dt
            else:
                v_approach = 0.0
            previous_heights[obj_id] = (smooth_height, current_time)

            scale = 0.1
            end_x = int(cx + vx * scale)
            end_y = int(cy + vy * scale)
            cv2.arrowedLine(annotated_frame, (cx, cy), (end_x, end_y), (255, 0, 0), 2)

            label = model.names.get(int(cls_id), str(int(cls_id)))
            cv2.putText(
                annotated_frame,
                f"ID {obj_id} {label} {float(conf):.2f}",
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                annotated_frame,
                f"V:{speed:.1f}",
                (cx + 10, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                2,
            )
            if abs(v_approach) > 1:
                cv2.putText(
                    annotated_frame,
                    f"A:{v_approach:.1f}",
                    (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                )

            detections.append((obj_id, label, float(conf), (x1, y1, x2, y2)))

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 and (curr_time - prev_time) > 0 else 0
    cv2.putText(
        annotated_frame,
        f"FPS:{int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    return annotated_frame, curr_time, detections


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8n motion & approach tracking")
    parser.add_argument("--source", default="0", help="Webcam index (default: 0) or path to image/video")
    parser.add_argument("--output", default="", help="Optional output image path for single-image inference")
    args = parser.parse_args()

    model = YOLO(str(MODEL_PATH))
    model.to(DEVICE)

    previous_positions = {}
    previous_heights = {}
    height_smooth = {}
    prev_time = 0.0

    # Single-image inference path (preserves webcam default when --source=0)
    if args.source != "0" and Path(args.source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(args.source)
        if frame is None:
            print(f"Could not read image: {args.source}")
            raise SystemExit(1)
        annotated, _, detections = annotate_frame(
            model, frame, previous_positions, previous_heights, height_smooth, prev_time
        )
        print(f"Device: {DEVICE} | Model: {MODEL_PATH.name} | Detections: {len(detections)}")
        for obj_id, label, conf, bbox in detections:
            print(f"  ID={obj_id} class={label} conf={conf:.3f} bbox={bbox}")
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), annotated)
            print(f"Saved annotated output to {out_path}")
        else:
            cv2.imshow("YOLO Motion Tracking", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if args.source == "0":
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Camera or video source cannot be opened")
        cap.release()
        raise SystemExit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated_frame, prev_time, _ = annotate_frame(
            model, frame, previous_positions, previous_heights, height_smooth, prev_time
        )
        cv2.imshow("YOLO Motion Tracking", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
