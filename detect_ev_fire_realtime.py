from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
LOCAL_CACHE = ROOT / ".cache"
LOCAL_CACHE.mkdir(exist_ok=True)
MPL_CACHE = LOCAL_CACHE / "matplotlib"
YOLO_CACHE = LOCAL_CACHE / "ultralytics"
MPL_CACHE.mkdir(exist_ok=True)
YOLO_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CACHE))

from ultralytics import YOLO

try:
    import pyrealsense2 as rs
except ImportError as exc:
    raise SystemExit(
        "pyrealsense2 is not installed. Install Intel RealSense Python bindings first:\n"
        "  pip install pyrealsense2\n"
        "If pip cannot install it on your platform, install librealsense/pyrealsense2 "
        "using Intel RealSense SDK instructions."
    ) from exc


DEFAULT_WEIGHTS = ROOT / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time YOLO fire/smoke detection from an Intel RealSense camera."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to YOLO weights. Default: {DEFAULT_WEIGHTS}",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="IoU threshold for non-maximum suppression.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to use, for example '0' for CUDA GPU or 'cpu'. Default: auto.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="RealSense color stream width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="RealSense color stream height.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="RealSense color stream FPS.",
    )
    parser.add_argument(
        "--window-name",
        default="EV Fire/Smoke Detection - RealSense",
        help="OpenCV preview window name.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Run detection without opening an OpenCV preview window.",
    )
    return parser.parse_args()


def start_realsense(width: int, height: int, fps: int) -> rs.pipeline:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)
    return pipeline


def draw_status(frame: np.ndarray, fps: float, detection_count: int) -> None:
    cv2.rectangle(frame, (0, 0), (260, 72), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (40, 220, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Detections: {detection_count}",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 220, 40),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve()

    if not weights.exists():
        raise FileNotFoundError(f"Weights file does not exist: {weights}")

    model = YOLO(str(weights))
    print(f"Loaded model: {weights}")
    print(f"Model classes: {model.names}")
    print("Starting RealSense color stream.")
    if not args.no_preview:
        print("Press q or Esc in the preview window to quit.")
    else:
        print("Press Ctrl+C to quit.")

    pipeline = start_realsense(args.width, args.height, args.fps)
    last_time = time.perf_counter()
    smoothed_fps = 0.0

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            results = model.predict(
                source=frame,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )

            result = results[0]
            annotated = result.plot()
            detection_count = 0 if result.boxes is None else len(result.boxes)

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            if smoothed_fps == 0.0:
                smoothed_fps = instant_fps
            else:
                smoothed_fps = 0.9 * smoothed_fps + 0.1 * instant_fps

            if args.no_preview:
                print(f"FPS: {smoothed_fps:.1f}, detections: {detection_count}", end="\r")
                continue

            draw_status(annotated, smoothed_fps, detection_count)
            cv2.imshow(args.window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        pipeline.stop()
        if not args.no_preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
