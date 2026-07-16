#!/usr/bin/env python3
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run real-time fire/smoke detection from an Intel RealSense color stream."
    )
    parser.add_argument("--model", default="weights/best.pt", help="Path to YOLOv8 weights.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", default=None, help="YOLO device, for example cpu or 0.")
    parser.add_argument("--width", type=int, default=640, help="Color stream width.")
    parser.add_argument("--height", type=int, default=480, help="Color stream height.")
    parser.add_argument("--fps", type=int, default=30, help="Color stream FPS.")
    parser.add_argument("--window-name", default="RealSense Fire/Smoke Detection")
    return parser.parse_args()


def start_realsense(width, height, fps):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline.start(config)
    return pipeline


def draw_fps(frame, fps):
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (40, 220, 40),
        2,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()
    model_path = Path(args.model)
    model = YOLO(str(model_path))

    print(f"Loaded model: {model_path}")
    print(f"Classes: {model.names}")
    print("Press q or Esc to quit.")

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
                device=args.device,
                classes=[0, 2],
                verbose=False,
            )
            annotated = results[0].plot()

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            smoothed_fps = instant_fps if smoothed_fps == 0.0 else (0.9 * smoothed_fps + 0.1 * instant_fps)
            draw_fps(annotated, smoothed_fps)

            cv2.imshow(args.window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()



# ./run_realsense.sh
