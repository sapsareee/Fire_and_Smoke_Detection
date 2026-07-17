#!/usr/bin/env python3
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run fire/smoke detection with YOLOv8.")
    parser.add_argument(
        "--model",
        default="weights/best.pt",
        help="Path to the trained YOLOv8 weights.",
    )
    parser.add_argument(
        "--source",
        default="samples/ev_fire_video.mp4",
        help="Image, video, directory, camera index, or stream URL.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--project",
        default="outputs",
        help="Directory where prediction runs are saved.",
    )
    parser.add_argument(
        "--name",
        default="predict",
        help="Prediction run name.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to use, for example cpu, 0, or 0,1.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show prediction window while running.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    source_path = args.source

    model = YOLO(str(model_path))
    print(f"Loaded model: {model_path}")
    print(f"Classes: {model.names}")

    model.predict(
        source=source_path,
        conf=args.conf,
        save=True,
        project=args.project,
        name=args.name,
        exist_ok=True,
        show=args.show,
        device=args.device,
    )


if __name__ == "__main__":
    main()


# cd /home/hyun/dev/repos/fire_and_smoke_detection_ws/fire_and_smoke_detection
# ./run_demo.sh --source /path/to/your_video.mp4
# ./run_demo.sh
# source .venv/bin/activate
# python run_detection.py
# ./run_demo.sh --source 0