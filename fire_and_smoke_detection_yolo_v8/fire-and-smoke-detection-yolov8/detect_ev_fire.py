from __future__ import annotations

import argparse
import os
from pathlib import Path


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

DEFAULT_WEIGHTS = ROOT / "weights" / "best.pt"
DEFAULT_SOURCE = ROOT / "ev_fire_video.mp4"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "detect_ev_fire"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 fire/smoke detection on an image, video, webcam, or stream."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to YOLOv8 weights. Default: {DEFAULT_WEIGHTS}",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(DEFAULT_SOURCE),
        help=f"Input image/video/webcam/stream. Default: {DEFAULT_SOURCE}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for annotated outputs. Default: {DEFAULT_OUTPUT_DIR}",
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
        "--show",
        action="store_true",
        help="Display the annotated video while running.",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Save YOLO-format detection labels.",
    )
    parser.add_argument(
        "--save-conf",
        action="store_true",
        help="Include confidence values in saved label files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not weights.exists():
        raise FileNotFoundError(f"Weights file does not exist: {weights}")

    source = args.source
    source_path = Path(source).expanduser()
    if source_path.exists():
        source = str(source_path.resolve())
    elif source != "0" and not source.startswith(("rtsp://", "http://", "https://")):
        raise FileNotFoundError(f"Source does not exist: {source}")

    model = YOLO(str(weights))
    results = model.predict(
        source=source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        show=args.show,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        stream=True,
        verbose=True,
    )

    result_count = 0
    for _ in results:
        result_count += 1

    print(f"Model classes: {model.names}")
    print(f"Processed {result_count} result item(s).")
    print(f"Annotated output saved under: {output_dir}")


if __name__ == "__main__":
    main()
