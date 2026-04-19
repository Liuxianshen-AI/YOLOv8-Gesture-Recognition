from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".").resolve()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO model for gesture detection.")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained model path/name.")
    parser.add_argument("--data", type=str, default="configs/gesture_dataset.yaml", help="Dataset yaml.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", type=str, default="outputs/train")
    parser.add_argument("--name", type=str, default="gesture_yolo")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
