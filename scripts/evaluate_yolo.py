from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".").resolve()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO model.")
    parser.add_argument("--weights", type=str, required=True, help="Trained weights path.")
    parser.add_argument("--data", type=str, default="configs/gesture_dataset.yaml", help="Dataset yaml.")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    metrics = model.val(data=args.data, imgsz=args.imgsz)
    print(metrics)


if __name__ == "__main__":
    main()
