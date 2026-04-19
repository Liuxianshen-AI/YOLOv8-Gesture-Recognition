from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".").resolve()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO model.")
    parser.add_argument("--weights", type=str, required=True, help="Trained weights path.")
    parser.add_argument("--format", type=str, default="onnx", help="onnx, engine, openvino...")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.export(format=args.format, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
