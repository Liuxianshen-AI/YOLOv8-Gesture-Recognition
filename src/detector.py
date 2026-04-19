from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# Keep Ultralytics settings inside project workspace to avoid user-profile permission issues.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".").resolve()))


@dataclass
class DetectionItem:
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class YoloDetector:
    def __init__(self, model_path: str, conf: float = 0.25, iou: float = 0.45):
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        try:
            self._model = YOLO(self.model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model at {self.model_path}. "
                "Please confirm weights file path."
            ) from exc

    def detect(
        self,
        image_bgr: np.ndarray,
        override_conf: float | None = None,
        augment: bool = False,
    ) -> Tuple[np.ndarray, List[DetectionItem], float]:
        if image_bgr is None:
            raise ValueError("Input image is None.")

        conf = float(self.conf if override_conf is None else override_conf)
        start = time.perf_counter()
        results = self._model.predict(
            source=image_bgr,
            conf=conf,
            iou=self.iou,
            augment=augment,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        r = results[0]
        annotated = image_bgr.copy()
        items: List[DetectionItem] = []

        boxes = getattr(r, "boxes", None)
        names = getattr(r, "names", {})
        if boxes is None:
            return annotated, items, elapsed_ms

        xyxy = boxes.xyxy.cpu().numpy() if len(boxes) else np.empty((0, 4))
        confs = boxes.conf.cpu().numpy() if len(boxes) else np.empty((0,))
        clss = boxes.cls.cpu().numpy() if len(boxes) else np.empty((0,))

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
            conf = float(confs[i])
            cls_idx = int(clss[i])
            class_name = str(names.get(cls_idx, cls_idx))
            items.append(
                DetectionItem(
                    class_name=class_name,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
            self._draw_box(annotated, items[-1])

        return annotated, items, elapsed_ms

    @staticmethod
    def summarize(items: List[DetectionItem]) -> Dict[str, object]:
        categories = sorted(set(x.class_name for x in items))
        return {
            "count": len(items),
            "categories": categories,
        }

    @staticmethod
    def _draw_box(image: np.ndarray, item: DetectionItem) -> None:
        p1 = (int(item.x1), int(item.y1))
        p2 = (int(item.x2), int(item.y2))
        cv2.rectangle(image, p1, p2, (0, 255, 0), 2)
        label = f"{item.class_name} {item.confidence * 100:.1f}%"
        cv2.putText(
            image,
            label,
            (p1[0], max(15, p1[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
