from __future__ import annotations

import base64
from pathlib import Path
from typing import Iterable, List

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_image_files(folder: str | Path) -> List[str]:
    p = Path(folder)
    if not p.exists() or not p.is_dir():
        return []
    files = [x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS]
    files.sort(key=lambda x: x.name.lower())
    return [str(x.resolve()) for x in files]


def safe_imread(path: str | Path) -> np.ndarray | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def image_to_b64(image_bgr: np.ndarray, ext: str = ".jpg") -> str:
    ok, buf = cv2.imencode(ext, image_bgr)
    if not ok:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def b64_to_image(data_b64: str) -> np.ndarray:
    raw = base64.b64decode(data_b64.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode base64 image data.")
    return image


def iter_non_empty(items: Iterable[str]) -> List[str]:
    return [x for x in items if x and x.strip()]

