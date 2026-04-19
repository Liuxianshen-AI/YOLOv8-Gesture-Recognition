from __future__ import annotations

from typing import Tuple

import cv2
import requests


class HttpService:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def test_connection(self, endpoint: str = "/health") -> Tuple[bool, str]:
        url = f"{self.base_url}{endpoint}"
        try:
            resp = requests.get(url, timeout=5)
            return True, f"HTTP {resp.status_code} @ {url}"
        except Exception as exc:
            return False, f"HTTP connection failed: {exc}"

    def send_image(self, image_bgr, endpoint: str = "/predict") -> Tuple[bool, str]:
        url = f"{self.base_url}{endpoint}"
        ok, buf = cv2.imencode(".jpg", image_bgr)
        if not ok:
            return False, "Failed to encode image for HTTP upload."
        files = {"file": ("image.jpg", buf.tobytes(), "image/jpeg")}
        try:
            resp = requests.post(url, files=files, timeout=15)
            return True, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            return False, f"HTTP send failed: {exc}"

