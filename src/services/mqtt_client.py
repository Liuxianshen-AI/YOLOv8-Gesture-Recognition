from __future__ import annotations

import json
from typing import Tuple

import cv2


class MqttService:
    def __init__(self, broker: str, port: int = 1883, topic: str = "gesture/detect"):
        self.broker = broker
        self.port = int(port)
        self.topic = topic

    def test_connection(self) -> Tuple[bool, str]:
        try:
            import paho.mqtt.client as mqtt
        except Exception as exc:
            return False, f"paho-mqtt not installed: {exc}"

        client = mqtt.Client()
        try:
            client.connect(self.broker, self.port, 5)
            client.disconnect()
            return True, f"MQTT connected: {self.broker}:{self.port}"
        except Exception as exc:
            return False, f"MQTT connection failed: {exc}"

    def publish_image_meta(self, image_bgr, extra: dict | None = None) -> Tuple[bool, str]:
        try:
            import paho.mqtt.client as mqtt
        except Exception as exc:
            return False, f"paho-mqtt not installed: {exc}"

        h, w = image_bgr.shape[:2]
        ok, buf = cv2.imencode(".jpg", image_bgr)
        if not ok:
            return False, "Failed to encode image."
        payload = {
            "width": w,
            "height": h,
            "bytes": int(buf.size),
        }
        if extra:
            payload.update(extra)

        client = mqtt.Client()
        try:
            client.connect(self.broker, self.port, 5)
            info = client.publish(self.topic, json.dumps(payload, ensure_ascii=False))
            client.disconnect()
            if info.rc == 0:
                return True, f"Published to {self.topic}"
            return False, f"Publish failed, rc={info.rc}"
        except Exception as exc:
            return False, f"MQTT publish failed: {exc}"

