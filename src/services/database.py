from __future__ import annotations

import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from src.detector import DetectionItem
from src.utils import b64_to_image, image_to_b64


class DatabaseService:
    def __init__(self, db_path: str = "data/gesture_yolo.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_name TEXT NOT NULL,
                    source_path TEXT,
                    image_b64 TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id INTEGER,
                    source_type TEXT NOT NULL,
                    source_path TEXT,
                    infer_ms REAL NOT NULL,
                    detected_count INTEGER NOT NULL,
                    categories TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(image_id) REFERENCES images(id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES detection_runs(id)
                )
                """
            )
            conn.commit()

    def save_detection(
        self,
        image_bgr,
        image_name: str,
        source_type: str,
        source_path: str,
        infer_ms: float,
        items: List[DetectionItem],
    ) -> int:
        categories = ",".join(sorted(set(x.class_name for x in items)))
        image_b64 = image_to_b64(image_bgr)
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO images (image_name, source_path, image_b64)
                VALUES (?, ?, ?)
                """,
                (image_name, source_path, image_b64),
            )
            image_id = cur.lastrowid
            cur.execute(
                """
                INSERT INTO detection_runs (image_id, source_type, source_path, infer_ms, detected_count, categories)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (image_id, source_type, source_path, float(infer_ms), len(items), categories),
            )
            run_id = cur.lastrowid
            for item in items:
                d = asdict(item)
                cur.execute(
                    """
                    INSERT INTO detection_items (run_id, class_name, confidence, x1, y1, x2, y2)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        d["class_name"],
                        float(d["confidence"]),
                        float(d["x1"]),
                        float(d["y1"]),
                        float(d["x2"]),
                        float(d["y2"]),
                    ),
                )
            conn.commit()
        return int(run_id)

    def list_runs(self, limit: int = 100) -> List[Dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, image_id, source_type, source_path, infer_ms, detected_count, categories, created_at
                FROM detection_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(x) for x in rows]

    def list_items(self, run_id: int) -> List[Dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT class_name, confidence, x1, y1, x2, y2
                FROM detection_items
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()
        return [dict(x) for x in rows]

    def list_images(self, limit: int = 200) -> List[Dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, image_name, source_path, created_at
                FROM images
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(x) for x in rows]

    def get_image(self, image_id: int):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT id, image_name, source_path, image_b64, created_at
                FROM images
                WHERE id = ?
                """,
                (image_id,),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["image_bgr"] = b64_to_image(d["image_b64"])
        return d

