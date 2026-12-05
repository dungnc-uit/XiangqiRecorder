"""Bộ nhận diện quân cờ sử dụng Ultralytics YOLO."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np

from xiangqi_recorder.constants import DEFAULT_CONF_THRESHOLD, IGNORE_CLASSES
from xiangqi_recorder.recognition.base import Detection


class YoloPieceDetector:
    """Bộ nhận diện quân cờ một bước dựa trên mô hình YOLO."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        imgsz: int = 640,
        ignore_classes: Collection[str] = IGNORE_CLASSES,
        model: Any | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.ignore_classes = frozenset(ignore_classes)

        if model is not None:
            self.model = model
            self.model_path = Path(model_path) if model_path is not None else None
        else:
            if model_path is None:
                raise ValueError("Cần truyền 'model_path' hoặc đối tượng 'model'.")
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(f"Không tìm thấy trọng số YOLO tại '{path}'")
            from ultralytics import YOLO

            self.model_path = path
            self.model = YOLO(str(path))

    @property
    def name(self) -> str:
        return "YOLO"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            verbose=False,
        )[0]

        detections: list[Detection] = []
        for box in results.boxes:
            cls_name = self.model.names[int(box.cls[0])]
            if cls_name in self.ignore_classes:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append(Detection(cls_name, x1, y1, x2, y2, conf))

        return detections
