"""Interface nền tảng cho các bộ nhận diện quân cờ tướng."""

from __future__ import annotations

from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np


class Detection(NamedTuple):
    """Một quân cờ được nhận diện (tương thích trực tiếp với tuple 6 phần tử)."""

    cls_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float


@runtime_checkable
class PieceDetector(Protocol):
    """Giao diện chuẩn cho mọi bộ nhận diện quân cờ (YOLO, RIC-CNN, ...)."""

    @property
    def name(self) -> str:
        """Tên ngắn hiển thị trên HUD và tiêu đề biên bản."""
        ...

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Nhận diện tất cả quân cờ hợp lệ trên một khung hình BGR."""
        ...
