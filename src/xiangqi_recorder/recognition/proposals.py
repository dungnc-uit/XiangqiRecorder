"""Các chiến lược đề xuất vị trí quân cờ (HoughCircles và AdaptiveThreshold + fitEllipse)."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from xiangqi_recorder.config import EllipseConfig, HoughConfig


@runtime_checkable
class ProposalStrategy(Protocol):
    """Giao diện chung cho bước tìm vị trí ứng viên quân cờ trên ảnh xám."""

    @property
    def name(self) -> str:
        ...

    def __call__(
        self,
        img_gray: np.ndarray,
        board_polygon: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        ...


def find_circles(
    img_gray: np.ndarray,
    dp: float = 1.0,
    min_dist: float = 30.0,
    param1: float = 100.0,
    param2: float = 20.0,
    min_radius: int = 18,
    max_radius: int = 26,
) -> list[dict[str, int]]:
    """Phát hiện các hình tròn quân cờ bằng thuật toán HoughCircles."""
    circles = cv2.HoughCircles(
        img_gray,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    results: list[dict[str, int]] = []
    if circles is not None:
        circles_rounded = np.uint16(np.around(circles))[0, :]
        for x, y, r in circles_rounded:
            results.append({"x": int(x), "y": int(y), "r": int(r)})
    return results


def find_ellipses(
    img_gray: np.ndarray,
    board_polygon: np.ndarray | None = None,
    min_axis: int = 22,
    max_axis: int = 72,
    max_aspect_ratio: float = 1.8,
    min_dist: int = 32,
) -> list[dict[str, Any]]:
    """Bắt vòng tròn viền chữ trên mặt quân cờ bằng Adaptive Threshold + fitEllipse."""
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 1.0)

    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        5,
    )

    if board_polygon is not None:
        mask = np.zeros_like(thresh)
        pts = np.asarray(board_polygon, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))
        mask = cv2.dilate(mask, dilate_kernel)
        thresh = cv2.bitwise_and(thresh, mask)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[dict[str, Any]] = []
    for cnt in contours:
        if len(cnt) < 5:
            continue

        area = cv2.contourArea(cnt)
        if area < (math.pi * (min_axis / 2.0) ** 2) * 0.5:
            continue

        (cx, cy), (axis1, axis2), angle = cv2.fitEllipse(cnt)
        if axis1 <= 0 or axis2 <= 0:
            continue

        minor_axis = min(axis1, axis2)
        major_axis = max(axis1, axis2)

        if not (min_axis <= minor_axis and major_axis <= max_axis):
            continue
        if (major_axis / minor_axis) > max_aspect_ratio:
            continue

        ellipse_area = math.pi * (axis1 / 2.0) * (axis2 / 2.0)
        if ellipse_area <= 0 or not (0.70 <= area / ellipse_area <= 1.30):
            continue

        candidates.append(
            {
                "x": int(round(cx)),
                "y": int(round(cy)),
                "r": int(round((axis1 + axis2) / 4.0)),
                "axes": (axis1, axis2),
                "angle": angle,
                "area": ellipse_area,
            }
        )

    candidates.sort(key=lambda item: item["area"], reverse=True)
    results: list[dict[str, Any]] = []
    for cand in candidates:
        if all(
            math.hypot(cand["x"] - k["x"], cand["y"] - k["y"]) >= min_dist
            for k in results
        ):
            results.append(cand)

    return results


class HoughCircleProposal:
    """Chiến lược đề xuất quân cờ bằng HoughCircles."""

    def __init__(self, config: HoughConfig | None = None) -> None:
        self.config = config or HoughConfig()

    @property
    def name(self) -> str:
        return "hough"

    def __call__(
        self,
        img_gray: np.ndarray,
        board_polygon: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        return find_circles(
            img_gray,
            dp=self.config.dp,
            min_dist=self.config.min_dist,
            param1=self.config.param1,
            param2=self.config.param2,
            min_radius=self.config.min_radius,
            max_radius=self.config.max_radius,
        )


class EllipseProposal:
    """Chiến lược đề xuất quân cờ bằng Adaptive Threshold + fitEllipse."""

    def __init__(self, config: EllipseConfig | None = None) -> None:
        self.config = config or EllipseConfig()

    @property
    def name(self) -> str:
        return "ellipse"

    def __call__(
        self,
        img_gray: np.ndarray,
        board_polygon: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        return find_ellipses(
            img_gray,
            board_polygon=board_polygon,
            min_axis=self.config.min_axis,
            max_axis=self.config.max_axis,
            max_aspect_ratio=self.config.max_aspect_ratio,
            min_dist=self.config.min_dist,
        )
