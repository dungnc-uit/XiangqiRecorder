"""Biến đổi phối cảnh Homography và ánh xạ tọa độ quân cờ lên lưới 10x9."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.board.rules import BoardMatrix
from xiangqi_recorder.constants import (
    BOARD_COLS,
    BOARD_ROWS,
    DEFAULT_ANCHOR_X_RATIO,
    DEFAULT_ANCHOR_Y_RATIO,
    DEFAULT_MAX_DIST_THRESHOLD,
    GRID_CELL_SIZE,
    WARPED_BOARD_HEIGHT,
    WARPED_BOARD_WIDTH,
)

DetectionTuple = tuple[str, float, float, float, float, float]


def order_points(pts: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm góc theo thứ tự chuẩn: Trên-Trái, Trên-Phải, Dưới-Phải, Dưới-Trái."""
    pts_arr = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")

    s = pts_arr.sum(axis=1)
    rect[0] = pts_arr[np.argmin(s)]  # Trên-Trái (TL)
    rect[2] = pts_arr[np.argmax(s)]  # Dưới-Phải (BR)

    diff = np.diff(pts_arr, axis=1)
    rect[1] = pts_arr[np.argmin(diff)]  # Trên-Phải (TR)
    rect[3] = pts_arr[np.argmax(diff)]  # Dưới-Trái (BL)
    return rect


def get_homography_matrix(
    board_corners: Sequence[Sequence[float]] | np.ndarray,
    orientation: str = "0",
) -> tuple[np.ndarray, np.ndarray]:
    """Tính ma trận Homography từ 4 góc bàn cờ trên ảnh gốc sang lưới 800x900."""
    src_pts = order_points(board_corners)
    w, h = float(WARPED_BOARD_WIDTH), float(WARPED_BOARD_HEIGHT)

    if orientation == "90_cw":
        dst_pts = np.array([[w, 0.0], [w, h], [0.0, h], [0.0, 0.0]], dtype="float32")
    elif orientation == "90_ccw":
        dst_pts = np.array([[0.0, h], [0.0, 0.0], [w, 0.0], [w, h]], dtype="float32")
    else:  # "0"
        dst_pts = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype="float32")

    H, _ = cv2.findHomography(src_pts, dst_pts)
    return H, src_pts


def map_detections_to_grid(
    detections: Sequence[DetectionTuple],
    H: np.ndarray,
    anchor_x: float = DEFAULT_ANCHOR_X_RATIO,
    anchor_y: float = DEFAULT_ANCHOR_Y_RATIO,
    max_dist_threshold: float = DEFAULT_MAX_DIST_THRESHOLD,
) -> tuple[list[list[dict[str, Any] | None]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Ánh xạ danh sách phát hiện quân cờ sang lưới 10x9 kèm thông tin chi tiết và quân bị loại."""
    board_state: list[list[dict[str, Any] | None]] = [
        [None for _ in range(BOARD_COLS)] for _ in range(BOARD_ROWS)
    ]
    rejected_items: list[dict[str, Any]] = []

    if not detections:
        return board_state, [], rejected_items

    anchor_points = [
        [x1 + (x2 - x1) * anchor_x, y1 + (y2 - y1) * anchor_y]
        for _, x1, y1, x2, y2, _ in detections
    ]
    pts_array = np.array(anchor_points, dtype="float32").reshape(-1, 1, 2)
    transformed_pts = cv2.perspectiveTransform(pts_array, H)

    for idx, pt in enumerate(transformed_pts):
        tx, ty = float(pt[0][0]), float(pt[0][1])
        cls_name, _, _, _, _, conf = detections[idx]

        col = int(round(tx / GRID_CELL_SIZE))
        row = int(round(ty / GRID_CELL_SIZE))

        if 0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS:
            dist = float(np.hypot(tx - col * GRID_CELL_SIZE, ty - row * GRID_CELL_SIZE))
            if dist <= max_dist_threshold:
                current_cell = board_state[row][col]
                if current_cell is None or conf > current_cell["conf"]:
                    board_state[row][col] = {
                        "piece": cls_name,
                        "conf": conf,
                        "row": row,
                        "col": col,
                        "warped_xy": (int(tx), int(ty)),
                    }
                continue

        rejected_items.append(
            {
                "piece": cls_name,
                "warped_xy": (int(tx), int(ty)),
            }
        )

    mapped_items = [cell for row in board_state for cell in row if cell is not None]
    return board_state, mapped_items, rejected_items


def get_board_matrix(
    detections: Sequence[DetectionTuple],
    H: np.ndarray,
    anchor_x: float = DEFAULT_ANCHOR_X_RATIO,
    anchor_y: float = DEFAULT_ANCHOR_Y_RATIO,
    max_dist_threshold: float = DEFAULT_MAX_DIST_THRESHOLD,
) -> BoardMatrix:
    """Ánh xạ danh sách phát hiện quân cờ sang ma trận 10x9 chỉ chứa tên quân hoặc None."""
    board_state, _, _ = map_detections_to_grid(
        detections,
        H,
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        max_dist_threshold=max_dist_threshold,
    )
    return [
        [cell["piece"] if cell is not None else None for cell in row]
        for row in board_state
    ]
