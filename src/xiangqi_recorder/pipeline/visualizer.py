"""Các hàm hiển thị trực quan OpenCV: HUD ghi biên bản, góc nhìn debug và chọn 4 góc bàn cờ."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.board.geometry import DetectionTuple
from xiangqi_recorder.board.recorder import MoveRecorder
from xiangqi_recorder.config import save_corners
from xiangqi_recorder.constants import (
    BOARD_COLS,
    BOARD_ROWS,
    GRID_CELL_SIZE,
    PIECE_SHORT_MAP,
    WARPED_BOARD_HEIGHT,
    WARPED_BOARD_WIDTH,
)


def select_four_corners(
    frame: np.ndarray,
    save_path: str | Path | None = None,
) -> list[list[int]] | None:
    """Mở cửa sổ OpenCV cho phép người dùng click chọn 4 góc bàn cờ."""
    points: list[list[int]] = []
    clone = frame.copy()

    def mouse_callback(event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])

    window_name = "Chon 4 goc ban co (Click 4 diem -> Nhan ENTER)"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        display = clone.copy()

        for i, pt in enumerate(points):
            cv2.circle(display, tuple(pt), 6, (0, 255, 0), -1)
            cv2.putText(
                display,
                f"P{i + 1}",
                (pt[0] + 8, pt[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            if i > 0:
                cv2.line(display, tuple(points[i - 1]), tuple(pt), (0, 255, 255), 2)

        if len(points) == 4:
            cv2.line(display, tuple(points[3]), tuple(points[0]), (0, 255, 255), 2)
            cv2.putText(
                display,
                "Da du 4 goc! Nhan ENTER de xac nhan hoac 'r' de chon lai",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                display,
                f"Click chon goc thu {len(points) + 1}/4 ('r' de reset)",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                2,
            )

        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            points.clear()
        elif key in (13, 32) and len(points) == 4:
            break
        elif key == ord("q"):
            cv2.destroyWindow(window_name)
            return None

    cv2.destroyWindow(window_name)

    if save_path is not None:
        height, width = frame.shape[:2]
        save_corners(points, save_path, image_size=(width, height))

    return points


def draw_hud(
    frame: np.ndarray,
    src_pts: np.ndarray,
    detections: Sequence[DetectionTuple],
    recorder: MoveRecorder,
    anchor_x: float,
    anchor_y: float,
    orientation: str,
    backend_label: str = "",
    show_conf: bool = False,
    bottom_margin: int = 0,
) -> np.ndarray:
    """Vẽ khung bàn cờ, bounding box quân cờ, thanh trạng thái và 5 nước đi gần nhất."""
    vis = frame.copy()
    pts_int = src_pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [pts_int], isClosed=True, color=(0, 255, 255), thickness=2)

    for cls_name, x1, y1, x2, y2, conf in detections:
        color = (0, 0, 255) if cls_name.startswith("Red") else (255, 180, 0)
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        ax = int(x1 + (x2 - x1) * anchor_x)
        ay = int(y1 + (y2 - y1) * anchor_y)
        cv2.circle(vis, (ax, ay), 4, (0, 255, 0), -1)

        short = PIECE_SHORT_MAP.get(cls_name, cls_name)
        label = f"{short} {conf:.2f}" if show_conf else short
        font_scale = 0.4 if show_conf else 0.45
        cv2.putText(
            vis,
            label,
            (int(x1), int(y1) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            1,
        )

    fc = recorder.fix_config
    fix_flags = (
        f"1:Init={'1' if fc['fix_init_board'] else '0'} "
        f"2:Miss={'1' if fc['fix_missing_pieces'] else '0'} "
        f"3:Lbl={'1' if fc['fix_wrong_label_move'] else '0'} "
        f"4:Mul={'1' if fc['fix_multi_move_recovery'] else '0'}"
    )
    side_label = "Do DUOI" if recorder.red_at_bottom else "Do TREN"
    prefix = f"[{backend_label}] " if backend_label else ""
    line1 = (
        f"{prefix}Nuoc:{len(recorder.moves_history)} | {side_label}(f) | "
        f"Cam:{orientation}(o) | Neo:({anchor_x:.2f},{anchor_y:.2f})"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (30, 30, 30), -1)
    cv2.putText(vis, line1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1)
    cv2.putText(
        vis,
        f"AutoFix(a): {fix_flags}",
        (10, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 255),
        1,
    )

    recent_moves = recorder.moves_history[-5:]
    y_offset = vis.shape[0] - 15 - bottom_margin - (len(recent_moves) * 24)
    for i, m in enumerate(recent_moves):
        idx = len(recorder.moves_history) - len(recent_moves) + i + 1
        txt = f"#{idx}: [{m['side']}] {m['notation']}"
        cv2.putText(
            vis,
            txt,
            (12, y_offset + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    return vis


def draw_motion_gate_overlay(
    frame: np.ndarray,
    src_pts: np.ndarray,
    detections: Sequence[DetectionTuple],
    recorder: MoveRecorder,
    *,
    anchor_x: float,
    anchor_y: float,
    orientation: str,
    decision: Any,
    static_duration_sec: float,
    ui_fps: float,
    detect_calls: int,
    last_detect_ms: float,
    dropped_frames: int,
    backend_label: str = "",
    show_conf: bool = False,
    show_mask_preview: bool = True,
    max_display_size: int = 920,
) -> np.ndarray:
    """Vẽ HUD chuẩn kèm thanh trạng thái BoardMotionGate, FPS thực tế và mask nội bàn cờ."""
    bar_h = 32
    vis = draw_hud(
        frame,
        src_pts,
        detections,
        recorder,
        anchor_x,
        anchor_y,
        orientation,
        backend_label=backend_label,
        show_conf=show_conf,
        bottom_margin=bar_h + 2,
    )
    h, w = vis.shape[:2]

    # Cửa sổ nhỏ (PiP) hiển thị đúng vùng bên trong bàn cờ mà BoardMotionGate giám sát
    if show_mask_preview and decision.board_thumb is not None:
        thumb = decision.board_thumb
        th, tw = thumb.shape[:2]
        max_pip_w = max(90, int(w * 0.22))
        if tw > max_pip_w:
            scale = max_pip_w / float(tw)
            thumb = cv2.resize(thumb, (max_pip_w, max(1, int(round(th * scale)))))
            th, tw = thumb.shape[:2]

        margin = 10
        y2 = h - bar_h - margin
        y1 = y2 - th
        x2 = w - margin
        x1 = x2 - tw
        if y1 > 60 and x1 > 10:
            vis[y1:y2, x1:x2] = thumb
            border_color = (0, 0, 255) if decision.state == "MOVING" else (0, 255, 160)
            cv2.rectangle(vis, (x1, y1), (x2, y2), border_color, 2)
            cv2.putText(
                vis,
                "Vung giam sat tinh (m)",
                (x1, max(72, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                border_color,
                1,
            )

    state_colors = {
        "MOVING": (0, 60, 255),
        "SETTLING": (0, 200, 255),
        "DETECT": (255, 220, 0),
        "INIT": (255, 220, 0),
        "IDLE": (0, 220, 100),
    }
    state_labels = {
        "MOVING": "DANG DI QUAN",
        "SETTLING": f"ON DINH {decision.stable_elapsed:.2f}/{static_duration_sec:.2f}s",
        "DETECT": f"CHAY AI ({last_detect_ms:.0f}ms)",
        "INIT": "KHOI TAO AI",
        "IDLE": "TINH (Bo qua AI)",
    }
    color = state_colors.get(decision.state, (200, 200, 200))
    label = state_labels.get(decision.state, decision.state)

    cv2.rectangle(vis, (0, h - bar_h), (w, h), (22, 22, 22), -1)
    status_text = (
        f"[{label}] | diff:{decision.diff_prev_pct:.2f}% | "
        f"UI:{ui_fps:.1f}fps | AI:{detect_calls} | Drop:{dropped_frames} | "
        f"'d':Quet ngay 'm':Mask"
    )
    cv2.putText(
        vis,
        status_text,
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        color,
        1,
    )

    if max(w, h) > max_display_size:
        scale = max_display_size / float(max(w, h))
        vis = cv2.resize(
            vis,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        )
    return vis


def draw_debug_views(
    frame: np.ndarray,
    src_pts: np.ndarray,
    H: np.ndarray,
    detections: Sequence[DetectionTuple],
    mapped_items: Sequence[dict[str, Any]],
    rejected_items: Sequence[dict[str, Any]],
    anchor_x: float,
    anchor_y: float,
    orientation: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Vẽ 2 cửa sổ kiểm tra: camera gốc kèm điểm neo và bàn cờ nắn phẳng 10x9."""
    orig_vis = frame.copy()

    pts_int = src_pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(orig_vis, [pts_int], isClosed=True, color=(0, 255, 255), thickness=2)

    for cls_name, x1, y1, x2, y2, conf in detections:
        color = (0, 0, 255) if cls_name.startswith("Red") else (255, 180, 0)
        cv2.rectangle(orig_vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

        ax = int(x1 + (x2 - x1) * anchor_x)
        ay = int(y1 + (y2 - y1) * anchor_y)
        cv2.circle(orig_vis, (ax, ay), 4, (0, 255, 0), -1)

        label = f"{PIECE_SHORT_MAP.get(cls_name, cls_name)} {conf:.2f}"
        cv2.putText(
            orig_vis,
            label,
            (int(x1), int(y1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )

    margin = 50
    H_shifted = (
        np.array([[1, 0, margin], [0, 1, margin], [0, 0, 1]], dtype=np.float32) @ H
    )
    warped_vis = cv2.warpPerspective(
        frame,
        H_shifted,
        (WARPED_BOARD_WIDTH + margin * 2, WARPED_BOARD_HEIGHT + margin * 2),
    )

    step = int(GRID_CELL_SIZE)
    for r in range(BOARD_ROWS):
        y = margin + r * step
        cv2.line(warped_vis, (margin, y), (margin + WARPED_BOARD_WIDTH, y), (0, 255, 0), 1)
    for c in range(BOARD_COLS):
        x = margin + c * step
        cv2.line(
            warped_vis, (x, margin), (x, margin + WARPED_BOARD_HEIGHT), (0, 255, 0), 1
        )

    for item in rejected_items:
        wx, wy = item["warped_xy"]
        px, py = wx + margin, wy + margin
        cv2.drawMarker(
            warped_vis, (px, py), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2
        )

    for item in mapped_items:
        wx, wy = item["warped_xy"]
        px, py = wx + margin, wy + margin
        cv2.circle(warped_vis, (px, py), 6, (0, 0, 255), -1)
        short_name = PIECE_SHORT_MAP.get(item["piece"], "")
        cv2.putText(
            warped_vis,
            f"{short_name}({item['row']},{item['col']})",
            (px + 8, py),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            2,
        )

    cv2.putText(
        warped_vis,
        f"Anchor X:{anchor_x:.2f} (a/d) Y:{anchor_y:.2f} (w/s) | Huong:{orientation} (o)",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )
    warped_small = cv2.resize(warped_vis, (450, 500))
    return orig_vis, warped_small


def print_board_matrix(
    board_state: Sequence[Sequence[dict[str, Any] | None]],
    title: str = "",
) -> None:
    """In ma trận bàn cờ 10x9 ra terminal phục vụ debug."""
    print(f"\n=== TRẠNG THÁI BÀN CỜ 10x9 {title} ===")
    header = "    " + " ".join([f"C{c:<2}" for c in range(BOARD_COLS)])
    print(header)
    for r in range(BOARD_ROWS):
        row_cells = []
        for c in range(BOARD_COLS):
            cell = board_state[r][c]
            if cell:
                row_cells.append(f"{PIECE_SHORT_MAP.get(cell['piece'], '??'):<3}")
            else:
                row_cells.append(".  ")
        print(f"H{r}: " + " ".join(row_cells))
