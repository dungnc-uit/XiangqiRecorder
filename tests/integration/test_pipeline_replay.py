"""Integration test chạy toàn trình pipeline headless trên chuỗi thế cờ thực tế có nhiễu."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from xiangqi_recorder.board.geometry import get_homography_matrix
from xiangqi_recorder.board.notation import compare_uci_moves, log_file_to_uci, uci_to_rc
from xiangqi_recorder.board.rules import BoardMatrix, get_standard_initial_board
from xiangqi_recorder.config import AppConfig, BoardConfig, save_corners
from xiangqi_recorder.pipeline.runner import run_recording_pipeline
from xiangqi_recorder.recognition.base import Detection


def _invert_board_to_detections(board: BoardMatrix, H_inv: np.ndarray) -> list[Detection]:
    """Chiếu ngược vị trí quân cờ từ lưới 10x9 về tọa độ ảnh gốc qua ma trận nghịch đảo H^-1."""
    dets: list[Detection] = []
    for r in range(10):
        for c in range(9):
            piece = board[r][c]
            if piece is None:
                continue
            pt = np.array([[[c * 100.0, r * 100.0]]], dtype=np.float32)
            src_xy = cv2.perspectiveTransform(pt, H_inv)[0][0]
            cx, cy = float(src_xy[0]), float(src_xy[1])
            dets.append(Detection(piece, cx - 18.0, cy - 18.0, cx + 18.0, cy + 18.0, 0.92))
    return dets


class _ReplayDetector:
    def __init__(self, frames_detections: list[list[Detection]]) -> None:
        self._frames = frames_detections
        self._idx = 0

    @property
    def name(self) -> str:
        return "YOLO"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        dets = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return dets


@pytest.mark.integration
def test_end_to_end_pipeline_replay_with_rotation_and_auto_fix(tmp_path: Path) -> None:
    """Kiểm thử end-to-end với camera xoay 90_cw, Đỏ trên - Đen dưới, kèm 3 loại nhiễu."""
    expected_uci = "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 c3c4 g6g5"
    uci_moves = expected_uci.split()

    # Xây dựng chuỗi bàn cờ với bố cục Đỏ ở trên (red_at_bottom=False)
    board = get_standard_initial_board(red_at_bottom=False)
    states: list[BoardMatrix] = [[row[:] for row in board]]

    for mv in uci_moves:
        r1_std, c1_std = uci_to_rc(mv[:2])
        r2_std, c2_std = uci_to_rc(mv[2:])
        # Đảo tọa độ vì Đỏ ở trên (hàng 0..4)
        r1, c1 = 9 - r1_std, 8 - c1_std
        r2, c2 = 9 - r2_std, 8 - c2_std
        board[r2][c2] = board[r1][c1]
        board[r1][c1] = None
        states.append([row[:] for row in board])

    # Tiêm nhiễu thực tế vào các frame quan sát:
    # 1. Frame khởi đầu thiếu 1 quân Xe Đỏ -> fix_init_board bù lại
    noisy_frames: list[BoardMatrix] = []
    init_noisy = [row[:] for row in states[0]]
    init_noisy[0][0] = None
    noisy_frames.append(init_noisy)

    # 2. Nước 1: nhận sai nhãn Pháo Đỏ thành Tốt Đỏ -> fix_wrong_label_move sửa lại
    f1 = [row[:] for row in states[1]]
    f1[2][4] = "Red-Soldier"
    noisy_frames.append(f1)

    # 3. Nước 2: mất 1 quân đứng yên ở (9, 0) -> fix_missing_pieces giữ nguyên
    f2 = [row[:] for row in states[2]]
    f2[9][0] = None
    noisy_frames.append(f2)

    # 4. Bỏ qua states[3] để nước 3 & nước 4 xuất hiện cùng lúc ở states[4] -> fix_multi_move_recovery
    noisy_frames.append([row[:] for row in states[4]])

    # 5. Các nước còn lại bình thường
    for s in states[5:]:
        noisy_frames.append([row[:] for row in s])

    corners = [[80.0, 60.0], [580.0, 60.0], [580.0, 560.0], [80.0, 560.0]]
    H, _ = get_homography_matrix(corners, orientation="90_cw")
    H_inv = np.linalg.inv(H)

    frame_detections = [_invert_board_to_detections(b, H_inv) for b in noisy_frames]

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    for idx in range(len(frame_detections)):
        cv2.imwrite(str(img_dir / f"frame_{idx:03d}.jpg"), blank)

    corners_path = tmp_path / "corners.json"
    save_corners(corners, corners_path)
    log_path = tmp_path / "logs" / "replay.txt"

    cfg = AppConfig(
        backend="yolo",
        source=str(img_dir),
        corners_file=str(corners_path),
        log_file=str(log_path),
        board=BoardConfig(orientation="90_cw", red_at_bottom=False),
    )

    recorder = run_recording_pipeline(
        cfg,
        detector=_ReplayDetector(frame_detections),
        no_gui=True,
    )

    assert len(recorder.moves_history) == len(uci_moves)
    actual_uci = log_file_to_uci(log_path, show_corrections=False)
    assert compare_uci_moves(expected_uci, actual_uci, verbose=False) == []
