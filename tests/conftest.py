"""Shared pytest fixtures cho bộ kiểm thử XiangqiRecorder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from xiangqi_recorder.board.geometry import get_homography_matrix
from xiangqi_recorder.board.rules import BoardMatrix, Position, get_standard_initial_board


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def initial_board_red_bottom() -> BoardMatrix:
    return get_standard_initial_board(red_at_bottom=True)


@pytest.fixture
def initial_board_red_top() -> BoardMatrix:
    return get_standard_initial_board(red_at_bottom=False)


@pytest.fixture
def identity_corners() -> list[list[float]]:
    """4 góc khớp trực tiếp với lưới 800x900 chuẩn (1 ô = 100px)."""
    return [[0.0, 0.0], [800.0, 0.0], [800.0, 900.0], [0.0, 900.0]]


@pytest.fixture
def identity_homography(identity_corners: list[list[float]]) -> np.ndarray:
    H, _ = get_homography_matrix(identity_corners, orientation="0")
    return H


@pytest.fixture
def clone_and_move():
    """Helper tạo bản sao bàn cờ sau khi áp dụng danh sách nước đi ((r1, c1), (r2, c2))."""

    def _apply(
        board: BoardMatrix,
        moves: list[tuple[Position, Position]],
    ) -> BoardMatrix:
        new_board = [row[:] for row in board]
        for (r1, c1), (r2, c2) in moves:
            new_board[r2][c2] = new_board[r1][c1]
            new_board[r1][c1] = None
        return new_board

    return _apply
