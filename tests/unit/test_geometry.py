"""Unit tests cho xiangqi_recorder.board.geometry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from xiangqi_recorder.board.geometry import (
    get_board_matrix,
    get_homography_matrix,
    map_detections_to_grid,
    order_points,
)


def test_order_points_from_shuffled_corners() -> None:
    shuffled = [[556, 39], [82, 37], [81, 589], [555, 587]]
    ordered = order_points(shuffled)
    assert ordered.shape == (4, 2)
    # TL, TR, BR, BL
    np.testing.assert_allclose(ordered[0], [82, 37])
    np.testing.assert_allclose(ordered[1], [556, 39])
    np.testing.assert_allclose(ordered[2], [555, 587])
    np.testing.assert_allclose(ordered[3], [81, 589])


@pytest.mark.parametrize(
    ("orientation", "expected_dst"),
    [
        ("0", [[0, 0], [800, 0], [800, 900], [0, 900]]),
        ("90_cw", [[800, 0], [800, 900], [0, 900], [0, 0]]),
        ("90_ccw", [[0, 900], [0, 0], [800, 0], [800, 900]]),
    ],
)
def test_get_homography_matrix_orientations(
    identity_corners: list[list[float]],
    orientation: str,
    expected_dst: list[list[int]],
) -> None:
    H, src_pts = get_homography_matrix(identity_corners, orientation=orientation)
    warped = cv2.perspectiveTransform(src_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    np.testing.assert_allclose(warped, expected_dst, atol=1e-3)


def test_map_detections_to_grid_empty(identity_homography: np.ndarray) -> None:
    board_state, mapped, rejected = map_detections_to_grid([], identity_homography)
    assert len(board_state) == 10
    assert all(cell is None for row in board_state for cell in row)
    assert mapped == []
    assert rejected == []


def test_map_detections_to_grid_and_confidence_tiebreak(
    identity_homography: np.ndarray,
) -> None:
    detections = [
        # Tâm tại (700, 700) -> row=7, col=7 (conf thấp hơn)
        ("Red-Soldier", 680.0, 680.0, 720.0, 720.0, 0.65),
        # Cùng ô (7, 7) nhưng conf cao hơn -> phải được chọn
        ("Red-Cannon", 685.0, 685.0, 725.0, 725.0, 0.92),
        # Lệch tâm > 50px (455, 455 -> khoảng cách tới (500, 500) là ~63.6px) -> bị loại
        ("Black-Horse", 435.0, 435.0, 475.0, 475.0, 0.90),
        # Ngoài biên bàn cờ (-100, -100) -> bị loại
        ("Black-Chariot", -120.0, -120.0, -80.0, -80.0, 0.88),
    ]
    board_state, mapped, rejected = map_detections_to_grid(
        detections, identity_homography, anchor_x=0.5, anchor_y=0.5, max_dist_threshold=50.0
    )

    assert len(mapped) == 1
    assert board_state[7][7] is not None
    assert board_state[7][7]["piece"] == "Red-Cannon"
    assert board_state[7][7]["conf"] == pytest.approx(0.92)
    assert len(rejected) == 2

    matrix = get_board_matrix(detections, identity_homography)
    assert matrix[7][7] == "Red-Cannon"
    assert sum(1 for row in matrix for cell in row if cell is not None) == 1


def test_map_detections_custom_anchor(identity_homography: np.ndarray) -> None:
    # BBox x:[100, 200], y:[200, 300]: với anchor=(0.0, 1.0) -> điểm neo là (100, 300) -> row=3, col=1
    detections = [("Black-Soldier", 100.0, 200.0, 200.0, 300.0, 0.85)]
    matrix = get_board_matrix(detections, identity_homography, anchor_x=0.0, anchor_y=1.0)
    assert matrix[3][1] == "Black-Soldier"
