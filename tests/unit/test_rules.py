"""Unit tests cho xiangqi_recorder.board.rules."""

from __future__ import annotations

import pytest

from xiangqi_recorder.board.rules import (
    create_initial_board,
    get_standard_initial_board,
    is_plausible_move,
    swap_piece_side,
)


def test_initial_board_red_at_bottom() -> None:
    board = get_standard_initial_board(red_at_bottom=True)
    assert len(board) == 10
    assert all(len(row) == 9 for row in board)

    piece_count = sum(1 for r in range(10) for c in range(9) if board[r][c] is not None)
    assert piece_count == 32

    assert board[0][0] == "Black-Chariot"
    assert board[0][4] == "Black-General"
    assert board[2][1] == "Black-Cannon"
    assert board[3][0] == "Black-Soldier"

    assert board[9][0] == "Red-Chariot"
    assert board[9][4] == "Red-General"
    assert board[7][7] == "Red-Cannon"
    assert board[6][8] == "Red-Soldier"

    assert create_initial_board() == board


def test_initial_board_red_at_top() -> None:
    board = get_standard_initial_board(red_at_bottom=False)
    assert board[0][4] == "Red-General"
    assert board[9][4] == "Black-General"
    assert board[2][1] == "Red-Cannon"
    assert board[7][7] == "Black-Cannon"
    assert board[3][4] == "Red-Soldier"
    assert board[6][4] == "Black-Soldier"


@pytest.mark.parametrize(
    ("piece", "from_pos", "to_pos", "expected"),
    [
        # Xe & Pháo: đi thẳng ngang hoặc dọc
        ("Red-Chariot", (9, 0), (5, 0), True),
        ("Red-Chariot", (9, 0), (9, 4), True),
        ("Red-Chariot", (9, 0), (8, 1), False),
        ("Black-Cannon", (2, 1), (2, 4), True),
        ("Black-Cannon", (2, 1), (4, 3), False),
        # Mã: hình chữ L (2x1 hoặc 1x2)
        ("Red-Horse", (9, 1), (7, 2), True),
        ("Red-Horse", (9, 1), (8, 3), True),
        ("Red-Horse", (9, 1), (7, 1), False),
        # Tượng: điền (2x2)
        ("Red-Elephant", (9, 2), (7, 4), True),
        ("Red-Elephant", (9, 2), (8, 3), False),
        # Sĩ: chéo 1 ô (1x1)
        ("Black-Guard", (0, 3), (1, 4), True),
        ("Black-Guard", (0, 3), (1, 3), False),
        # Tướng & Tốt: 1 bước ngang hoặc dọc
        ("Red-General", (9, 4), (8, 4), True),
        ("Red-General", (9, 4), (8, 5), False),
        ("Red-Soldier", (6, 2), (5, 2), True),
        ("Red-Soldier", (4, 2), (4, 3), True),
        ("Red-Soldier", (6, 2), (4, 2), False),
    ],
)
def test_is_plausible_move(
    piece: str,
    from_pos: tuple[int, int],
    to_pos: tuple[int, int],
    expected: bool,
) -> None:
    assert is_plausible_move(piece, from_pos, to_pos) is expected


def test_swap_piece_side() -> None:
    assert swap_piece_side("Red-Cannon") == "Black-Cannon"
    assert swap_piece_side("Black-General") == "Red-General"
    assert swap_piece_side("Unknown") == "Unknown"
