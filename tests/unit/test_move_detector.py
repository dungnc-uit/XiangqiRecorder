"""Unit tests cho xiangqi_recorder.board.move_detector."""

from __future__ import annotations

from xiangqi_recorder.board.move_detector import detect_moves_between_boards
from xiangqi_recorder.board.rules import BoardMatrix
from xiangqi_recorder.config import AutoFixConfig


def test_detect_single_normal_move(
    initial_board_red_bottom: BoardMatrix, clone_and_move
) -> None:
    next_board = clone_and_move(initial_board_red_bottom, [((7, 7), (7, 4))])
    moves = detect_moves_between_boards(
        initial_board_red_bottom, next_board, red_at_bottom=True
    )
    assert len(moves) == 1
    m = moves[0]
    assert m["side"] == "Đỏ"
    assert m["side_en"] == "Red"
    assert m["piece"] == "Red-Cannon"
    assert m["from"] == (7, 7)
    assert m["to"] == (7, 4)
    assert m["captured"] is None
    assert m["notation"] == "P2.5"
    assert m["is_recovered"] is False
    assert m["corrected_from_label"] is None


def test_detect_capture_move(
    initial_board_red_bottom: BoardMatrix, clone_and_move
) -> None:
    # Đặt Pháo Đỏ ăn Tốt Đen ở (3, 4) sau khi đã vào lộ 5 (7, 4)
    mid_board = clone_and_move(initial_board_red_bottom, [((7, 7), (7, 4))])
    after_cap = clone_and_move(mid_board, [((7, 4), (3, 4))])

    moves = detect_moves_between_boards(mid_board, after_cap, red_at_bottom=True)
    assert len(moves) == 1
    assert moves[0]["captured"] == "Black-Soldier"
    assert moves[0]["notation"] == "P5+4"


def test_fix_wrong_label_on_move(
    initial_board_red_bottom: BoardMatrix, clone_and_move
) -> None:
    next_board = clone_and_move(initial_board_red_bottom, [((7, 7), (7, 4))])
    # Giả lập model nhận nhầm Pháo Đỏ vừa đi thành Tốt Đỏ
    next_board[7][4] = "Red-Soldier"

    # Khi BẬT fix_wrong_label_move -> tự sửa về Red-Cannon
    moves_fixed = detect_moves_between_boards(
        initial_board_red_bottom,
        next_board,
        red_at_bottom=True,
        fix_config=AutoFixConfig(fix_wrong_label_move=True),
    )
    assert len(moves_fixed) == 1
    assert moves_fixed[0]["piece"] == "Red-Cannon"
    assert moves_fixed[0]["corrected_from_label"] == "Red-Soldier"
    assert moves_fixed[0]["notation"] == "P2.5"

    # Khi TẮT fix_wrong_label_move -> không ghép được nước đi
    moves_strict = detect_moves_between_boards(
        initial_board_red_bottom,
        next_board,
        red_at_bottom=True,
        fix_config=AutoFixConfig(fix_wrong_label_move=False),
    )
    assert moves_strict == []


def test_stationary_same_color_label_flicker_ignored(
    initial_board_red_bottom: BoardMatrix, clone_and_move
) -> None:
    next_board = clone_and_move(initial_board_red_bottom, [((7, 7), (7, 4))])
    # Một quân Đỏ khác đứng yên ở (9, 0) bị nhấp nháy nhãn từ Xe sang Pháo
    next_board[9][0] = "Red-Cannon"

    moves = detect_moves_between_boards(
        initial_board_red_bottom,
        next_board,
        red_at_bottom=True,
        fix_config={"fix_wrong_label_move": True},
    )
    assert len(moves) == 1
    assert moves[0]["notation"] == "P2.5"


def test_fix_missing_pieces_flag(
    initial_board_red_bottom: BoardMatrix, clone_and_move
) -> None:
    next_board = clone_and_move(initial_board_red_bottom, [((7, 7), (7, 4))])
    # Giả lập model nhận diện sót Xe Đen ở (0, 0)
    next_board[0][0] = None

    # BẬT fix_missing_pieces -> vẫn ghi nhận nước P2.5 và báo ignored_missing
    moves_ok = detect_moves_between_boards(
        initial_board_red_bottom,
        next_board,
        red_at_bottom=True,
        fix_config={"fix_missing_pieces": True},
    )
    assert len(moves_ok) == 1
    assert moves_ok[0]["notation"] == "P2.5"
    assert (0, 0, "Black-Chariot") in moves_ok[0]["ignored_missing"]

    # TẮT fix_missing_pieces -> từ chối khung hình thiếu quân
    moves_blocked = detect_moves_between_boards(
        initial_board_red_bottom,
        next_board,
        red_at_bottom=True,
        fix_config={"fix_missing_pieces": False},
    )
    assert moves_blocked == []


def test_fix_multi_move_recovery_and_expected_side_order(
    initial_board_red_bottom: BoardMatrix, clone_and_move
) -> None:
    # Cả Đỏ (P2.5) và Đen (M8+7) cùng di chuyển giữa 2 frame liên tiếp
    next_board = clone_and_move(
        initial_board_red_bottom, [((7, 7), (7, 4)), ((0, 7), (2, 6))]
    )

    # expected_side="Red" -> nước Đỏ xếp trước và gắn cờ is_recovered=True
    moves = detect_moves_between_boards(
        initial_board_red_bottom,
        next_board,
        red_at_bottom=True,
        fix_config={"fix_multi_move_recovery": True},
        expected_side="Red",
    )
    assert len(moves) == 2
    assert moves[0]["side_en"] == "Red"
    assert moves[0]["notation"] == "P2.5"
    assert moves[0]["is_recovered"] is True
    assert moves[1]["side_en"] == "Black"
    assert moves[1]["notation"] == "M8+7"
    assert moves[1]["is_recovered"] is False

    # TẮT fix_multi_move_recovery -> bỏ qua
    moves_disabled = detect_moves_between_boards(
        initial_board_red_bottom,
        next_board,
        red_at_bottom=True,
        fix_config={"fix_multi_move_recovery": False},
        expected_side="Red",
    )
    assert moves_disabled == []
