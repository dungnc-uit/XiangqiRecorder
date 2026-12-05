"""Unit tests cho xiangqi_recorder.board.notation (ký hiệu VN & UCI)."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from xiangqi_recorder.board.notation import (
    compare_uci_moves,
    diff_uci_moves,
    format_xiangqi_notation,
    load_uci_file,
    log_file_to_uci,
    log_to_uci,
    parse_vn_notation_to_rc,
    rc_to_uci,
    save_uci_to_log_file,
    uci_to_log,
    uci_to_rc,
)
from xiangqi_recorder.board.rules import BoardMatrix


def test_rc_uci_roundtrip() -> None:
    assert rc_to_uci(7, 7) == "h2"
    assert uci_to_rc("h2") == (7, 7)
    assert rc_to_uci(0, 0) == "a9"
    assert uci_to_rc("a9") == (0, 0)
    assert rc_to_uci(9, 8) == "i0"
    assert uci_to_rc("i0") == (9, 8)


def test_format_xiangqi_notation_basic_moves(
    initial_board_red_bottom: BoardMatrix,
) -> None:
    # Pháo 2 bình 5 (Red ở dưới): (7, 7) -> (7, 4)
    assert (
        format_xiangqi_notation(
            initial_board_red_bottom, (7, 7), (7, 4), "Red-Cannon", red_at_bottom=True
        )
        == "P2.5"
    )
    # Mã 8 tiến 7 (Black ở trên): (0, 7) -> (2, 6)
    assert (
        format_xiangqi_notation(
            initial_board_red_bottom, (0, 7), (2, 6), "Black-Horse", red_at_bottom=True
        )
        == "M8+7"
    )
    # Xe 1 tiến 1 (Red ở dưới): (9, 8) -> (8, 8)
    assert (
        format_xiangqi_notation(
            initial_board_red_bottom, (9, 8), (8, 8), "Red-Chariot", red_at_bottom=True
        )
        == "X1+1"
    )


def test_format_xiangqi_notation_same_file_disambiguation() -> None:
    board: BoardMatrix = [[None for _ in range(9)] for _ in range(10)]
    # Hai Xe Đỏ cùng lộ 1 (c=8) khi Đỏ ở dưới: hàng 5 là trước (t), hàng 8 là sau (s)
    board[5][8] = "Red-Chariot"
    board[8][8] = "Red-Chariot"
    assert (
        format_xiangqi_notation(board, (5, 8), (3, 8), "Red-Chariot", red_at_bottom=True)
        == "Xt+2"
    )
    assert (
        format_xiangqi_notation(board, (8, 8), (9, 8), "Red-Chariot", red_at_bottom=True)
        == "Xs-1"
    )


def test_format_xiangqi_notation_red_at_top(
    initial_board_red_top: BoardMatrix,
) -> None:
    # Khi Đỏ ở trên (hàng 0..4), Pháo Đỏ lộ 2 nằm tại (2, 1), bình 5 sang (2, 4)
    assert (
        format_xiangqi_notation(
            initial_board_red_top, (2, 1), (2, 4), "Red-Cannon", red_at_bottom=False
        )
        == "P2.5"
    )


def test_uci_log_roundtrip_standard() -> None:
    sample_uci = "h2e2 h9g7 h0g2 i9h9 i0h0 b9c7 c3c4 g6g5 b0c2 h7e7"
    log_text = uci_to_log(
        sample_uci,
        red_at_bottom=True,
        black_first=False,
        timestamp=datetime.datetime(2026, 1, 1, 12, 0, 0),
    )
    assert "Đỏ dưới - Đen trên" in log_text
    assert "P2.5" in log_text
    assert log_to_uci(log_text) == sample_uci


def test_uci_log_roundtrip_black_first_and_red_top() -> None:
    sample_uci = "h2e2 h9g7 b2e2 b9c7"
    log_text = uci_to_log(sample_uci, red_at_bottom=False, black_first=True)
    assert "Đỏ trên - Đen dưới | Đen đi trước" in log_text
    assert "(Đen):" in log_text
    assert log_to_uci(log_text, black_first=True) == sample_uci


def test_log_to_uci_extracts_correction_tags() -> None:
    log_text = (
        "=== BIÊN BẢN VÁN CỜ TƯỚNG (2026-01-01 00:00:00 | Đỏ dưới - Đen trên) ===\n\n"
        "Nước 01 | Lượt 01 (Đỏ ): P2.5   | Từ (7, 7) -> (7, 4) [SỬA NHÃN: rB->rP]\n"
        "Nước 02 | Lượt 01 (Đen): M8+7   | Từ (0, 7) -> (2, 6) [GHI BÙ]\n"
    )
    uci, notes = log_to_uci(log_text, return_stats=True)
    assert uci == "h2e2 h9g7"
    assert len(notes) == 2
    assert "SỬA NHÃN: rB->rP" in notes[0]
    assert "GHI BÙ" in notes[1]


def test_log_to_uci_fallback_bare_tokens() -> None:
    assert log_to_uci("P2.5 M8+7 M2+3") == "h2e2 h9g7 h0g2"


def test_parse_vn_notation_invalid_raises(
    initial_board_red_bottom: BoardMatrix,
) -> None:
    with pytest.raises(ValueError):
        parse_vn_notation_to_rc(initial_board_red_bottom, "INVALID", "Red")
    with pytest.raises(ValueError):
        # Không có Xe Đỏ nào ở lộ 5
        parse_vn_notation_to_rc(initial_board_red_bottom, "X5+1", "Red")


def test_diff_and_compare_uci_moves() -> None:
    exp = "h2e2 h9g7 h0g2 i9h9"
    assert compare_uci_moves(exp, exp, verbose=False) == []

    # Thay thế nước 2, thiếu nước 4, dư 1 nước ở cuối
    act = "h2e2 b9c7 h0g2 b0c2"
    stats = diff_uci_moves(exp, act)
    assert stats["total"] == 4
    assert stats["matched_count"] == 2
    assert stats["accuracy"] == pytest.approx(50.0)
    assert len(stats["errors"]) == 2
    assert any("[SAI]" in err for err in stats["errors"])


def test_uci_and_log_file_io(tmp_path: Path) -> None:
    sample_uci = "h2e2 h9g7 h0g2"
    uci_file = tmp_path / "baseline.txt"
    uci_file.write_text("h2e2  h9g7\nh0g2\n", encoding="utf-8")
    assert load_uci_file(uci_file) == sample_uci

    log_file = tmp_path / "out" / "game.txt"
    save_uci_to_log_file(sample_uci, log_file)
    assert log_file_to_uci(log_file, show_corrections=False) == sample_uci
