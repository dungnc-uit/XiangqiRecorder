"""Unit tests cho xiangqi_recorder.board.recorder.MoveRecorder."""

from __future__ import annotations

from pathlib import Path

from xiangqi_recorder.board.notation import log_file_to_uci
from xiangqi_recorder.board.recorder import MoveRecorder
from xiangqi_recorder.board.rules import BoardMatrix


def test_recorder_initializes_header_and_fills_starting_board(
    tmp_path: Path, initial_board_red_bottom: BoardMatrix
) -> None:
    log_path = tmp_path / "logs" / "game.txt"
    recorder = MoveRecorder(
        log_path=log_path,
        stable_required=2,
        red_at_bottom=True,
        header_tag="RIC-CNN",
    )

    assert log_path.exists()
    header = log_path.read_text(encoding="utf-8")
    assert "BIÊN BẢN VÁN CỜ TƯỚNG - RIC-CNN" in header
    assert "Đỏ dưới - Đen trên" in header

    # Giả lập frame đầu bị thiếu 1 quân và sai nhãn 1 quân
    noisy_init = [row[:] for row in initial_board_red_bottom]
    noisy_init[9][0] = None
    noisy_init[7][7] = "Red-Soldier"

    # Frame 1: chưa đủ stable_required=2
    assert recorder.update(noisy_init) is None
    assert recorder.committed_board is None

    # Frame 2: khóa bàn cờ ban đầu và tự bù/sửa về 32 quân chuẩn
    assert recorder.update(noisy_init) is None
    assert recorder.committed_board == initial_board_red_bottom


def test_recorder_init_without_fix_init_board(
    tmp_path: Path, initial_board_red_bottom: BoardMatrix
) -> None:
    log_path = tmp_path / "game_raw_init.txt"
    recorder = MoveRecorder(
        log_path=log_path,
        stable_required=1,
        red_at_bottom=True,
        fix_config={"fix_init_board": False},
    )
    partial = [row[:] for row in initial_board_red_bottom]
    partial[9][0] = None

    recorder.update(partial)
    assert recorder.committed_board is not None
    assert recorder.committed_board[9][0] is None


def test_recorder_tracks_moves_and_exports_valid_uci(
    tmp_path: Path, initial_board_red_bottom: BoardMatrix, clone_and_move
) -> None:
    log_path = tmp_path / "opening.txt"
    recorder = MoveRecorder(log_path=log_path, stable_required=2, red_at_bottom=True)

    # Khóa bàn cờ khởi đầu (2 frame ổn định)
    recorder.update(initial_board_red_bottom)
    recorder.update(initial_board_red_bottom)
    assert recorder.committed_board is not None

    # Nước 1: Đỏ P2.5 (h2e2)
    b1 = clone_and_move(initial_board_red_bottom, [((7, 7), (7, 4))])
    assert recorder.update(b1) is None  # mới 1 frame
    moves1 = recorder.update(b1)
    assert moves1 is not None and len(moves1) == 1
    assert recorder.expected_side == "Black"

    # Nước 2: Đen M8+7 (h9g7) nhưng bị nhận sót 1 quân ở (0, 0)
    b2 = clone_and_move(b1, [((0, 7), (2, 6))])
    b2_missing = [row[:] for row in b2]
    b2_missing[0][0] = None
    assert recorder.update(b2_missing) is None
    moves2 = recorder.update(b2_missing)
    assert moves2 is not None and len(moves2) == 1
    assert recorder.expected_side == "Red"
    # Incremental update phải giữ nguyên quân (0, 0) bị nhận diện sót
    assert recorder.committed_board[0][0] == "Black-Chariot"

    # Nước 3: Đỏ M2+3 (h0g2)
    b3 = clone_and_move(b2, [((9, 7), (7, 6))])
    recorder.update(b3)
    moves3 = recorder.update(b3)
    assert moves3 is not None and len(moves3) == 1

    assert len(recorder.moves_history) == 3
    assert log_file_to_uci(log_path, show_corrections=False) == "h2e2 h9g7 h0g2"


def test_recorder_controls_toggles_and_force_sync(
    tmp_path: Path, initial_board_red_bottom: BoardMatrix
) -> None:
    recorder = MoveRecorder(
        log_path=tmp_path / "ctrl.txt", stable_required=2, red_at_bottom=True
    )

    recorder.toggle_orientation()
    assert recorder.red_at_bottom is False

    recorder.toggle_fix_feature("fix_init_board")
    assert recorder.fix_config["fix_init_board"] is False

    recorder.toggle_all_fixes()
    assert all(v is False for v in recorder.fix_config.values())
    recorder.toggle_all_fixes()
    assert all(v is True for v in recorder.fix_config.values())

    recorder.force_sync_board(initial_board_red_bottom)
    assert recorder.committed_board == initial_board_red_bottom
    assert recorder.candidate_board is None
    assert recorder.candidate_count == 0
