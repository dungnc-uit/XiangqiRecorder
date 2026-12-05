"""Quản lý trạng thái ổn định bàn cờ và ghi biên bản ván đấu."""

from __future__ import annotations

import datetime
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from xiangqi_recorder.board.move_detector import detect_moves_between_boards
from xiangqi_recorder.board.rules import BoardMatrix, get_standard_initial_board
from xiangqi_recorder.config import AutoFixConfig
from xiangqi_recorder.constants import (
    BOARD_COLS,
    BOARD_ROWS,
    DEFAULT_AUTO_FIX_CONFIG,
    DEFAULT_STABLE_FRAMES_REQUIRED,
    PIECE_SHORT_MAP,
)


class MoveRecorder:
    """Theo dõi trạng thái bàn cờ qua nhiều khung hình và tự động ghi biên bản."""

    def __init__(
        self,
        log_path: str | Path,
        stable_required: int = DEFAULT_STABLE_FRAMES_REQUIRED,
        red_at_bottom: bool = True,
        fix_config: AutoFixConfig | Mapping[str, bool] | None = None,
        header_tag: str = "",
    ) -> None:
        self.log_path = Path(log_path)
        self.stable_required = stable_required
        self.red_at_bottom = red_at_bottom
        if isinstance(fix_config, AutoFixConfig):
            self.fix_config = fix_config.to_dict()
        elif fix_config is not None:
            merged = dict(DEFAULT_AUTO_FIX_CONFIG)
            merged.update(fix_config)
            self.fix_config = merged
        else:
            self.fix_config = dict(DEFAULT_AUTO_FIX_CONFIG)

        self.committed_board: BoardMatrix | None = None
        self.candidate_board: BoardMatrix | None = None
        self.candidate_count = 0
        self.moves_history: list[dict[str, Any]] = []
        self.expected_side = "Red"

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", encoding="utf-8") as f:
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            side_desc = "Đỏ dưới - Đen trên" if red_at_bottom else "Đỏ trên - Đen dưới"
            tag_suffix = f" - {header_tag}" if header_tag else ""
            f.write(
                f"=== BIÊN BẢN VÁN CỜ TƯỚNG{tag_suffix} ({now_str} | {side_desc}) ===\n\n"
            )

    def _init_starting_board(self, current_board: BoardMatrix) -> None:
        if not self.fix_config["fix_init_board"]:
            self.committed_board = [row[:] for row in current_board]
            piece_count = sum(
                1
                for r in range(BOARD_ROWS)
                for c in range(BOARD_COLS)
                if current_board[r][c]
            )
            print(f"[HỆ THỐNG] Đã khóa bàn cờ ban đầu ({piece_count} quân).")
            return

        std_board = get_standard_initial_board(self.red_at_bottom)
        filled_board = [row[:] for row in current_board]
        filled_list: list[str] = []
        fixed_labels: list[str] = []

        for r in range(BOARD_ROWS):
            for c in range(BOARD_COLS):
                if std_board[r][c] is not None:
                    if filled_board[r][c] is None:
                        filled_board[r][c] = std_board[r][c]
                        filled_list.append(
                            f"{PIECE_SHORT_MAP.get(std_board[r][c], '')}({r},{c})"
                        )
                    elif filled_board[r][c] != std_board[r][c]:
                        old_short = PIECE_SHORT_MAP.get(
                            filled_board[r][c], str(filled_board[r][c])
                        )
                        new_short = PIECE_SHORT_MAP.get(
                            std_board[r][c], str(std_board[r][c])
                        )
                        filled_board[r][c] = std_board[r][c]
                        fixed_labels.append(f"{old_short}->{new_short}({r},{c})")

        self.committed_board = filled_board
        if filled_list:
            print(
                f"[SỬA KHỞI ĐẦU] Bù {len(filled_list)} quân thiếu: {', '.join(filled_list)}"
            )
        if fixed_labels:
            print(
                f"[SỬA KHỞI ĐẦU] Sửa {len(fixed_labels)} quân sai nhãn: {', '.join(fixed_labels)}"
            )
        if not filled_list and not fixed_labels:
            print("[HỆ THỐNG] Đã khóa bàn cờ ban đầu đủ 32 quân chuẩn.")

    def update(self, current_board: BoardMatrix) -> list[dict[str, Any]] | None:
        if self.committed_board is not None and current_board == self.committed_board:
            self.candidate_board = None
            self.candidate_count = 0
            return None

        if current_board == self.candidate_board:
            self.candidate_count += 1
        else:
            self.candidate_board = [row[:] for row in current_board]
            self.candidate_count = 1

        if self.candidate_count >= self.stable_required:
            if self.committed_board is None:
                piece_count = sum(
                    1
                    for r in range(BOARD_ROWS)
                    for c in range(BOARD_COLS)
                    if current_board[r][c]
                )
                if piece_count >= 2:
                    self._init_starting_board(current_board)
                    self.candidate_board = None
                    self.candidate_count = 0
                return None

            moves = detect_moves_between_boards(
                self.committed_board,
                current_board,
                self.red_at_bottom,
                self.fix_config,
                self.expected_side,
            )

            if moves:
                use_incremental = (
                    self.fix_config["fix_missing_pieces"]
                    or self.fix_config["fix_wrong_label_move"]
                )
                for move_info in moves:
                    if use_incremental:
                        r1, c1 = move_info["from"]
                        r2, c2 = move_info["to"]
                        self.committed_board[r1][c1] = None
                        self.committed_board[r2][c2] = move_info["piece"]
                    else:
                        self.committed_board = [row[:] for row in current_board]

                    self.moves_history.append(move_info)
                    self._write_log(move_info)
                    self.expected_side = (
                        "Black" if move_info["side_en"] == "Red" else "Red"
                    )

                self.candidate_board = None
                self.candidate_count = 0
                return moves

        return None

    def _write_log(self, move_info: dict[str, Any]) -> None:
        move_idx = len(self.moves_history)
        turn_num = (move_idx + 1) // 2
        cap_str = (
            f" (ăn {PIECE_SHORT_MAP.get(move_info['captured'], '')})"
            if move_info["captured"]
            else ""
        )
        rec_tag = " [GHI BÙ]" if move_info.get("is_recovered") else ""
        fix_tag = ""
        if move_info.get("corrected_from_label"):
            wrong_s = PIECE_SHORT_MAP.get(move_info["corrected_from_label"], "")
            true_s = PIECE_SHORT_MAP.get(move_info["piece"], "")
            fix_tag = f" [SỬA NHÃN: {wrong_s}->{true_s}]"

        log_line = (
            f"Nước {move_idx:02d} | Lượt {turn_num:02d} ({move_info['side']:<3}): "
            f"{move_info['notation']:<6} | Từ {move_info['from']} -> "
            f"{move_info['to']}{cap_str}{rec_tag}{fix_tag}"
        )
        print(f"[GHI NHẬN] {log_line}")

        if move_info["ignored_missing"]:
            missed_str = ", ".join(
                f"{PIECE_SHORT_MAP.get(p, '')}({r},{c})"
                for r, c, p in move_info["ignored_missing"]
            )
            print(f"   -> [GIỮ QUÂN SÓT] {missed_str}")

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(log_line + "\n")

    def force_sync_board(self, current_board: BoardMatrix) -> None:
        self.committed_board = [row[:] for row in current_board]
        self.candidate_board = None
        self.candidate_count = 0
        print("[HỆ THỐNG] Đã đồng bộ lại trạng thái bàn cờ hiện tại làm mốc mới.")

    def toggle_orientation(self) -> None:
        self.red_at_bottom = not self.red_at_bottom
        side_desc = (
            "Đỏ DƯỚI - Đen TRÊN" if self.red_at_bottom else "Đỏ TRÊN - Đen DƯỚI"
        )
        print(f"[HỆ THỐNG] Đã đổi chiều bàn cờ sang: {side_desc}")

    def toggle_fix_feature(self, key_name: str) -> None:
        self.fix_config[key_name] = not self.fix_config[key_name]
        state = "BẬT" if self.fix_config[key_name] else "TẮT"
        print(f"[TÙY CHỌN SỬA LỖI] {key_name}: {state}")

    def toggle_all_fixes(self) -> None:
        new_state = not any(self.fix_config.values())
        for k in self.fix_config:
            self.fix_config[k] = new_state
        print(f"[TÙY CHỌN SỬA LỖI] Tất cả tính năng: {'BẬT' if new_state else 'TẮT'}")
