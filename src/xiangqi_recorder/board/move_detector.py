"""Suy luận nước đi giữa hai trạng thái bàn cờ 10x9 kèm cơ chế tự sửa lỗi."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from xiangqi_recorder.board.notation import format_xiangqi_notation
from xiangqi_recorder.board.rules import BoardMatrix, is_plausible_move
from xiangqi_recorder.config import AutoFixConfig
from xiangqi_recorder.constants import BOARD_COLS, BOARD_ROWS, DEFAULT_AUTO_FIX_CONFIG


def _normalize_fix_config(
    fix_config: AutoFixConfig | Mapping[str, bool] | None,
) -> dict[str, bool]:
    if fix_config is None:
        return dict(DEFAULT_AUTO_FIX_CONFIG)
    if isinstance(fix_config, AutoFixConfig):
        return fix_config.to_dict()
    merged = dict(DEFAULT_AUTO_FIX_CONFIG)
    merged.update(fix_config)
    return merged


def detect_moves_between_boards(
    prev_board: BoardMatrix,
    curr_board: BoardMatrix,
    red_at_bottom: bool = True,
    fix_config: AutoFixConfig | Mapping[str, bool] | None = None,
    expected_side: str = "Red",
) -> list[dict[str, Any]]:
    """Phát hiện một hoặc nhiều nước đi hợp lệ giữa bàn cờ trước và bàn cờ hiện tại."""
    cfg = _normalize_fix_config(fix_config)

    from_cells: list[tuple[int, int, str]] = []
    to_cells: list[tuple[int, int, str, str | None]] = []

    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            p_old = prev_board[r][c]
            p_new = curr_board[r][c]
            if p_old == p_new:
                continue

            if p_old is not None and p_new is None:
                from_cells.append((r, c, p_old))
            elif p_old is None and p_new is not None:
                to_cells.append((r, c, p_new, None))
            elif p_old is not None and p_new is not None:
                # Nếu cùng màu ở cùng 1 ô -> quân đứng yên bị nhận sai nhãn
                if p_old.split("-")[0] == p_new.split("-")[0]:
                    if cfg["fix_wrong_label_move"]:
                        continue  # Bỏ qua nhiễu nhãn tại chỗ
                to_cells.append((r, c, p_new, p_old))

    if not to_cells or not from_cells:
        return []

    matched_pairs: list[dict[str, Any]] = []
    used_from_indices: set[int] = set()
    used_to_indices: set[int] = set()

    # --- VÒNG 1: Ưu tiên ghép cặp ĐÚNG NHÃN ---
    for to_idx, (r2, c2, piece_landed, captured_piece) in enumerate(to_cells):
        if (
            captured_piece is not None
            and piece_landed.split("-")[0] == captured_piece.split("-")[0]
        ):
            continue

        candidates = [
            idx
            for idx, (r1, c1, p_old) in enumerate(from_cells)
            if idx not in used_from_indices
            and p_old == piece_landed
            and is_plausible_move(p_old, (r1, c1), (r2, c2))
        ]

        if len(candidates) == 1:
            from_idx = candidates[0]
            used_from_indices.add(from_idx)
            used_to_indices.add(to_idx)
            r1, c1, piece_moved = from_cells[from_idx]
            matched_pairs.append(
                {
                    "side_en": piece_moved.split("-")[0],
                    "piece": piece_moved,
                    "from": (r1, c1),
                    "to": (r2, c2),
                    "captured": captured_piece,
                    "corrected_from_label": None,
                }
            )

    # --- VÒNG 2: Sửa nhãn sai khi di chuyển (nếu bật fix_wrong_label_move) ---
    if cfg["fix_wrong_label_move"]:
        for to_idx, (r2, c2, piece_landed, captured_piece) in enumerate(to_cells):
            if to_idx in used_to_indices:
                continue
            if (
                captured_piece is not None
                and piece_landed.split("-")[0] == captured_piece.split("-")[0]
            ):
                continue

            landed_side = piece_landed.split("-")[0]
            candidates = [
                idx
                for idx, (r1, c1, p_old) in enumerate(from_cells)
                if idx not in used_from_indices
                and p_old.split("-")[0] == landed_side
                and is_plausible_move(p_old, (r1, c1), (r2, c2))
            ]

            if len(candidates) == 1:
                from_idx = candidates[0]
                used_from_indices.add(from_idx)
                used_to_indices.add(to_idx)
                r1, c1, piece_moved = from_cells[from_idx]
                matched_pairs.append(
                    {
                        "side_en": piece_moved.split("-")[0],
                        "piece": piece_moved,  # Tin tưởng nhãn gốc
                        "from": (r1, c1),
                        "to": (r2, c2),
                        "captured": captured_piece,
                        "corrected_from_label": piece_landed,
                    }
                )

    if not matched_pairs:
        return []

    ignored_missing = [
        from_cells[i] for i in range(len(from_cells)) if i not in used_from_indices
    ]
    if not cfg["fix_missing_pieces"] and ignored_missing:
        return []
    if not cfg["fix_multi_move_recovery"] and len(matched_pairs) > 1:
        return []

    matched_pairs.sort(key=lambda m: 0 if m["side_en"] == expected_side else 1)

    temp_board = [row[:] for row in prev_board]
    results: list[dict[str, Any]] = []
    is_multi_recovery = len(matched_pairs) > 1

    for i, m in enumerate(matched_pairs):
        r1, c1 = m["from"]
        r2, c2 = m["to"]
        notation = format_xiangqi_notation(
            temp_board, (r1, c1), (r2, c2), m["piece"], red_at_bottom
        )
        temp_board[r1][c1] = None
        temp_board[r2][c2] = m["piece"]

        results.append(
            {
                "side": "Đỏ" if m["side_en"] == "Red" else "Đen",
                "side_en": m["side_en"],
                "piece": m["piece"],
                "from": (r1, c1),
                "to": (r2, c2),
                "captured": m["captured"],
                "notation": notation,
                "ignored_missing": (
                    ignored_missing if i == len(matched_pairs) - 1 else []
                ),
                "is_recovered": is_multi_recovery and i == 0,
                "corrected_from_label": m["corrected_from_label"],
            }
        )

    return results
