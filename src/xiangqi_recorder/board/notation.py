"""Chuyển đổi và đối chiếu ký hiệu cờ tướng Việt Nam, file biên bản và chuẩn UCI."""

from __future__ import annotations

import datetime
import difflib
import os
import re
from pathlib import Path
from typing import Any

from xiangqi_recorder.board.rules import (
    BoardMatrix,
    Position,
    create_initial_board,
    swap_piece_side,
)
from xiangqi_recorder.constants import (
    BOARD_COLS,
    BOARD_ROWS,
    CHAR_TO_PIECE_MAP,
    PIECE_CHAR_MAP,
    PIECE_SHORT_MAP,
)


def rc_to_uci(r: int, c: int) -> str:
    """Chuyển tọa độ mảng (row, col) -> chuỗi UCI (VD: (7, 7) -> 'h2')."""
    file_char = chr(ord("a") + c)
    rank_num = 9 - r
    return f"{file_char}{rank_num}"


def uci_to_rc(sq: str) -> Position:
    """Chuyển ô UCI -> tọa độ mảng (row, col) (VD: 'h2' -> (7, 7))."""
    c = ord(sq[0].lower()) - ord("a")
    r = 9 - int(sq[1])
    return r, c


def format_xiangqi_notation(
    board_before: BoardMatrix,
    from_pos: Position,
    to_pos: Position,
    piece_name: str,
    red_at_bottom: bool = True,
) -> str:
    """Dịch nước đi (r1, c1) -> (r2, c2) sang ký hiệu cờ tướng Việt Nam."""
    r1, c1 = from_pos
    r2, c2 = to_pos
    side, p_type = piece_name.split("-")
    char_code = PIECE_CHAR_MAP[p_type]

    is_moving_side_at_bottom = (side == "Red" and red_at_bottom) or (
        side == "Black" and not red_at_bottom
    )

    if is_moving_side_at_bottom:
        file_from, file_to = 9 - c1, 9 - c2
        row_diff = r1 - r2
    else:
        file_from, file_to = c1 + 1, c2 + 1
        row_diff = r2 - r1

    same_col_rows = [
        r for r in range(BOARD_ROWS) if board_before[r][c1] == piece_name and r != r1
    ]
    prefix = char_code
    if same_col_rows:
        other_r = same_col_rows[0]
        if is_moving_side_at_bottom:
            prefix += "t" if r1 < other_r else "s"
        else:
            prefix += "t" if r1 > other_r else "s"
    else:
        prefix += str(file_from)

    if row_diff == 0:
        action, target = ".", str(file_to)
    else:
        action = "+" if row_diff > 0 else "-"
        if p_type in ("Chariot", "Cannon", "General", "Soldier"):
            target = str(abs(row_diff))
        else:
            target = str(file_to)

    return f"{prefix}{action}{target}"


def format_vn_notation(
    board: BoardMatrix, from_pos: Position, to_pos: Position, piece_name: str
) -> str:
    """Dịch nước đi sang ký hiệu cờ tướng Việt Nam theo hệ tọa độ chuẩn (Đỏ ở dưới)."""
    return format_xiangqi_notation(
        board, from_pos, to_pos, piece_name, red_at_bottom=True
    )


def uci_to_log(
    uci_string: str,
    red_at_bottom: bool = True,
    black_first: bool = False,
    timestamp: datetime.datetime | None = None,
) -> str:
    """Chuyển chuỗi UCI sang nội dung file log chuẩn của chương trình.

    Args:
        uci_string: Chuỗi nước đi UCI.
        red_at_bottom: True nếu phe đi trước ở dưới (hàng 9), False nếu ở trên.
        black_first: True nếu muốn xuất biên bản theo dạng quân Đen đi trước
                     (nước của Red trong UCI sẽ ghi là Đen).
        timestamp: Thời điểm ghi header (mặc định dùng thời gian hiện tại).
    """
    board = create_initial_board()
    uci_moves = uci_string.strip().split()

    now_str = (timestamp or datetime.datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    side_desc = "Đỏ dưới - Đen trên" if red_at_bottom else "Đỏ trên - Đen dưới"
    first_desc = " | Đen đi trước" if black_first else ""
    lines = [
        f"=== BIÊN BẢN VÁN CỜ TƯỚNG ({now_str} | {side_desc}{first_desc}) ===",
        "",
    ]

    for idx, uci in enumerate(uci_moves, start=1):
        if len(uci) != 4:
            raise ValueError(f"Nước đi UCI không hợp lệ tại vị trí {idx}: '{uci}'")

        r1, c1 = uci_to_rc(uci[:2])
        r2, c2 = uci_to_rc(uci[2:])

        piece = board[r1][c1]
        if piece is None:
            raise ValueError(
                f"Lỗi tại nước {idx} ({uci}): Ô xuất phát {uci[:2]} không có quân!"
            )

        captured = board[r2][c2]
        notation = format_vn_notation(board, (r1, c1), (r2, c2), piece)

        board[r1][c1] = None
        board[r2][c2] = piece

        disp_from = (r1, c1) if red_at_bottom else (9 - r1, 8 - c1)
        disp_to = (r2, c2) if red_at_bottom else (9 - r2, 8 - c2)

        turn_num = (idx + 1) // 2
        if black_first:
            side_vn = "Đen" if piece.startswith("Red") else "Đỏ"
            disp_captured = swap_piece_side(captured) if captured else None
        else:
            side_vn = "Đỏ" if piece.startswith("Red") else "Đen"
            disp_captured = captured

        cap_str = f" (ăn {PIECE_SHORT_MAP[disp_captured]})" if disp_captured else ""

        log_line = (
            f"Nước {idx:02d} | Lượt {turn_num:02d} ({side_vn:<3}): "
            f"{notation:<6} | Từ {disp_from} -> {disp_to}{cap_str}"
        )
        lines.append(log_line)

    return "\n".join(lines)


def save_uci_to_log_file(
    uci_string: str,
    output_path: str | Path,
    red_at_bottom: bool = True,
    black_first: bool = False,
) -> None:
    """Chuyển chuỗi UCI và lưu trực tiếp ra file biên bản .txt."""
    log_content = uci_to_log(
        uci_string, red_at_bottom=red_at_bottom, black_first=black_first
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write(log_content + "\n")
    print(f"[OK] Đã lưu biên bản từ UCI vào: '{output_path}'")


def parse_vn_notation_to_rc(
    board: BoardMatrix, notation: str, side: str
) -> tuple[Position, Position]:
    """Giải mã 1 ký hiệu cờ tướng Việt Nam (VD: 'P2.5', 'Xt+2', 'Ss+5') thành ((r1, c1), (r2, c2))."""
    match = re.fullmatch(r"([TSVMXPB])([1-9ts])([.+-])([1-9])", notation.strip())
    if not match:
        raise ValueError(f"Ký hiệu cờ tướng không hợp lệ: '{notation}'")

    p_char, pos_info, action, target_str = match.groups()
    p_type = CHAR_TO_PIECE_MAP[p_char]
    piece_name = f"{side}-{p_type}"
    target_val = int(target_str)

    # 1. Tìm ô xuất phát (r1, c1)
    if pos_info in ("t", "s"):
        found_pos = None
        for c in range(BOARD_COLS):
            rows = [r for r in range(BOARD_ROWS) if board[r][c] == piece_name]
            if len(rows) >= 2:
                if side == "Red":
                    r1 = min(rows) if pos_info == "t" else max(rows)
                else:
                    r1 = max(rows) if pos_info == "t" else min(rows)
                found_pos = (r1, c)
                break
        if found_pos is None:
            raise ValueError(
                f"Không tìm thấy cặp quân {piece_name} trùng lộ cho '{notation}'"
            )
        r1, c1 = found_pos
    else:
        file_from = int(pos_info)
        c1 = (9 - file_from) if side == "Red" else (file_from - 1)
        rows = [r for r in range(BOARD_ROWS) if board[r][c1] == piece_name]
        if not rows:
            raise ValueError(
                f"Không tìm thấy quân {piece_name} ở lộ {file_from} cho '{notation}'"
            )
        r1 = rows[0]

    # 2. Tính ô đích đến (r2, c2)
    direction = 1 if action == "+" else -1
    row_sign = -direction if side == "Red" else direction

    if action == ".":
        r2 = r1
        c2 = (9 - target_val) if side == "Red" else (target_val - 1)
    elif p_type in ("Chariot", "Cannon", "General", "Soldier"):
        c2 = c1
        r2 = r1 + row_sign * target_val
    else:
        c2 = (9 - target_val) if side == "Red" else (target_val - 1)
        dc = abs(c2 - c1)
        if p_type == "Guard":
            dr = 1
        elif p_type == "Elephant":
            dr = 2
        elif p_type == "Horse":
            dr = 2 if dc == 1 else 1
        else:
            raise ValueError(f"Không xác định được bước đi cho {p_type}")
        r2 = r1 + row_sign * dr

    return (r1, c1), (r2, c2)


def log_to_uci(
    log_text: str,
    return_stats: bool = False,
    black_first: bool = False,
) -> str | tuple[str, list[str]]:
    """Chuyển đổi nội dung file log thành chuỗi UCI.

    Args:
        log_text: Nội dung file log.
        return_stats: Trả về thêm danh sách các dòng có thẻ sửa lỗi.
        black_first: True nếu log cho phép quân Đen đi trước
                     (nước của Đen trong log sẽ được ánh xạ thành Red trong UCI).
    """
    board = create_initial_board()
    uci_moves: list[str] = []
    correction_notes: list[str] = []

    cleaned_lines = []
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("===") or line.startswith("->"):
            continue

        tags = re.findall(r"\[(?:GHI BÙ|SỬA NHÃN:[^\]]+)\]", line)
        if tags:
            move_num_match = re.search(r"Nước\s+(\d+)", line)
            move_label = (
                f"Nước {move_num_match.group(1)}" if move_num_match else "Nước ?"
            )
            correction_notes.append(f"{move_label}: {' '.join(tags)}")

        line_no_tags = re.sub(r"\[[^\]]*\]", "", line)
        cleaned_lines.append(line_no_tags)

    cleaned_text = "\n".join(cleaned_lines)

    log_pattern = re.compile(
        r"\((Đỏ|Đen)\s*\):\s*([TSVMXPB][1-9ts][.+-][1-9])"
    )
    matches = log_pattern.findall(cleaned_text)

    if matches:
        if black_first:
            move_pairs = [
                ("Red" if s == "Đen" else "Black", notation) for s, notation in matches
            ]
        else:
            move_pairs = [
                ("Red" if s == "Đỏ" else "Black", notation) for s, notation in matches
            ]
    else:
        current_side = "Red"
        tokens = re.findall(r"[TSVMXPB][1-9ts][.+-][1-9]", cleaned_text)
        move_pairs = []
        for tok in tokens:
            move_pairs.append((current_side, tok))
            current_side = "Black" if current_side == "Red" else "Red"

    for idx, (side, notation) in enumerate(move_pairs, start=1):
        try:
            (r1, c1), (r2, c2) = parse_vn_notation_to_rc(board, notation, side)
        except ValueError as e:
            raise ValueError(
                f"Lỗi tại nước thứ {idx} ({side} - {notation}): {e}"
            ) from e

        uci_moves.append(rc_to_uci(r1, c1) + rc_to_uci(r2, c2))

        board[r2][c2] = board[r1][c1]
        board[r1][c1] = None

    uci_result = " ".join(uci_moves)
    if return_stats:
        return uci_result, correction_notes
    return uci_result


def log_file_to_uci(
    file_path: str | Path,
    show_corrections: bool = True,
    black_first: bool = False,
) -> str:
    """Đọc file biên bản .txt và chuyển sang chuỗi UCI."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file log: '{file_path}'")

    log_text = path.read_text(encoding="utf-8")

    uci_str, corrections = log_to_uci(
        log_text, return_stats=True, black_first=black_first
    )

    if show_corrections and corrections:
        print(
            f"[THỐNG KÊ SỬA LỖI TRONG '{os.path.basename(str(file_path))}'] ({len(corrections)} nước):"
        )
        for note in corrections:
            print(f"  - {note}")

    return uci_str


def diff_uci_moves(
    expected_uci: str,
    actual_uci: str,
    black_first: bool = False,
) -> dict[str, Any]:
    """Tính toán thống kê so khớp và danh sách lỗi giữa chuỗi UCI chuẩn và UCI thực tế."""
    exp_moves = expected_uci.strip().split()
    act_moves = actual_uci.strip().split()

    matcher = difflib.SequenceMatcher(None, exp_moves, act_moves)
    errors: list[str] = []
    matched_count = 0

    def get_side_label(move_num: int) -> str:
        if black_first:
            return "Đen" if move_num % 2 == 1 else "Đỏ"
        return "Đỏ" if move_num % 2 == 1 else "Đen"

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            matched_count += i2 - i1
        elif tag == "replace":
            max_len = max(i2 - i1, j2 - j1)
            for k in range(max_len):
                e_mv = exp_moves[i1 + k] if (i1 + k) < i2 else "---"
                a_mv = act_moves[j1 + k] if (j1 + k) < j2 else "---"
                move_num = i1 + k + 1
                turn_num = (move_num + 1) // 2
                side = get_side_label(move_num)
                errors.append(
                    f"  [SAI]   Nước {move_num:02d} (Lượt {turn_num:02d} - {side:<3}): "
                    f"Chuẩn = {e_mv:<4} | Thực tế = {a_mv:<4}"
                )
        elif tag == "delete":
            for idx in range(i1, i2):
                move_num = idx + 1
                turn_num = (move_num + 1) // 2
                side = get_side_label(move_num)
                errors.append(
                    f"  [THIẾU] Nước {move_num:02d} (Lượt {turn_num:02d} - {side:<3}): "
                    f"Bị sót nước '{exp_moves[idx]}'"
                )
        elif tag == "insert":
            for idx in range(j1, j2):
                errors.append(
                    f"  [DƯ]    Tại vị trí thực tế #{idx + 1:02d}: "
                    f"Dư nước '{act_moves[idx]}'"
                )

    total = len(exp_moves)
    accuracy = (matched_count / total * 100.0) if total > 0 else 0.0

    return {
        "total": total,
        "actual_count": len(act_moves),
        "matched_count": matched_count,
        "accuracy": accuracy,
        "errors": errors,
    }


def compare_uci_moves(
    expected_uci: str,
    actual_uci: str,
    black_first: bool = False,
    verbose: bool = True,
) -> list[str]:
    """So sánh chuỗi UCI chuẩn và UCI thực tế, in báo cáo và trả về danh sách lỗi."""
    stats = diff_uci_moves(expected_uci, actual_uci, black_first=black_first)
    errors: list[str] = stats["errors"]

    if verbose:
        print("\n=== KẾT QUẢ SO SÁNH BIÊN BẢN ===")
        if black_first:
            print("Chế độ             : Đen đi trước (Đen trong log = Đỏ trong UCI)")
        print(f"Tổng số nước chuẩn : {stats['total']}")
        print(f"Tổng số nước đọc   : {stats['actual_count']}")
        print(
            f"Số nước khớp đúng  : {stats['matched_count']}/{stats['total']} ({stats['accuracy']:.2f}%)"
        )

        if not errors:
            print("-> KHỚP 100%, KHÔNG CÓ NƯỚC NÀO SAI!")
        else:
            print(f"-> PHÁT HIỆN {len(errors)} LỖI:")
            for err in errors:
                print(err)

    return errors


def load_uci_file(file_path: str | Path) -> str:
    """Đọc chuỗi nước đi UCI từ file .txt (hỗ trợ cả 1 dòng hoặc nhiều dòng)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file UCI: '{file_path}'")

    content = path.read_text(encoding="utf-8")
    moves = content.strip().split()
    return " ".join(moves)
