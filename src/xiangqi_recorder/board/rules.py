"""Khởi tạo bàn cờ tướng chuẩn 32 quân và kiểm tra quy tắc di chuyển hình học."""

from __future__ import annotations

from xiangqi_recorder.constants import BOARD_COLS, BOARD_ROWS

Position = tuple[int, int]
BoardMatrix = list[list[str | None]]


def get_standard_initial_board(red_at_bottom: bool = True) -> BoardMatrix:
    """Khởi tạo ma trận 10x9 với đầy đủ 32 quân cờ ở vị trí khai cuộc chuẩn."""
    board: BoardMatrix = [[None for _ in range(BOARD_COLS)] for _ in range(BOARD_ROWS)]
    top_side = "Black" if red_at_bottom else "Red"
    bot_side = "Red" if red_at_bottom else "Black"

    back_rank = [
        "Chariot",
        "Horse",
        "Elephant",
        "Guard",
        "General",
        "Guard",
        "Elephant",
        "Horse",
        "Chariot",
    ]

    for c, p_type in enumerate(back_rank):
        board[0][c] = f"{top_side}-{p_type}"
        board[9][c] = f"{bot_side}-{p_type}"

    for c in (1, 7):
        board[2][c] = f"{top_side}-Cannon"
        board[7][c] = f"{bot_side}-Cannon"

    for c in (0, 2, 4, 6, 8):
        board[3][c] = f"{top_side}-Soldier"
        board[6][c] = f"{bot_side}-Soldier"

    return board


def create_initial_board() -> BoardMatrix:
    """Khởi tạo bàn cờ chuẩn theo hệ tọa độ UCI (Đen ở hàng 0..4, Đỏ ở hàng 5..9)."""
    return get_standard_initial_board(red_at_bottom=True)


def is_plausible_move(piece_name: str, from_pos: Position, to_pos: Position) -> bool:
    """Kiểm tra bước đi có khớp hình học di chuyển cơ bản của loại quân hay không."""
    r1, c1 = from_pos
    r2, c2 = to_pos
    dr, dc = abs(r2 - r1), abs(c2 - c1)
    p_type = piece_name.split("-")[1]

    if p_type in ("Chariot", "Cannon"):
        return (dr == 0 and dc > 0) or (dc == 0 and dr > 0)
    if p_type == "Horse":
        return (dr == 2 and dc == 1) or (dr == 1 and dc == 2)
    if p_type == "Elephant":
        return dr == 2 and dc == 2
    if p_type == "Guard":
        return dr == 1 and dc == 1
    if p_type in ("General", "Soldier"):
        return (dr + dc) == 1
    return True


def swap_piece_side(piece_name: str) -> str:
    """Đổi tên phe của quân cờ (Red <-> Black) khi bật chế độ Đen đi trước."""
    if piece_name.startswith("Red-"):
        return piece_name.replace("Red-", "Black-", 1)
    if piece_name.startswith("Black-"):
        return piece_name.replace("Black-", "Red-", 1)
    return piece_name
