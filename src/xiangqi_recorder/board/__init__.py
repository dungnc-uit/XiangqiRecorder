"""Lõi bàn cờ: Homography, luật hình học, ký hiệu VN/UCI, suy luận nước đi và ghi biên bản."""

from xiangqi_recorder.board.geometry import (
    DetectionTuple,
    get_board_matrix,
    get_homography_matrix,
    map_detections_to_grid,
    order_points,
)
from xiangqi_recorder.board.move_detector import detect_moves_between_boards
from xiangqi_recorder.board.notation import (
    compare_uci_moves,
    diff_uci_moves,
    format_vn_notation,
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
from xiangqi_recorder.board.recorder import MoveRecorder
from xiangqi_recorder.board.rules import (
    BoardMatrix,
    Position,
    create_initial_board,
    get_standard_initial_board,
    is_plausible_move,
    swap_piece_side,
)

__all__ = [
    "BoardMatrix",
    "DetectionTuple",
    "MoveRecorder",
    "Position",
    "compare_uci_moves",
    "create_initial_board",
    "detect_moves_between_boards",
    "diff_uci_moves",
    "format_vn_notation",
    "format_xiangqi_notation",
    "get_board_matrix",
    "get_homography_matrix",
    "get_standard_initial_board",
    "is_plausible_move",
    "load_uci_file",
    "log_file_to_uci",
    "log_to_uci",
    "map_detections_to_grid",
    "order_points",
    "parse_vn_notation_to_rc",
    "rc_to_uci",
    "save_uci_to_log_file",
    "swap_piece_side",
    "uci_to_log",
    "uci_to_rc",
]
