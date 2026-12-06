"""Các hằng số dùng chung trong toàn bộ hệ thống XiangqiRecorder."""

from __future__ import annotations

BOARD_ROWS = 10
BOARD_COLS = 9

GRID_CELL_SIZE = 100.0
WARPED_BOARD_WIDTH = 800
WARPED_BOARD_HEIGHT = 900

ORIENTATION_CYCLE: tuple[str, ...] = ("0", "90_cw", "90_ccw")

DEFAULT_CONF_THRESHOLD = 0.5
DEFAULT_NMS_IOU_THRESHOLD = 0.45
DEFAULT_ANCHOR_X_RATIO = 0.50
DEFAULT_ANCHOR_Y_RATIO = 0.50
DEFAULT_MAX_DIST_THRESHOLD = 50.0
DEFAULT_STABLE_FRAMES_REQUIRED = 12

DEFAULT_HAILO_YOLO_MODEL = "models/yolo/yolo11m_chess_v1.3.hef"
DEFAULT_ONNX_RIC_CNN_MODEL = "models/ric_cnn/ric_cnn_int8.onnx"

IGNORE_CLASSES: frozenset[str] = frozenset({"None", "intersection"})

# Bảng 16 lớp chuẩn của YOLO (.pt và .hef), khớp 1:1 với configs/classes.txt
YOLO_CLASS_NAMES: tuple[str, ...] = (
    "Black-Cannon",    # 0
    "Black-Chariot",   # 1
    "Black-Elephant",  # 2
    "Black-General",   # 3
    "Black-Guard",     # 4
    "Black-Horse",     # 5
    "Black-Soldier",   # 6
    "None",            # 7 (không sử dụng)
    "Red-Cannon",      # 8
    "Red-Chariot",     # 9
    "Red-Elephant",    # 10
    "Red-General",     # 11
    "Red-Guard",       # 12
    "Red-Horse",       # 13
    "Red-Soldier",     # 14
    "intersection",    # 15 (không sử dụng)
)

# Tên class chuẩn khớp với configs/classes.txt và configs/dataset.yaml
RED_CHARIOT_CLASS = "Red-Chariot"
BLACK_CHARIOT_CLASS = "Black-Chariot"

DEFAULT_AUTO_FIX_CONFIG: dict[str, bool] = {
    "fix_init_board": True,           # Bù quân thiếu & sửa nhãn sai ở 32 vị trí khởi đầu
    "fix_missing_pieces": True,       # Giữ nguyên quân bị nhận diện sót (None) trong ván
    "fix_wrong_label_move": True,     # Sửa nhãn sai khi quân di chuyển/đứng yên
    "fix_multi_move_recovery": True,  # Ghi bù nhiều nước nếu bỏ sót ở frame trước
}

# Ánh xạ 14 nhãn đầu ra của RIC-CNN sang chuẩn tên quân của hệ thống
RIC_LABEL_TO_STANDARD: tuple[str, ...] = (
    "Black-General",   # 0: b-jiang
    "Black-Chariot",   # 1: b-ju
    "Black-Horse",     # 2: b-ma
    "Black-Cannon",    # 3: b-pao
    "Black-Guard",     # 4: b-shi
    "Black-Elephant",  # 5: b-xiang
    "Black-Soldier",   # 6: b-zu
    "Red-Soldier",     # 7: r-bing
    "Red-Chariot",     # 8: r-ju
    "Red-Horse",       # 9: r-ma
    "Red-Cannon",      # 10: r-pao
    "Red-Guard",       # 11: r-shi
    "Red-General",     # 12: r-shuai
    "Red-Elephant",    # 13: r-xiang
)

PIECE_CHAR_MAP: dict[str, str] = {
    "General": "T",
    "Guard": "S",
    "Elephant": "V",
    "Horse": "M",
    "Chariot": "X",
    "Cannon": "P",
    "Soldier": "B",
}

CHAR_TO_PIECE_MAP: dict[str, str] = {v: k for k, v in PIECE_CHAR_MAP.items()}

PIECE_SHORT_MAP: dict[str, str] = {
    "Black-General": "bT",
    "Black-Guard": "bS",
    "Black-Elephant": "bV",
    "Black-Horse": "bM",
    "Black-Chariot": "bX",
    "Black-Cannon": "bP",
    "Black-Soldier": "bB",
    "Red-General": "rT",
    "Red-Guard": "rS",
    "Red-Elephant": "rV",
    "Red-Horse": "rM",
    "Red-Chariot": "rX",
    "Red-Cannon": "rP",
    "Red-Soldier": "rB",
}
