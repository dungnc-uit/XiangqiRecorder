import datetime
import glob
import json
import os
import cv2
import numpy as np
from ultralytics import YOLO

# ==========================================
# CẤU HÌNH HỆ THỐNG
# ==========================================
MODEL_PATH = "./yolo_best_v3.pt"
SOURCE = "http://127.0.0.1:5000/video_feed"
CORNERS_FILE = "board_corners_90_60_cropted.json"
LOG_FILE = "bien_ban_yolo_90_60_cropted_video.txt"

RED_AT_BOTTOM = False  # True: Đỏ dưới - Đen trên | False: Đỏ trên - Đen dưới

# Tùy chọn con để bật/tắt từng tính năng sửa lỗi độc lập
AUTO_FIX_CONFIG = {
    "fix_init_board": True,          # [Phím 1] Bù quân thiếu & sửa nhãn sai ở 32 vị trí khởi đầu
    "fix_missing_pieces": True,      # [Phím 2] Giữ nguyên quân bị nhận diện sót (None) trong ván
    "fix_wrong_label_move": True,    # [Phím 3] Sửa nhãn sai khi quân di chuyển/đứng yên (VD: Pháo -> Chốt)
    "fix_multi_move_recovery": True, # [Phím 4] Ghi bù nhiều nước nếu bỏ sót ở frame trước
}

BOARD_ORIENTATION = "90_cw"  # "0", "90_cw", "90_ccw"
ORIENTATION_CYCLE = ["0", "90_cw", "90_ccw"]

CONF_THRESHOLD = 0.5
ANCHOR_X_RATIO = 0.50
ANCHOR_Y_RATIO = 0.50
MAX_DIST_THRESHOLD = 50.0
STABLE_FRAMES_REQUIRED = 12

IGNORE_CLASSES = {"None", "intersection"}

PIECE_CHAR_MAP = {
    "General": "T",
    "Guard": "S",
    "Elephant": "V",
    "Horse": "M",
    "Chariot": "X",
    "Cannon": "P",
    "Soldier": "B",
}

PIECE_SHORT_MAP = {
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


# ==========================================
# 1. TẠO BÀN CỜ CHUẨN 32 QUÂN & KIỂM TRA HÌNH HỌC NƯỚC ĐI
# ==========================================
def get_standard_initial_board(red_at_bottom=True):
    board = [[None for _ in range(9)] for _ in range(10)]
    top_side = "Black" if red_at_bottom else "Red"
    bot_side = "Red" if red_at_bottom else "Black"

    back_rank = [
        "Chariot", "Horse", "Elephant", "Guard", "General",
        "Guard", "Elephant", "Horse", "Chariot",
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


def is_plausible_move(piece_name, from_pos, to_pos):
    r1, c1 = from_pos
    r2, c2 = to_pos
    dr, dc = abs(r2 - r1), abs(c2 - c1)
    p_type = piece_name.split("-")[1]

    if p_type in ("Chariot", "Cannon"):
        return (dr == 0 and dc > 0) or (dc == 0 and dr > 0)
    elif p_type == "Horse":
        return (dr == 2 and dc == 1) or (dr == 1 and dc == 2)
    elif p_type == "Elephant":
        return dr == 2 and dc == 2
    elif p_type == "Guard":
        return dr == 1 and dc == 1
    elif p_type in ("General", "Soldier"):
        return (dr + dc) == 1
    return True


# ==========================================
# 2. BIẾN ĐỔI TỌA ĐỘ HOMOGRAPHY
# ==========================================
def order_points(pts):
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def get_homography_matrix(board_corners, orientation="0"):
    src_pts = order_points(board_corners)
    if orientation == "90_cw":
        dst_pts = np.array([[800, 0], [800, 900], [0, 900], [0, 0]], dtype="float32")
    elif orientation == "90_ccw":
        dst_pts = np.array([[0, 900], [0, 0], [800, 0], [800, 900]], dtype="float32")
    else:
        dst_pts = np.array([[0, 0], [800, 0], [800, 900], [0, 900]], dtype="float32")

    H, _ = cv2.findHomography(src_pts, dst_pts)
    return H, src_pts


def get_board_matrix(detections, H, anchor_x, anchor_y):
    board = [[None for _ in range(9)] for _ in range(10)]
    best_conf = [[0.0 for _ in range(9)] for _ in range(10)]

    if not detections:
        return board

    anchor_points = [
        [x1 + (x2 - x1) * anchor_x, y1 + (y2 - y1) * anchor_y]
        for _, x1, y1, x2, y2, _ in detections
    ]
    pts_array = np.array(anchor_points, dtype="float32").reshape(-1, 1, 2)
    transformed_pts = cv2.perspectiveTransform(pts_array, H)

    for idx, pt in enumerate(transformed_pts):
        tx, ty = pt[0]
        cls_name, _, _, _, _, conf = detections[idx]
        col = int(round(tx / 100.0))
        row = int(round(ty / 100.0))

        if 0 <= row < 10 and 0 <= col < 9:
            dist = np.hypot(tx - col * 100.0, ty - row * 100.0)
            if dist <= MAX_DIST_THRESHOLD and conf > best_conf[row][col]:
                board[row][col] = cls_name
                best_conf[row][col] = conf

    return board


# ==========================================
# 3. SUY LUẬN NƯỚC ĐI & DỊCH BIÊN BẢN
# ==========================================
def format_xiangqi_notation(board_before, from_pos, to_pos, piece_name, red_at_bottom=True):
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
        r for r in range(10) if board_before[r][c1] == piece_name and r != r1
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


def detect_moves_between_boards(
    prev_board, curr_board, red_at_bottom=True, fix_config=None, expected_side="Red"
):
    if fix_config is None:
        fix_config = AUTO_FIX_CONFIG

    from_cells = []
    to_cells = []

    for r in range(10):
        for c in range(9):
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
                    if fix_config["fix_wrong_label_move"]:
                        continue  # Bỏ qua nhiễu nhãn tại chỗ
                to_cells.append((r, c, p_new, p_old))

    if not to_cells or not from_cells:
        return []

    matched_pairs = []
    used_from_indices = set()
    used_to_indices = set()

    # --- VÒNG 1: Ưu tiên ghép cặp ĐÚNG NHÃN ---
    for to_idx, (r2, c2, piece_landed, captured_piece) in enumerate(to_cells):
        if captured_piece is not None and piece_landed.split("-")[0] == captured_piece.split("-")[0]:
            continue

        candidates = [
            idx for idx, (r1, c1, p_old) in enumerate(from_cells)
            if idx not in used_from_indices
            and p_old == piece_landed
            and is_plausible_move(p_old, (r1, c1), (r2, c2))
        ]

        if len(candidates) == 1:
            from_idx = candidates[0]
            used_from_indices.add(from_idx)
            used_to_indices.add(to_idx)
            r1, c1, piece_moved = from_cells[from_idx]
            matched_pairs.append({
                "side_en": piece_moved.split("-")[0],
                "piece": piece_moved,
                "from": (r1, c1),
                "to": (r2, c2),
                "captured": captured_piece,
                "corrected_from_label": None,
            })

    # --- VÒNG 2: Sửa nhãn sai khi di chuyển (nếu bật fix_wrong_label_move) ---
    if fix_config["fix_wrong_label_move"]:
        for to_idx, (r2, c2, piece_landed, captured_piece) in enumerate(to_cells):
            if to_idx in used_to_indices:
                continue
            if captured_piece is not None and piece_landed.split("-")[0] == captured_piece.split("-")[0]:
                continue

            landed_side = piece_landed.split("-")[0]
            # Tìm quân gốc CÙNG MÀU có nước đi hợp lệ về hình học tới (r2, c2)
            candidates = [
                idx for idx, (r1, c1, p_old) in enumerate(from_cells)
                if idx not in used_from_indices
                and p_old.split("-")[0] == landed_side
                and is_plausible_move(p_old, (r1, c1), (r2, c2))
            ]

            if len(candidates) == 1:
                from_idx = candidates[0]
                used_from_indices.add(from_idx)
                used_to_indices.add(to_idx)
                r1, c1, piece_moved = from_cells[from_idx]
                matched_pairs.append({
                    "side_en": piece_moved.split("-")[0],
                    "piece": piece_moved,  # Tin tưởng nhãn gốc
                    "from": (r1, c1),
                    "to": (r2, c2),
                    "captured": captured_piece,
                    "corrected_from_label": piece_landed,
                })

    if not matched_pairs:
        return []

    # Kiểm tra ràng buộc khi tắt các tính năng sửa lỗi con
    ignored_missing = [
        from_cells[i] for i in range(len(from_cells)) if i not in used_from_indices
    ]
    if not fix_config["fix_missing_pieces"] and ignored_missing:
        return []
    if not fix_config["fix_multi_move_recovery"] and len(matched_pairs) > 1:
        return []

    matched_pairs.sort(key=lambda m: 0 if m["side_en"] == expected_side else 1)

    temp_board = [row[:] for row in prev_board]
    results = []
    is_multi_recovery = len(matched_pairs) > 1

    for i, m in enumerate(matched_pairs):
        r1, c1 = m["from"]
        r2, c2 = m["to"]
        notation = format_xiangqi_notation(
            temp_board, (r1, c1), (r2, c2), m["piece"], red_at_bottom
        )
        temp_board[r1][c1] = None
        temp_board[r2][c2] = m["piece"]

        results.append({
            "side": "Đỏ" if m["side_en"] == "Red" else "Đen",
            "side_en": m["side_en"],
            "piece": m["piece"],
            "from": (r1, c1),
            "to": (r2, c2),
            "captured": m["captured"],
            "notation": notation,
            "ignored_missing": ignored_missing if i == len(matched_pairs) - 1 else [],
            "is_recovered": is_multi_recovery and i == 0,
            "corrected_from_label": m["corrected_from_label"],
        })

    return results


# ==========================================
# 4. QUẢN LÝ TRẠNG THÁI & GHI LOG
# ==========================================
class MoveRecorder:
    def __init__(self, log_path=LOG_FILE, stable_required=12, red_at_bottom=True, fix_config=None):
        self.log_path = log_path
        self.stable_required = stable_required
        self.red_at_bottom = red_at_bottom
        self.fix_config = dict(fix_config or AUTO_FIX_CONFIG)
        self.committed_board = None
        self.candidate_board = None
        self.candidate_count = 0
        self.moves_history = []
        self.expected_side = "Red"

        with open(self.log_path, "w", encoding="utf-8") as f:
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            side_desc = "Đỏ dưới - Đen trên" if red_at_bottom else "Đỏ trên - Đen dưới"
            f.write(f"=== BIÊN BẢN VÁN CỜ TƯỚNG ({now_str} | {side_desc}) ===\n\n")

    def _init_starting_board(self, current_board):
        if not self.fix_config["fix_init_board"]:
            self.committed_board = [row[:] for row in current_board]
            piece_count = sum(1 for r in range(10) for c in range(9) if current_board[r][c])
            print(f"[HỆ THỐNG] Đã khóa bàn cờ ban đầu ({piece_count} quân).")
            return

        std_board = get_standard_initial_board(self.red_at_bottom)
        filled_board = [row[:] for row in current_board]
        filled_list = []
        fixed_labels = []

        for r in range(10):
            for c in range(9):
                if std_board[r][c] is not None:
                    if filled_board[r][c] is None:
                        filled_board[r][c] = std_board[r][c]
                        filled_list.append(f"{PIECE_SHORT_MAP.get(std_board[r][c], '')}({r},{c})")
                    elif filled_board[r][c] != std_board[r][c]:
                        # Sửa nhãn sai ngay tại vị trí khởi đầu (TH1)
                        old_short = PIECE_SHORT_MAP.get(filled_board[r][c], filled_board[r][c])
                        new_short = PIECE_SHORT_MAP.get(std_board[r][c], std_board[r][c])
                        filled_board[r][c] = std_board[r][c]
                        fixed_labels.append(f"{old_short}->{new_short}({r},{c})")

        self.committed_board = filled_board
        if filled_list:
            print(f"[SỬA KHỞI ĐẦU] Bù {len(filled_list)} quân thiếu: {', '.join(filled_list)}")
        if fixed_labels:
            print(f"[SỬA KHỞI ĐẦU] Sửa {len(fixed_labels)} quân sai nhãn: {', '.join(fixed_labels)}")
        if not filled_list and not fixed_labels:
            print("[HỆ THỐNG] Đã khóa bàn cờ ban đầu đủ 32 quân chuẩn.")

    def update(self, current_board):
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
                piece_count = sum(1 for r in range(10) for c in range(9) if current_board[r][c])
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
                    self.expected_side = "Black" if move_info["side_en"] == "Red" else "Red"

                self.candidate_board = None
                self.candidate_count = 0
                return moves

        return None

    def _write_log(self, move_info):
        move_idx = len(self.moves_history)
        turn_num = (move_idx + 1) // 2
        cap_str = (
            f" (ăn {PIECE_SHORT_MAP.get(move_info['captured'], '')})"
            if move_info["captured"] else ""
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

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(log_line + "\n")

    def force_sync_board(self, current_board):
        self.committed_board = [row[:] for row in current_board]
        self.candidate_board = None
        self.candidate_count = 0
        print("[HỆ THỐNG] Đã đồng bộ lại trạng thái bàn cờ hiện tại làm mốc mới.")

    def toggle_orientation(self):
        self.red_at_bottom = not self.red_at_bottom
        side_desc = "Đỏ DƯỚI - Đen TRÊN" if self.red_at_bottom else "Đỏ TRÊN - Đen DƯỚI"
        print(f"[HỆ THỐNG] Đã đổi chiều bàn cờ sang: {side_desc}")

    def toggle_fix_feature(self, key_name):
        self.fix_config[key_name] = not self.fix_config[key_name]
        state = "BẬT" if self.fix_config[key_name] else "TẮT"
        print(f"[TÙY CHỌN SỬA LỖI] {key_name}: {state}")

    def toggle_all_fixes(self):
        new_state = not any(self.fix_config.values())
        for k in self.fix_config:
            self.fix_config[k] = new_state
        print(f"[TÙY CHỌN SỬA LỖI] Tất cả tính năng: {'BẬT' if new_state else 'TẮT'}")


# ==========================================
# 5. HIỂN THỊ TRỰC QUAN & VÒNG LẶP CHÍNH
# ==========================================
def draw_hud(frame, src_pts, detections, recorder, anchor_x, anchor_y, orientation):
    vis = frame.copy()
    pts_int = src_pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [pts_int], isClosed=True, color=(0, 255, 255), thickness=2)

    for cls_name, x1, y1, x2, y2, conf in detections:
        color = (0, 0, 255) if cls_name.startswith("Red") else (255, 180, 0)
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        ax = int(x1 + (x2 - x1) * anchor_x)
        ay = int(y1 + (y2 - y1) * anchor_y)
        cv2.circle(vis, (ax, ay), 4, (0, 255, 0), -1)

        short = PIECE_SHORT_MAP.get(cls_name, cls_name)
        cv2.putText(vis, short, (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    fc = recorder.fix_config
    fix_flags = (
        f"1:Init={'1' if fc['fix_init_board'] else '0'} "
        f"2:Miss={'1' if fc['fix_missing_pieces'] else '0'} "
        f"3:Lbl={'1' if fc['fix_wrong_label_move'] else '0'} "
        f"4:Mul={'1' if fc['fix_multi_move_recovery'] else '0'}"
    )
    side_label = "Do DUOI" if recorder.red_at_bottom else "Do TREN"
    line1 = f"Nuoc:{len(recorder.moves_history)} | {side_label}(f) | Cam:{orientation}(o) | Neo:({anchor_x:.2f},{anchor_y:.2f})"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (30, 30, 30), -1)
    cv2.putText(vis, line1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1)
    cv2.putText(vis, f"AutoFix(a): {fix_flags}", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    recent_moves = recorder.moves_history[-5:]
    y_offset = vis.shape[0] - 15 - (len(recent_moves) * 24)
    for i, m in enumerate(recent_moves):
        idx = len(recorder.moves_history) - len(recent_moves) + i + 1
        txt = f"#{idx}: [{m['side']}] {m['notation']}"
        cv2.putText(vis, txt, (12, y_offset + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return vis


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Không tìm thấy trọng số tại '{MODEL_PATH}'")
        return
    if not os.path.exists(CORNERS_FILE):
        print(f"Không tìm thấy file '{CORNERS_FILE}'. Hãy chạy script chọn 4 góc trước!")
        return

    with open(CORNERS_FILE, "r", encoding="utf-8") as f:
        corners = json.load(f)

    anchor_x, anchor_y = ANCHOR_X_RATIO, ANCHOR_Y_RATIO
    orientation = BOARD_ORIENTATION
    H, src_pts = get_homography_matrix(corners, orientation)
    model = YOLO(MODEL_PATH)

    is_image_folder = isinstance(SOURCE, str) and os.path.isdir(SOURCE)
    if is_image_folder:
        image_list = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            image_list.extend(glob.glob(os.path.join(SOURCE, ext)))
        image_list.sort()
        if not image_list:
            print("Thư mục ảnh trống.")
            return
        recorder = MoveRecorder(LOG_FILE, 1, RED_AT_BOTTOM, AUTO_FIX_CONFIG)
        img_idx = 0
    else:
        cap = cv2.VideoCapture(SOURCE)
        if not cap.isOpened():
            print(f"Không thể mở nguồn video/camera: {SOURCE}")
            return
        recorder = MoveRecorder(LOG_FILE, STABLE_FRAMES_REQUIRED, RED_AT_BOTTOM, AUTO_FIX_CONFIG)

    print(f"Đang chạy ghi log tự động. Biên bản lưu tại: {LOG_FILE}")
    print("Phím tắt: '1/2/3/4' = Bật/tắt từng lỗi | 'a' = Bật/tắt tất cả | 'i/j/k/l' = Chỉnh neo | 'r' = Reset neo | 'o' = Xoay | 'f' = Đảo Đỏ/Đen | 's' = Đồng bộ | 'q' = Thoát")

    while True:
        if is_image_folder:
            frame = cv2.imread(image_list[img_idx])
        else:
            ret, frame = cap.read()
            if not ret:
                break

        results = model.predict(frame, imgsz=640, conf=CONF_THRESHOLD, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_name = model.names[int(box.cls[0])]
            if cls_name in IGNORE_CLASSES:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append((cls_name, x1, y1, x2, y2, float(box.conf[0])))

        current_board = get_board_matrix(detections, H, anchor_x, anchor_y)
        recorder.update(current_board)

        vis = draw_hud(frame, src_pts, detections, recorder, anchor_x, anchor_y, orientation)
        cv2.imshow("Xiangqi Auto Move Recorder", vis)

        if is_image_folder:
            key = cv2.waitKey(0) & 0xFF
            if key == ord("n"):
                img_idx = (img_idx + 1) % len(image_list)
            elif key == ord("p"):
                img_idx = (img_idx - 1) % len(image_list)
        else:
            key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            recorder.force_sync_board(current_board)
        elif key == ord("f"):
            recorder.toggle_orientation()
        elif key == ord("a"):
            recorder.toggle_all_fixes()
        elif key == ord("1"):
            recorder.toggle_fix_feature("fix_init_board")
        elif key == ord("2"):
            recorder.toggle_fix_feature("fix_missing_pieces")
        elif key == ord("3"):
            recorder.toggle_fix_feature("fix_wrong_label_move")
        elif key == ord("4"):
            recorder.toggle_fix_feature("fix_multi_move_recovery")
        elif key == ord("o"):
            orientation = ORIENTATION_CYCLE[(ORIENTATION_CYCLE.index(orientation) + 1) % len(ORIENTATION_CYCLE)]
            H, src_pts = get_homography_matrix(corners, orientation)
            print(f"[HỆ THỐNG] Đã đổi hướng camera sang: {orientation}")
        elif key == ord("i"):
            anchor_y = max(0.0, round(anchor_y - 0.02, 2))
        elif key == ord("k"):
            anchor_y = min(1.0, round(anchor_y + 0.02, 2))
        elif key == ord("j"):
            anchor_x = max(0.0, round(anchor_x - 0.02, 2))
        elif key == ord("l"):
            anchor_x = min(1.0, round(anchor_x + 0.02, 2))
        elif key == ord("r"):
            anchor_x, anchor_y = ANCHOR_X_RATIO, ANCHOR_Y_RATIO

    if not is_image_folder:
        cap.release()
    cv2.destroyAllWindows()
    print(f"\nHoàn tất! Đã lưu tổng cộng {len(recorder.moves_history)} nước đi vào file '{LOG_FILE}'.")


if __name__ == "__main__":
    main()