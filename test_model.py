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

# Hướng đặt camera: "0" (nếu ảnh đã xoay đứng sẵn), "90_cw", "90_ccw"
BOARD_ORIENTATION = "90_cw"
ORIENTATION_CYCLE = ["0", "90_cw", "90_ccw"]

CONF_THRESHOLD = 0.5
# Tọa độ điểm neo tương đối trong bounding box (0.0 -> 1.0)
# anchor_x: 0.0 (mép trái) | 0.5 (giữa) | 1.0 (mép phải)
# anchor_y: 0.0 (mép trên) | 0.5 (giữa) | 1.0 (mép dưới)
ANCHOR_X_RATIO = 0.50
ANCHOR_Y_RATIO = 0.50
MAX_DIST_THRESHOLD = 50.0

IGNORE_CLASSES = {"None", "intersection"}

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
# 1. CHỌN 4 GÓC BÀN CỜ THỦ CÔNG BẰNG CHUỘT
# ==========================================
def select_four_corners(frame, save_path=CORNERS_FILE):
    points = []
    clone = frame.copy()

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])

    window_name = "Chon 4 goc ban co (Click 4 diem -> Nhan ENTER)"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        display = clone.copy()

        for i, pt in enumerate(points):
            cv2.circle(display, tuple(pt), 6, (0, 255, 0), -1)
            cv2.putText(
                display, f"P{i+1}", (pt[0] + 8, pt[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
            if i > 0:
                cv2.line(display, tuple(points[i - 1]), tuple(pt), (0, 255, 255), 2)

        if len(points) == 4:
            cv2.line(display, tuple(points[3]), tuple(points[0]), (0, 255, 255), 2)
            cv2.putText(
                display, "Da du 4 goc! Nhan ENTER de xac nhan hoac 'r' de chon lai",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )
        else:
            cv2.putText(
                display, f"Click chon goc thu {len(points)+1}/4 ('r' de reset)",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2
            )

        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            points.clear()
        elif key in (13, 32) and len(points) == 4:
            break
        elif key == ord("q"):
            cv2.destroyWindow(window_name)
            return None

    cv2.destroyWindow(window_name)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(points, f)

    return points


# ==========================================
# 2. TÍNH HOMOGRAPHY & ÁNH XẠ LƯỚI 10x9
# ==========================================
def order_points(pts):
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Trên-Trái (TL)
    rect[2] = pts[np.argmax(s)]  # Dưới-Phải (BR)

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Trên-Phải (TR)
    rect[3] = pts[np.argmax(diff)]  # Dưới-Trái (BL)
    return rect


def get_homography_matrix(board_corners, orientation="0"):
    src_pts = order_points(board_corners)

    if orientation == "90_cw":
        dst_pts = np.array([[800, 0], [800, 900], [0, 900], [0, 0]], dtype="float32")
    elif orientation == "90_ccw":
        dst_pts = np.array([[0, 900], [0, 0], [800, 0], [800, 900]], dtype="float32")
    else:  # "0"
        dst_pts = np.array([[0, 0], [800, 0], [800, 900], [0, 900]], dtype="float32")

    H, _ = cv2.findHomography(src_pts, dst_pts)
    return H, src_pts


def map_detections_to_grid(detections, H, anchor_x, anchor_y):
    board_state = [[None for _ in range(9)] for _ in range(10)]
    rejected_items = []

    if not detections:
        return board_state, [], rejected_items

    anchor_points = []
    for det in detections:
        _, x1, y1, x2, y2, _ = det
        cx = x1 + (x2 - x1) * anchor_x
        cy = y1 + (y2 - y1) * anchor_y
        anchor_points.append([cx, cy])

    pts_array = np.array(anchor_points, dtype="float32").reshape(-1, 1, 2)
    transformed_pts = cv2.perspectiveTransform(pts_array, H)

    for idx, pt in enumerate(transformed_pts):
        tx, ty = pt[0]
        cls_name, x1, y1, x2, y2, conf = detections[idx]

        col = int(round(tx / 100.0))
        row = int(round(ty / 100.0))

        if 0 <= row < 10 and 0 <= col < 9:
            dist = np.hypot(tx - col * 100.0, ty - row * 100.0)
            if dist <= MAX_DIST_THRESHOLD:
                if board_state[row][col] is None or conf > board_state[row][col]["conf"]:
                    board_state[row][col] = {
                        "piece": cls_name,
                        "conf": conf,
                        "row": row,
                        "col": col,
                        "warped_xy": (int(tx), int(ty)),
                    }
                continue

        # Lưu các quân bị loại để vẽ debug trên Cửa sổ 2
        rejected_items.append({
            "piece": cls_name,
            "warped_xy": (int(tx), int(ty)),
        })

    mapped_items = [cell for row in board_state for cell in row if cell is not None]
    return board_state, mapped_items, rejected_items


# ==========================================
# 3. VẼ TRỰC QUAN KIỂM TRA
# ==========================================
def draw_debug_views(
    frame, src_pts, H, detections, mapped_items, rejected_items, anchor_x, anchor_y, orientation
):
    orig_vis = frame.copy()

    pts_int = src_pts.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(orig_vis, [pts_int], isClosed=True, color=(0, 255, 255), thickness=2)

    for cls_name, x1, y1, x2, y2, conf in detections:
        color = (0, 0, 255) if cls_name.startswith("Red") else (255, 180, 0)
        cv2.rectangle(orig_vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

        # Vẽ điểm neo hiện tại ngay trong bounding box để dễ căn chỉnh
        ax = int(x1 + (x2 - x1) * anchor_x)
        ay = int(y1 + (y2 - y1) * anchor_y)
        cv2.circle(orig_vis, (ax, ay), 4, (0, 255, 0), -1)

        label = f"{PIECE_SHORT_MAP.get(cls_name, cls_name)} {conf:.2f}"
        cv2.putText(
            orig_vis, label, (int(x1), int(y1) - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )

    margin = 50
    H_shifted = (
        np.array([[1, 0, margin], [0, 1, margin], [0, 0, 1]], dtype=np.float32) @ H
    )
    warped_vis = cv2.warpPerspective(
        frame, H_shifted, (800 + margin * 2, 900 + margin * 2)
    )

    for r in range(10):
        y = margin + r * 100
        cv2.line(warped_vis, (margin, y), (margin + 800, y), (0, 255, 0), 1)
    for c in range(9):
        x = margin + c * 100
        cv2.line(warped_vis, (x, margin), (x, margin + 900), (0, 255, 0), 1)

    # Vẽ các quân bị loại bằng dấu X màu tím để biết lệch hướng nào
    for item in rejected_items:
        wx, wy = item["warped_xy"]
        px, py = wx + margin, wy + margin
        cv2.drawMarker(warped_vis, (px, py), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)

    # Vẽ các quân đã ánh xạ thành công
    for item in mapped_items:
        wx, wy = item["warped_xy"]
        px, py = wx + margin, wy + margin
        cv2.circle(warped_vis, (px, py), 6, (0, 0, 255), -1)
        short_name = PIECE_SHORT_MAP.get(item["piece"], "")
        cv2.putText(
            warped_vis, f"{short_name}({item['row']},{item['col']})",
            (px + 8, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2
        )

    cv2.putText(
        warped_vis,
        f"Anchor X:{anchor_x:.2f} (a/d) Y:{anchor_y:.2f} (w/s) | Huong:{orientation} (o)",
        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
    )
    warped_small = cv2.resize(warped_vis, (450, 500))
    return orig_vis, warped_small


def print_board_matrix(board_state, title=""):
    print(f"\n=== TRẠNG THÁI BÀN CỜ 10x9 {title} ===")
    header = "    " + " ".join([f"C{c:<2}" for c in range(9)])
    print(header)
    for r in range(10):
        row_cells = []
        for c in range(9):
            cell = board_state[r][c]
            if cell:
                row_cells.append(f"{PIECE_SHORT_MAP.get(cell['piece'], '??'):<3}")
            else:
                row_cells.append(".  ")
        print(f"H{r}: " + " ".join(row_cells))


# ==========================================
# 4. LUỒNG CHẠY CHÍNH
# ==========================================
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Lỗi: Không tìm thấy file trọng số tại '{MODEL_PATH}'")
        return

    model = YOLO(MODEL_PATH)
    anchor_x = ANCHOR_X_RATIO
    anchor_y = ANCHOR_Y_RATIO
    orientation = BOARD_ORIENTATION

    image_list = []
    is_video = False

    if isinstance(SOURCE, str) and os.path.isdir(SOURCE):
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            image_list.extend(glob.glob(os.path.join(SOURCE, ext)))
        image_list.sort()
        if not image_list:
            print(f"Không tìm thấy ảnh nào trong thư mục: {SOURCE}")
            return
    elif isinstance(SOURCE, str) and SOURCE.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        image_list = [SOURCE]
    else:
        is_video = True
        cap = cv2.VideoCapture(SOURCE)
        ret, frame = cap.read()
        if not ret:
            print(f"Không mở được nguồn video/camera: {SOURCE}")
            return

    first_frame = frame if is_video else cv2.imread(image_list[0])
    if first_frame is None:
        print("Không đọc được khung hình đầu tiên.")
        return

    corners = None
    if os.path.exists(CORNERS_FILE):
        ans = input(f"Tìm thấy tọa độ 4 góc đã lưu trong '{CORNERS_FILE}'. Dùng lại? (y/n): ").strip().lower()
        if ans == "y":
            with open(CORNERS_FILE, "r", encoding="utf-8") as f:
                corners = json.load(f)

    if corners is None:
        corners = select_four_corners(first_frame)
        if corners is None:
            return

    H, src_pts = get_homography_matrix(corners, orientation)
    img_idx = 0

    while True:
        if is_video:
            ret, frame = cap.read()
            if not ret:
                break
            current_name = "Video/Camera"
        else:
            current_path = image_list[img_idx]
            frame = cv2.imread(current_path)
            current_name = f"[{img_idx + 1}/{len(image_list)}] {os.path.basename(current_path)}"

        results = model.predict(frame, imgsz=640, conf=CONF_THRESHOLD, verbose=False)[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            if cls_name in IGNORE_CLASSES:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append((cls_name, x1, y1, x2, y2, conf))

        board_state, mapped_items, rejected_items = map_detections_to_grid(
            detections, H, anchor_x, anchor_y
        )
        orig_vis, warped_vis = draw_debug_views(
            frame, src_pts, H, detections, mapped_items, rejected_items,
            anchor_x, anchor_y, orientation
        )

        cv2.imshow(
            "1. Camera Goc (w/a/s/d: chinh neo | r: reset | c: chon goc | o: doi huong | n/p: doi anh | q: thoat)",
            orig_vis
        )
        cv2.imshow("2. Ban Co Nan Phang & Luoi Kiem Tra", warped_vis)

        if not is_video:
            print_board_matrix(board_state, current_name)
            key = cv2.waitKey(0) & 0xFF
        else:
            key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c"):
            new_corners = select_four_corners(frame)
            if new_corners is not None:
                corners = new_corners
                H, src_pts = get_homography_matrix(corners, orientation)
        elif key == ord("o"):
            next_idx = (ORIENTATION_CYCLE.index(orientation) + 1) % len(ORIENTATION_CYCLE)
            orientation = ORIENTATION_CYCLE[next_idx]
            H, src_pts = get_homography_matrix(corners, orientation)
        elif key == ord("w"):  # Dịch điểm neo lên trên
            anchor_y = max(0.0, round(anchor_y - 0.02, 2))
        elif key == ord("s"):  # Dịch điểm neo xuống dưới
            anchor_y = min(1.0, round(anchor_y + 0.02, 2))
        elif key == ord("a"):  # Dịch điểm neo sang trái
            anchor_x = max(0.0, round(anchor_x - 0.02, 2))
        elif key == ord("d"):  # Dịch điểm neo sang phải
            anchor_x = min(1.0, round(anchor_x + 0.02, 2))
        elif key == ord("r"):  # Reset điểm neo
            anchor_x, anchor_y = ANCHOR_X_RATIO, ANCHOR_Y_RATIO
        elif not is_video and key == ord("n"):
            img_idx = (img_idx + 1) % len(image_list)
        elif not is_video and key == ord("p"):
            img_idx = (img_idx - 1) % len(image_list)

    if is_video:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()