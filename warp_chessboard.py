import cv2
import numpy as np
import os
import glob

def select_4_corners(image_path):
    """
    Mở ảnh đầu tiên để người dùng click chọn 4 góc của bàn cờ.
    Thứ tự chuẩn: Trên-Trái -> Trên-Phải -> Dưới-Phải -> Dưới-Trái.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Không thể đọc ảnh: {image_path}")
        return None

    h, w = img.shape[:2]
    scale = 1.0
    if w > 1280:
        scale = 1280 / w
        display_img = cv2.resize(img, (int(w * scale), int(h * scale)))
    else:
        display_img = img.copy()

    points = []
    clone = display_img.copy()

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(display_img, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(display_img, str(len(points)), (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if len(points) > 1:
                cv2.line(display_img, points[-2], points[-1], (0, 255, 0), 2)
            if len(points) == 4:
                cv2.line(display_img, points[3], points[0], (0, 255, 0), 2)
            cv2.imshow("Chon 4 goc ban co", display_img)

    print("\n--- HƯỚNG DẪN CHỌN 4 GÓC BÀN CỜ ---")
    print("Click chuột trái lần lượt 4 góc theo chiều kim đồng hồ trên ảnh gốc:")
    print("  1. Góc Trên - Trái")
    print("  2. Góc Trên - Phải")
    print("  3. Góc Dưới - Phải")
    print("  4. Góc Dưới - Trái")
    print("Phím [R]: Chọn lại từ đầu | Phím [ENTER / SPACE]: Xác nhận | [ESC]: Hủy")

    cv2.namedWindow("Chon 4 goc ban co")
    cv2.setMouseCallback("Chon 4 goc ban co", mouse_callback)
    cv2.imshow("Chon 4 goc ban co", display_img)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r') or key == ord('R'):
            points.clear()
            display_img = clone.copy()
            cv2.imshow("Chon 4 goc ban co", display_img)
            print("Đã reset, mời chọn lại 4 góc.")
        elif (key == 13 or key == 32) and len(points) == 4:
            break
        elif key == 27:  # ESC
            cv2.destroyAllWindows()
            return None

    cv2.destroyAllWindows()

    real_points = [[int(px / scale), int(py / scale)] for (px, py) in points]
    print(f"\nTọa độ 4 góc đã lưu (copy dòng này để dùng lại lần sau):\ncorners = {real_points}\n")
    return np.array(real_points, dtype=np.float32)

def rotate_image(image, angle):
    """Xoay ảnh vuông theo các góc cố định: 0, 90, -90, 180, -180."""
    if angle == 0:
        return image
    elif angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == -90 or angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif abs(angle) == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    else:
        raise ValueError("Chỉ hỗ trợ các góc xoay: 0, 90, -90, 180, -180")

def batch_warp_chessboard(
    input_dir="dataset_90_45_raw",
    output_dir="dataset_90_45_adjusted",
    board_width=305.0,       # Chiều ngang thực tế của bàn cờ (cạnh 9 cột)
    board_height=345.0,      # Chiều dọc thực tế của bàn cờ (cạnh 10 hàng)
    camera_view="side_cw",   # "front" | "side_cw" | "side_ccw"
    max_size=640,            # Kích thước khung vuông đầu ra
    rotate_angle=None,       # None = tự động xoay theo camera_view; hoặc truyền 0, 90, -90, 180
    padding_ratio=0.03,      # Nới nhẹ lề để quân cờ sát biên không bị cắt mất viền
    fixed_corners=None       # Truyền danh sách 4 tọa độ nếu không muốn click tay lại
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    image_paths = sorted(glob.glob(os.path.join(input_dir, "*.jpg")) +
                         glob.glob(os.path.join(input_dir, "*.png")))

    if not image_paths:
        print(f"Không tìm thấy ảnh nào trong thư mục '{input_dir}'")
        return

    # Bước 1: Xác định 4 góc bàn cờ từ ảnh đầu tiên
    if fixed_corners is not None:
        src_pts = np.array(fixed_corners, dtype=np.float32)
    else:
        src_pts = select_4_corners(image_paths[0])
        if src_pts is None:
            print("Đã hủy thao tác.")
            return

    # Bước 2: Xác định đúng tỷ lệ cạnh ngang/dọc trên ảnh camera và góc xoay dựng đứng
    if camera_view in ("side_cw", "side_ccw"):
        # Quay từ cạnh bên: cạnh 1->2 là chiều dài bàn cờ (board_height), cạnh 2->3 là chiều rộng (board_width)
        effective_w = board_height
        effective_h = board_width
        default_rotate = 90 if camera_view == "side_cw" else -90
    elif camera_view == "front":
        effective_w = board_width
        effective_h = board_height
        default_rotate = 0
    else:
        raise ValueError("camera_view chỉ nhận: 'front', 'side_cw', hoặc 'side_ccw'")

    final_rotate = default_rotate if rotate_angle is None else rotate_angle

    # Tính kích thước nắn theo đúng tỷ lệ thực tế trên góc nhìn camera
    aspect_ratio = effective_w / effective_h
    if effective_w >= effective_h:
        warped_w = max_size
        warped_h = int(round(max_size / aspect_ratio))
    else:
        warped_h = max_size
        warped_w = int(round(max_size * aspect_ratio))

    pad_x = int(round(warped_w * padding_ratio))
    pad_y = int(round(warped_h * padding_ratio))

    dst_pts = np.array([
        [pad_x, pad_y],                                 # Trên - Trái
        [warped_w - 1 - pad_x, pad_y],                  # Trên - Phải
        [warped_w - 1 - pad_x, warped_h - 1 - pad_y],   # Dưới - Phải
        [pad_x, warped_h - 1 - pad_y]                   # Dưới - Trái
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    x_offset = (max_size - warped_w) // 2
    y_offset = (max_size - warped_h) // 2

    print(
        f"Đang xử lý {len(image_paths)} ảnh | Chế độ: {camera_view} | "
        f"Ảnh nắn trước xoay: {warped_w}x{warped_h}px | Khung đầu ra: {max_size}x{max_size}px | "
        f"Xoay: {final_rotate}°..."
    )

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue

        warped = cv2.warpPerspective(img, M, (warped_w, warped_h), flags=cv2.INTER_LANCZOS4)

        canvas = np.zeros((max_size, max_size, 3), dtype=np.uint8)
        canvas[y_offset:y_offset + warped_h, x_offset:x_offset + warped_w] = warped

        final_img = rotate_image(canvas, final_rotate)

        filename = os.path.basename(img_path)
        save_path = os.path.join(output_dir, filename)
        cv2.imwrite(save_path, final_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"Hoàn tất! Đã lưu toàn bộ {len(image_paths)} ảnh chuẩn hóa vào '{output_dir}'.")

if __name__ == "__main__":
    INPUT_FOLDER = "dataset_0_60_raw/images"
    OUTPUT_FOLDER = "dataset_0_60_adjusted/images"

    # Luôn khai báo đúng kích thước thực tế của bàn cờ (không cần tự đảo tay)
    BOARD_WIDTH = 305   # Cạnh ngắn (9 cột)
    BOARD_HEIGHT = 345  # Cạnh dài (10 hàng)

    # Chọn góc quay: "front" (trước mặt), "side_cw" (cạnh bên, xoay 90°), "side_ccw" (cạnh bên, xoay -90°)
    CAMERA_VIEW = "side_cw"

    batch_warp_chessboard(
        input_dir=INPUT_FOLDER,
        output_dir=OUTPUT_FOLDER,
        board_width=BOARD_WIDTH,
        board_height=BOARD_HEIGHT,
        camera_view=CAMERA_VIEW,
        max_size=640,
        rotate_angle=None,  # Để None để tự xoay theo CAMERA_VIEW
        padding_ratio=0.03,
        fixed_corners=None
    )