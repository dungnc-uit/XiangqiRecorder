import cv2
import numpy as np
import os
import glob

def parse_ratio(ratio_str):
    """Chuyển chuỗi tỉ lệ như '1:1', '4:3', '16:9' thành (w_ratio, h_ratio)."""
    parts = ratio_str.strip().split(":")
    if len(parts) != 2:
        raise ValueError("Tỉ lệ phải có dạng 'W:H', ví dụ '1:1' hoặc '4:3'.")
    return float(parts[0]), float(parts[1])

def interactive_crop_preview(image_path, target_w, target_h):
    """
    Mở cửa sổ xem trước khung cắt với tỉ lệ cố định:
    - Kéo chuột trái để di chuyển khung cắt.
    - Phím W/A/S/D hoặc mũi tên để tinh chỉnh từng chút (lên/trái/xuống/phải).
    - Phím + / - để phóng to / thu nhỏ vùng cắt (vẫn giữ nguyên tỉ lệ gốc).
    - ENTER / SPACE để xác nhận cắt toàn bộ thư mục.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Không thể đọc ảnh: {image_path}")
        return None

    img_h, img_w = img.shape[:2]

    # Thu nhỏ cửa sổ hiển thị nếu ảnh gốc quá lớn so với màn hình
    display_scale = 1.0
    if img_w > 1280 or img_h > 800:
        display_scale = min(1280 / img_w, 800 / img_h)

    # Kích thước khung cắt trên ảnh gốc (mặc định đúng bằng target_w x target_h)
    box_w = min(target_w, img_w)
    box_h = int(round(box_w * (target_h / target_w)))
    if box_h > img_h:
        box_h = img_h
        box_w = int(round(box_h * (target_w / target_h)))

    # Đặt khung cắt mặc định ở chính giữa ảnh
    state = {
        "x": (img_w - box_w) // 2,
        "y": (img_h - box_h) // 2,
        "w": box_w,
        "h": box_h,
        "dragging": False,
        "drag_offset_x": 0,
        "drag_offset_y": 0
    }

    def clamp_box():
        state["w"] = max(20, min(state["w"], img_w))
        state["h"] = int(round(state["w"] * (target_h / target_w)))
        if state["h"] > img_h:
            state["h"] = img_h
            state["w"] = int(round(state["h"] * (target_w / target_h)))
        state["x"] = max(0, min(state["x"], img_w - state["w"]))
        state["y"] = max(0, min(state["y"], img_h - state["h"]))

    def mouse_callback(event, mx, my, flags, param):
        # Quy đổi tọa độ chuột về tọa độ ảnh gốc
        rx = int(mx / display_scale)
        ry = int(my / display_scale)

        if event == cv2.EVENT_LBUTTONDOWN:
            if state["x"] <= rx <= state["x"] + state["w"] and state["y"] <= ry <= state["y"] + state["h"]:
                state["dragging"] = True
                state["drag_offset_x"] = rx - state["x"]
                state["drag_offset_y"] = ry - state["y"]
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["x"] = rx - state["drag_offset_x"]
            state["y"] = ry - state["drag_offset_y"]
            clamp_box()
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False

    window_name = "Xem truoc khung cat (Keo chuot / WASD | +/- zoom | ENTER de cat)"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n--- HƯỚNG DẪN ĐIỀU CHỈNH KHUNG CẮT ---")
    print("  • Kéo chuột trái  : Di chuyển khung cắt tự do")
    print("  • W / A / S / D   : Tinh chỉnh vị trí lên / trái / xuống / phải (mỗi bước 5px)")
    print("  • Phím mũi tên    : Tinh chỉnh cực mịn (mỗi bước 1px)")
    print("  • Phím + / -      : Phóng to / thu nhỏ vùng cắt (giữ nguyên tỉ lệ)")
    print("  • ENTER / SPACE   : Xác nhận và cắt hàng loạt")
    print("  • ESC             : Hủy bỏ\n")

    while True:
        # Làm tối vùng bên ngoài khung cắt để dễ quan sát
        overlay = (img * 0.4).astype(np.uint8)
        x, y, w, h = state["x"], state["y"], state["w"], state["h"]
        overlay[y:y+h, x:x+w] = img[y:y+h, x:x+w]

        # Vẽ viền khung cắt và lưới 3x3 hỗ trợ căn chỉnh
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.line(overlay, (x + w // 3, y), (x + w // 3, y + h), (0, 255, 0), 1)
        cv2.line(overlay, (x + 2 * w // 3, y), (x + 2 * w // 3, y + h), (0, 255, 0), 1)
        cv2.line(overlay, (x, y + h // 3), (x + w, y + h // 3), (0, 255, 0), 1)
        cv2.line(overlay, (x, y + 2 * h // 3), (x + w, y + 2 * h // 3), (0, 255, 0), 1)

        info_text = f"Vung cat: {w}x{h} -> Xuat: {target_w}x{target_h} | Pos: ({x}, {y})"
        cv2.putText(overlay, info_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        if display_scale != 1.0:
            disp = cv2.resize(overlay, (int(img_w * display_scale), int(img_h * display_scale)))
        else:
            disp = overlay

        cv2.imshow(window_name, disp)
        key = cv2.waitKeyEx(20)

        if key == -1:
            continue
        elif key in (13, 32):  # ENTER hoặc SPACE
            cv2.destroyAllWindows()
            return (state["x"], state["y"], state["w"], state["h"])
        elif key == 27:  # ESC
            cv2.destroyAllWindows()
            return None
        # Di chuyển bằng W/A/S/D (5px)
        elif key in (ord('w'), ord('W')):
            state["y"] -= 5
        elif key in (ord('s'), ord('S')):
            state["y"] += 5
        elif key in (ord('a'), ord('A')):
            state["x"] -= 5
        elif key in (ord('d'), ord('D')):
            state["x"] += 5
        # Di chuyển mịn bằng phím mũi tên trên Windows (1px)
        elif key == 2490368:  # Up
            state["y"] -= 1
        elif key == 2621440:  # Down
            state["y"] += 1
        elif key == 2424832:  # Left
            state["x"] -= 1
        elif key == 2555904:  # Right
            state["x"] += 1
        # Phóng to / thu nhỏ khung cắt (giữ tỉ lệ)
        elif key in (ord('+'), ord('=')):
            state["w"] = int(state["w"] * 1.05)
        elif key in (ord('-'), ord('_')):
            state["w"] = int(state["w"] * 0.95)

        clamp_box()

def batch_crop_fixed_ratio(
    input_dir="ket_qua_anh",
    output_dir="dataset_0_45_cropted",
    aspect_ratio="1:1",
    target_width=640
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    image_paths = sorted(glob.glob(os.path.join(input_dir, "*.jpg")) +
                         glob.glob(os.path.join(input_dir, "*.png")))

    if not image_paths:
        print(f"Không tìm thấy ảnh nào trong thư mục '{input_dir}'.")
        return

    # 1. Tính chiều cao tự động theo tỉ lệ
    rw, rh = parse_ratio(aspect_ratio)
    target_height = int(round(target_width * (rh / rw)))
    print(f"Cấu hình cắt: Tỉ lệ {aspect_ratio} | Kích thước đầu ra: {target_width}x{target_height}px")

    # 2. Mở cửa sổ xem trước và cho phép điều chỉnh khung cắt
    crop_box = interactive_crop_preview(image_paths[0], target_width, target_height)
    if crop_box is None:
        print("Đã hủy thao tác.")
        return

    x, y, w, h = crop_box
    print(f"Đang cắt {len(image_paths)} ảnh tại vùng (x={x}, y={y}, w={w}, h={h})...")

    # 3. Cắt hàng loạt toàn bộ thư mục
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue

        cropped = img[y:y+h, x:x+w]

        # Resize về đúng kích thước target_width x target_height nếu người dùng có phóng to/thu nhỏ khung cắt
        if w != target_width or h != target_height:
            cropped = cv2.resize(cropped, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)

        save_path = os.path.join(output_dir, os.path.basename(img_path))
        cv2.imwrite(save_path, cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"Hoàn tất! Đã lưu {len(image_paths)} ảnh vào '{output_dir}'.")

if __name__ == "__main__":
    # Nhập trực tiếp hoặc chỉnh sẵn thông số tại đây
    INPUT_FOLDER = "dataset_90_45_raw/images"
    OUTPUT_FOLDER = "dataset_90_45_cropted/images"

    ratio = input("Nhập tỉ lệ muốn cắt (ví dụ 1:1, 4:3, 16:9) [mặc định 1:1]: ").strip() or "1:1"
    width_str = input("Nhập chiều rộng đầu ra (px) [mặc định 640]: ").strip() or "640"

    batch_crop_fixed_ratio(
        input_dir=INPUT_FOLDER,
        output_dir=OUTPUT_FOLDER,
        aspect_ratio=ratio,
        target_width=int(width_str)
    )