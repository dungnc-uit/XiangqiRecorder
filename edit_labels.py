import os
import glob


def convert_yolo_labels(
        input_label_dir,
        output_label_dir,
        orig_w=1920,
        orig_h=1080
):
    os.makedirs(output_label_dir, exist_ok=True)

    # Kích thước vùng cắt vuông ở tâm (1080x1080) và phần viền bị cắt mỗi bên (420px)
    crop_size = orig_h
    offset_x = (orig_w - crop_size) // 2

    label_paths = glob.glob(os.path.join(input_label_dir, "*.txt"))
    print(f"Tìm thấy {len(label_paths)} file nhãn. Bắt đầu chuyển đổi...")

    for label_path in label_paths:
        filename = os.path.basename(label_path)

        # Bỏ qua file classes.txt nếu có nằm chung trong thư mục
        if filename == "classes.txt":
            continue

        out_label_path = os.path.join(output_label_dir, filename)
        new_labels = []

        with open(label_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            cls_id = parts[0]
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            # Tính lại tọa độ X và chiều rộng W theo khung 1080x1080
            new_x = (x_center * orig_w - offset_x) / crop_size
            new_w = (width * orig_w) / crop_size

            # Chỉ giữ lại các nhãn có tâm nằm trong vùng đã cắt
            if 0.0 <= new_x <= 1.0:
                # Giới hạn viền box trong khoảng [0, 1] phòng trường hợp vật thể nằm sát mép cắt
                x_min = max(0.0, new_x - new_w / 2.0)
                x_max = min(1.0, new_x + new_w / 2.0)
                new_x = (x_min + x_max) / 2.0
                new_w = x_max - x_min

                if new_w > 0:
                    new_labels.append(f"{cls_id} {new_x:.6f} {y_center:.6f} {new_w:.6f} {height:.6f}\n")

        with open(out_label_path, 'w', encoding='utf-8') as f:
            f.writelines(new_labels)

    print("Hoàn tất cập nhật toàn bộ file nhãn!")


# --- CẤU HÌNH ĐƯỜNG DẪN ---
if __name__ == "__main__":
    INPUT_LABELS_DIR = "dataset_0_45_raw/labels"  # Thư mục chứa file .txt gốc (1920x1080)
    OUTPUT_LABELS_DIR = "dataset_0_45_cropted/labels"  # Thư mục lưu file .txt đã chỉnh

    convert_yolo_labels(
        input_label_dir=INPUT_LABELS_DIR,
        output_label_dir=OUTPUT_LABELS_DIR
    )