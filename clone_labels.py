import os
import time
import json
import glob

def copy_and_fix_json(src_json, dst_json, dst_image_filename):
    """Đọc JSON gốc, cập nhật đúng tên ảnh mới (imagePath) và lưu sang file đích."""
    # Thử lại tối đa 5 lần để tránh lỗi PermissionError khi Windows đang ghi file
    for _ in range(5):
        try:
            with open(src_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            break
        except (PermissionError, json.JSONDecodeError):
            time.sleep(0.1)
    else:
        return False

    # Cập nhật đúng tên file ảnh cho file JSON mới
    data["imagePath"] = dst_image_filename
    if "imageData" in data:
        data["imageData"] = None  # Xóa dữ liệu ảnh nhúng (nếu có) để file nhẹ hơn

    with open(dst_json, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return True

def watch_and_propagate_json(image_dir="dataset_0_45_adjusted"):
    images = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) +
                    glob.glob(os.path.join(image_dir, "*.png")))

    if len(images) < 2:
        print("Thư mục cần có ít nhất 2 ảnh.")
        return

    # Lưu mốc thời gian sửa đổi gần nhất của tất cả file json
    last_mtimes = {}
    # Lưu mốc thời gian của các file do script tự tạo (để biết file nào chưa bị người dùng sửa tay)
    auto_generated_mtimes = {}

    for img_path in images:
        json_path = os.path.splitext(img_path)[0] + ".json"
        if os.path.exists(json_path):
            last_mtimes[json_path] = os.path.getmtime(json_path)

    print(f"Đang theo dõi file .json trong '{image_dir}'...")
    print("Cứ bấm Ctrl+S (lưu mới hoặc lưu lại nhiều lần) -> Script sẽ tự đồng bộ sang ảnh tiếp theo.\n")

    try:
        while True:
            for i in range(len(images) - 1):
                curr_json = os.path.splitext(images[i])[0] + ".json"
                next_img = images[i + 1]
                next_json = os.path.splitext(next_img)[0] + ".json"

                if os.path.exists(curr_json):
                    curr_mtime = os.path.getmtime(curr_json)
                    prev_mtime = last_mtimes.get(curr_json, 0)

                    # Nếu file hiện tại vừa được tạo mới hoặc vừa bấm Ctrl+S lưu lại
                    if curr_mtime > prev_mtime:
                        last_mtimes[curr_json] = curr_mtime

                        # Kiểm tra xem có được phép ghi đè file kế tiếp không:
                        # 1. File kế tiếp chưa tồn tại
                        # 2. Hoặc file kế tiếp do script tạo ra trước đó và bạn CHƯA sửa tay vào nó
                        can_overwrite = False
                        if not os.path.exists(next_json):
                            can_overwrite = True
                        else:
                            next_mtime = os.path.getmtime(next_json)
                            # Sai số 0.01s để tránh làm tròn timestamp trên Windows
                            if abs(next_mtime - auto_generated_mtimes.get(next_json, -1)) < 0.01:
                                can_overwrite = True

                        if can_overwrite:
                            time.sleep(0.1)
                            ok = copy_and_fix_json(curr_json, next_json, os.path.basename(next_img))
                            if ok:
                                new_mtime = os.path.getmtime(next_json)
                                last_mtimes[next_json] = new_mtime
                                auto_generated_mtimes[next_json] = new_mtime
                                print(f"[Đồng bộ] {os.path.basename(curr_json)} ---> {os.path.basename(next_json)}")
                        else:
                            print(f"[Giữ nguyên] {os.path.basename(next_json)} đã được bạn chỉnh sửa trước đó, không ghi đè.")

            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nĐã dừng chế độ theo dõi.")

if __name__ == "__main__":
    watch_and_propagate_json(image_dir="dataset_0_45_raw")