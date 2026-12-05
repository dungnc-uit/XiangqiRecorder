import cv2
import numpy as np
import os


def select_roi_interactively(video_path):
    """Mở khung hình để kéo chuột chọn vùng theo dõi."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # Đọc tuần tự tới giây thứ 2 để tránh lỗi seek trên MKV
    target_frame = int(fps * 2)
    frame = None
    for _ in range(target_frame):
        ret, temp = cap.read()
        if not ret:
            break
        frame = temp
    cap.release()

    if frame is None:
        print("Không thể đọc khung hình để chọn vùng.")
        return None

    height, width = frame.shape[:2]
    scale = 1.0
    if width > 1280:
        scale = 1280 / width
        display_frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
    else:
        display_frame = frame.copy()

    print("\n--- HƯỚNG DẪN CHỌN VÙNG ---")
    print("Kéo chuột chọn vùng -> Nhấn ENTER/SPACE. Nhấn C để chọn toàn màn hình.")
    roi_scaled = cv2.selectROI("Chon vung theo doi", display_frame, showCrosshair=True)
    cv2.destroyAllWindows()

    x, y, w, h = roi_scaled
    if w == 0 or h == 0:
        return None

    real_roi = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
    print(f"Tọa độ vùng chọn (x, y, w, h): {real_roi}")
    return real_roi


def extract_static_scenes_v2(
        video_path,
        output_dir="extracted_frames",
        static_duration_sec=1.0,
        pixel_diff_threshold=15,  # Độ lệch màu tối thiểu của 1 pixel để coi là có thay đổi (0-255)
        changed_area_percent=0.5,  # Tỷ lệ % diện tích vùng chọn bị thay đổi để kích hoạt reset
        check_interval_sec=0.2,
        roi=None,
        crop_output=False,
        debug_log=True  # In thông số từng giây ra màn hình để dễ tinh chỉnh
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_frames = max(1, int(round(fps * check_interval_sec)))

    prev_gray = None
    static_start_time = None
    captured_in_current_static = False
    saved_count = 0
    frame_idx = 0
    last_valid_frame = None
    last_valid_target = None

    print(f"\nĐang xử lý tuần tự: {video_path} (FPS: {fps:.2f}, Bước nhảy: {step_frames} frames)...")

    while True:
        # Dùng grab() để lướt nhanh qua các frame trung gian mà không bị lỗi keyframe MKV
        ret = cap.grab()
        if not ret:
            break

        if frame_idx % step_frames == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break

            current_time = frame_idx / fps

            if roi is not None:
                x, y, w, h = roi
                target_area = frame[y:y + h, x:x + w]
            else:
                target_area = frame

            last_valid_frame = frame
            last_valid_target = target_area

            gray = cv2.cvtColor(target_area, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if prev_gray is not None:
                # Tính độ lệch của từng pixel
                frame_diff = cv2.absdiff(prev_gray, gray)

                # Đếm số pixel thay đổi vượt ngưỡng nhiễu nén video
                _, thresh = cv2.threshold(frame_diff, pixel_diff_threshold, 255, cv2.THRESH_BINARY)
                changed_pixels = np.count_nonzero(thresh)
                total_pixels = thresh.size
                changed_percent = (changed_pixels / total_pixels) * 100.0

                is_static = changed_percent < changed_area_percent

                if debug_log:
                    status = "TĨNH" if is_static else "ĐỘNG"
                    print(f"[{current_time:06.2f}s] {status} | Diện tích đổi: {changed_percent:5.2f}%")

                if is_static:
                    if static_start_time is None:
                        static_start_time = current_time

                    elapsed_static = current_time - static_start_time

                    if elapsed_static >= static_duration_sec and not captured_in_current_static:
                        saved_count += 1
                        mins = int(current_time // 60)
                        secs = current_time % 60
                        filename = f"frame_{saved_count:03d}_at_{mins:02d}m{secs:05.2f}s.jpg"
                        save_path = os.path.join(output_dir, filename)

                        image_to_save = target_area if crop_output else frame
                        cv2.imwrite(save_path, image_to_save)
                        print(f"  >>> [ĐÃ LƯU] {filename} (Tĩnh từ {static_start_time:.2f}s)")

                        captured_in_current_static = True
                else:
                    static_start_time = None
                    captured_in_current_static = False

            prev_gray = gray

        frame_idx += 1

    # Kiểm tra nốt đoạn tĩnh nằm ở cuối cùng của video (nếu có)
    if static_start_time is not None and not captured_in_current_static and last_valid_frame is not None:
        end_time = frame_idx / fps
        if (end_time - static_start_time) >= (static_duration_sec * 0.8):  # Châm chước 80% thời lượng ở cuối file
            saved_count += 1
            mins = int(end_time // 60)
            secs = end_time % 60
            filename = f"frame_{saved_count:03d}_at_{mins:02d}m{secs:05.2f}s_end.jpg"
            image_to_save = last_valid_target if crop_output else last_valid_frame
            cv2.imwrite(os.path.join(output_dir, filename), image_to_save)
            print(f"  >>> [ĐÃ LƯU CUỐI VIDEO] {filename}")

    cap.release()
    print(f"\nHoàn tất! Đã trích xuất tổng cộng {saved_count} ảnh vào '{output_dir}'.")


if __name__ == "__main__":
    INPUT_VIDEO = "2026-11-14 21-51-39.mkv"

    selected_roi = select_roi_interactively(INPUT_VIDEO)

    extract_static_scenes_v2(
        video_path=INPUT_VIDEO,
        output_dir="dataset_0_45_raw",
        static_duration_sec=1.0,
        pixel_diff_threshold=15,  # Lọc nhiễu nén MKV (tăng lên 20-25 nếu video nhiều hạt nhiễu)
        changed_area_percent=0.5,  # Chỉ cần 0.5% vùng chọn thay đổi là tính có chuyển động
        check_interval_sec=0.2,
        roi=selected_roi,
        crop_output=False,
        debug_log=True  # Bật log để xem chính xác tại sao một đoạn bị bỏ qua
    )