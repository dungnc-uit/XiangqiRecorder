import cv2
import numpy as np
import os


def select_roi_interactively(video_path):
    """Mở khung hình để kéo chuột chọn vùng theo dõi."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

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


def extract_shadow_invariant_map(bgr_image):
    """
    Tạo bản đồ đặc trưng triệt tiêu bóng đổ:
    - Kênh A, B của LAB giữ sắc độ bất biến với bóng râm.
    - Kênh L được trừ nền mờ (31x31) để xóa bóng phủ nhưng giữ chi tiết ngón tay và quân cờ.
    """
    blurred_bgr = cv2.GaussianBlur(bgr_image, (5, 5), 0)
    lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    l_bg = cv2.GaussianBlur(l_channel, (31, 31), 0)
    l_detail = cv2.absdiff(l_channel, l_bg)

    feat_map = cv2.merge([
        (l_detail * 0.8).astype(np.uint8),
        a_channel,
        b_channel
    ])
    return feat_map


def extract_static_scenes_v8(
        video_path,
        output_dir="extracted_frames",
        static_duration_sec=1.0,
        color_diff_threshold=12,
        changed_area_percent=0.35,  # Nhạy hơn một chút (0.35%) để bắt được rung tay nhẹ
        min_move_diff_percent=0.40,  # Khác biệt tối thiểu để tính là 1 nước đi (tránh trùng lặp)
        max_move_diff_percent=4.50,  # Khác biệt tối đa của 1 nước đi (vượt mức này là có tay che bàn cờ)
        check_interval_sec=0.2,
        roi=None,
        crop_output=False,
        debug_log=True
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_frames = max(1, int(round(fps * check_interval_sec)))

    prev_feat = None
    last_saved_feat = None
    static_start_time = None
    captured_in_current_static = False
    saved_count = 0
    frame_idx = 0
    last_valid_frame = None
    last_valid_target = None

    print(f"\nĐang xử lý (V8 - Kháng bóng phủ + Chặn tay khựng lại): {video_path} (FPS: {fps:.2f})...")

    while True:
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

            curr_feat = extract_shadow_invariant_map(target_area)

            if prev_feat is not None:
                diff_3ch = cv2.absdiff(prev_feat, curr_feat)
                max_diff = np.max(diff_3ch, axis=2)

                _, thresh = cv2.threshold(max_diff, color_diff_threshold, 255, cv2.THRESH_BINARY)
                changed_percent = (np.count_nonzero(thresh) / thresh.size) * 100.0

                is_static = changed_percent < changed_area_percent

                if debug_log:
                    status = "TĨNH" if is_static else "ĐỘNG"
                    print(f"[{current_time:06.2f}s] {status} | Diện tích đổi: {changed_percent:5.2f}%")

                if is_static:
                    if static_start_time is None:
                        static_start_time = current_time

                    elapsed_static = current_time - static_start_time

                    if elapsed_static >= static_duration_sec and not captured_in_current_static:
                        is_valid_board_state = True
                        diff_from_saved_percent = 1.50  # Giá trị mặc định cho frame đầu tiên

                        if last_saved_feat is not None:
                            saved_diff_3ch = cv2.absdiff(last_saved_feat, curr_feat)
                            max_saved_diff = np.max(saved_diff_3ch, axis=2)
                            _, thresh_saved = cv2.threshold(max_saved_diff, color_diff_threshold, 255,
                                                            cv2.THRESH_BINARY)
                            diff_from_saved_percent = (np.count_nonzero(thresh_saved) / thresh_saved.size) * 100.0

                            # Khóa 1: Quá giống ảnh trước -> Bỏ qua (trùng thế cờ)
                            if diff_from_saved_percent < min_move_diff_percent:
                                is_valid_board_state = False
                                if debug_log:
                                    print(
                                        f"  --- [BỎ QUA TRÙNG LẶP] Giống ảnh trước ({diff_from_saved_percent:.2f}% < {min_move_diff_percent}%)")

                            # Khóa 2: Khác quá nhiều so với ảnh trước -> Có bàn tay/vật thể lạ đang khựng trên bàn cờ
                            elif diff_from_saved_percent > max_move_diff_percent:
                                is_valid_board_state = False
                                if debug_log:
                                    print(
                                        f"  --- [BỎ QUA VẬT CẢN/TAY] Thay đổi quá lớn ({diff_from_saved_percent:.2f}% > {max_move_diff_percent}%), chờ rút tay...")

                        if is_valid_board_state:
                            saved_count += 1
                            mins = int(current_time // 60)
                            secs = current_time % 60
                            filename = f"frame_{saved_count:03d}_at_{mins:02d}m{secs:05.2f}s.jpg"
                            save_path = os.path.join(output_dir, filename)

                            image_to_save = target_area if crop_output else frame
                            cv2.imwrite(save_path, image_to_save)
                            print(
                                f"  >>> [ĐÃ LƯU] {filename} (Tĩnh từ {static_start_time:.2f}s | Khác ảnh trước: {diff_from_saved_percent:.2f}%)")

                            last_saved_feat = curr_feat.copy()

                        captured_in_current_static = True
                else:
                    static_start_time = None
                    captured_in_current_static = False

            prev_feat = curr_feat

        frame_idx += 1

    # Kiểm tra đoạn tĩnh cuối video
    if static_start_time is not None and not captured_in_current_static and last_valid_frame is not None:
        end_time = frame_idx / fps
        if (end_time - static_start_time) >= (static_duration_sec * 0.8):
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
    INPUT_VIDEO = "raw_videos/90_45.mkv"

    # selected_roi = (420, 132, 1078, 816)
    selected_roi = select_roi_interactively(INPUT_VIDEO)

    extract_static_scenes_v8(
        video_path=INPUT_VIDEO,
        output_dir="dataset_90_45_raw/images",
        static_duration_sec=1.0,
        color_diff_threshold=12,
        changed_area_percent=0.35,
        min_move_diff_percent=0.40,
        max_move_diff_percent=4.50,  # Chặn toàn bộ các frame có tay người khựng lại trên bàn cờ
        check_interval_sec=0.2,
        roi=selected_roi,
        crop_output=False,
        debug_log=True
    )