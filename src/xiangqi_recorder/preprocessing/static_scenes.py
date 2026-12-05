"""Trích xuất các khung hình tĩnh từ video ván cờ (hỗ trợ cơ bản và kháng bóng đổ LAB)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def select_roi_interactively(video_path: str | Path) -> tuple[int, int, int, int] | None:
    """Mở khung hình ở giây thứ 2 của video để kéo chuột chọn vùng theo dõi (ROI)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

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
        scale = 1280.0 / width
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


def extract_shadow_invariant_map(bgr_image: np.ndarray) -> np.ndarray:
    """Tạo bản đồ đặc trưng triệt tiêu bóng đổ từ không gian màu LAB.

    - Kênh A, B giữ sắc độ bất biến với bóng râm.
    - Kênh L được trừ nền mờ (31x31) để xóa bóng phủ nhưng giữ chi tiết ngón tay và quân cờ.
    """
    blurred_bgr = cv2.GaussianBlur(bgr_image, (5, 5), 0)
    lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    l_bg = cv2.GaussianBlur(l_channel, (31, 31), 0)
    l_detail = cv2.absdiff(l_channel, l_bg)

    feat_map = cv2.merge(
        [
            (l_detail * 0.8).astype(np.uint8),
            a_channel,
            b_channel,
        ]
    )
    return feat_map


def compute_changed_percent(
    prev_feat: np.ndarray,
    curr_feat: np.ndarray,
    diff_threshold: int,
) -> float:
    """Tính tỷ lệ % diện tích pixel thay đổi vượt ngưỡng giữa hai bản đồ đặc trưng."""
    diff = cv2.absdiff(prev_feat, curr_feat)
    if diff.ndim == 3:
        diff_single = np.max(diff, axis=2)
    else:
        diff_single = diff

    _, thresh = cv2.threshold(diff_single, diff_threshold, 255, cv2.THRESH_BINARY)
    return (float(np.count_nonzero(thresh)) / float(thresh.size)) * 100.0


def extract_static_scenes(
    video_path: str | Path,
    output_dir: str | Path = "extracted_frames",
    *,
    method: str = "shadow_invariant",
    static_duration_sec: float = 1.0,
    diff_threshold: int | None = None,
    changed_area_percent: float | None = None,
    min_move_diff_percent: float = 0.40,
    max_move_diff_percent: float = 4.50,
    check_interval_sec: float = 0.2,
    roi: tuple[int, int, int, int] | None = None,
    crop_output: bool = False,
    debug_log: bool = True,
) -> list[Path]:
    """Trích xuất khung hình tĩnh đại diện cho từng thế cờ từ video.

    Args:
        video_path: Đường dẫn file video đầu vào.
        output_dir: Thư mục lưu ảnh trích xuất.
        method: ``"basic"`` (chênh lệch ảnh xám như v1) hoặc
            ``"shadow_invariant"`` (kháng bóng phủ LAB + lọc trùng/vật cản như v2).
        static_duration_sec: Thời gian đứng yên tối thiểu (giây) để chụp 1 frame.
        diff_threshold: Ngưỡng lệch pixel (mặc định 15 cho basic, 12 cho shadow_invariant).
        changed_area_percent: Tỷ lệ % diện tích đổi để coi là đang chuyển động
            (mặc định 0.50 cho basic, 0.35 cho shadow_invariant).
        min_move_diff_percent: Khác biệt tối thiểu so với ảnh lưu trước (shadow_invariant).
        max_move_diff_percent: Khác biệt tối đa của 1 nước đi để chặn tay che (shadow_invariant).
        check_interval_sec: Bước nhảy thời gian kiểm tra giữa 2 khung hình.
        roi: Vùng theo dõi ``(x, y, w, h)`` hoặc None để theo dõi toàn khung.
        crop_output: True nếu chỉ lưu vùng ROI, False để lưu toàn khung hình gốc.
        debug_log: True để in log chi tiết từng mốc thời gian.

    Returns:
        Danh sách đường dẫn các ảnh đã lưu.
    """
    if method not in ("basic", "shadow_invariant"):
        raise ValueError("method chỉ hỗ trợ 'basic' hoặc 'shadow_invariant'.")

    use_shadow = method == "shadow_invariant"
    threshold = (
        diff_threshold if diff_threshold is not None else (12 if use_shadow else 15)
    )
    area_pct = (
        changed_area_percent
        if changed_area_percent is not None
        else (0.35 if use_shadow else 0.5)
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: '{video_path}'")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step_frames = max(1, int(round(fps * check_interval_sec)))

    prev_feat: np.ndarray | None = None
    last_saved_feat: np.ndarray | None = None
    static_start_time: float | None = None
    captured_in_current_static = False
    saved_paths: list[Path] = []
    frame_idx = 0
    last_valid_frame: np.ndarray | None = None
    last_valid_target: np.ndarray | None = None

    print(
        f"\nĐang xử lý ({method}): {video_path} "
        f"(FPS: {fps:.2f}, Bước nhảy: {step_frames} frames)..."
    )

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
                target_area = frame[y : y + h, x : x + w]
            else:
                target_area = frame

            last_valid_frame = frame
            last_valid_target = target_area

            if use_shadow:
                curr_feat = extract_shadow_invariant_map(target_area)
            else:
                gray = cv2.cvtColor(target_area, cv2.COLOR_BGR2GRAY)
                curr_feat = cv2.GaussianBlur(gray, (5, 5), 0)

            if prev_feat is not None:
                changed_percent = compute_changed_percent(prev_feat, curr_feat, threshold)
                is_static = changed_percent < area_pct

                if debug_log:
                    status = "TĨNH" if is_static else "ĐỘNG"
                    print(
                        f"[{current_time:06.2f}s] {status} | Diện tích đổi: {changed_percent:5.2f}%"
                    )

                if is_static:
                    if static_start_time is None:
                        static_start_time = current_time

                    elapsed_static = current_time - static_start_time

                    if (
                        elapsed_static >= static_duration_sec
                        and not captured_in_current_static
                    ):
                        is_valid_board_state = True
                        diff_from_saved_percent = 1.50

                        if use_shadow and last_saved_feat is not None:
                            diff_from_saved_percent = compute_changed_percent(
                                last_saved_feat, curr_feat, threshold
                            )
                            if diff_from_saved_percent < min_move_diff_percent:
                                is_valid_board_state = False
                                if debug_log:
                                    print(
                                        f"  --- [BỎ QUA TRÙNG LẶP] Giống ảnh trước "
                                        f"({diff_from_saved_percent:.2f}% < {min_move_diff_percent}%)"
                                    )
                            elif diff_from_saved_percent > max_move_diff_percent:
                                is_valid_board_state = False
                                if debug_log:
                                    print(
                                        f"  --- [BỎ QUA VẬT CẢN/TAY] Thay đổi quá lớn "
                                        f"({diff_from_saved_percent:.2f}% > {max_move_diff_percent}%)"
                                    )

                        if is_valid_board_state:
                            saved_idx = len(saved_paths) + 1
                            mins = int(current_time // 60)
                            secs = current_time % 60
                            filename = f"frame_{saved_idx:03d}_at_{mins:02d}m{secs:05.2f}s.jpg"
                            save_path = out_dir / filename

                            image_to_save = target_area if crop_output else frame
                            cv2.imwrite(str(save_path), image_to_save)
                            saved_paths.append(save_path)
                            if use_shadow:
                                print(
                                    f"  >>> [ĐÃ LƯU] {filename} (Tĩnh từ {static_start_time:.2f}s "
                                    f"| Khác ảnh trước: {diff_from_saved_percent:.2f}%)"
                                )
                                last_saved_feat = curr_feat.copy()
                            else:
                                print(
                                    f"  >>> [ĐÃ LƯU] {filename} (Tĩnh từ {static_start_time:.2f}s)"
                                )

                        captured_in_current_static = True
                else:
                    static_start_time = None
                    captured_in_current_static = False

            prev_feat = curr_feat

        frame_idx += 1

    if (
        static_start_time is not None
        and not captured_in_current_static
        and last_valid_frame is not None
    ):
        end_time = frame_idx / fps
        if (end_time - static_start_time) >= (static_duration_sec * 0.8):
            saved_idx = len(saved_paths) + 1
            mins = int(end_time // 60)
            secs = end_time % 60
            filename = f"frame_{saved_idx:03d}_at_{mins:02d}m{secs:05.2f}s_end.jpg"
            save_path = out_dir / filename
            image_to_save = (
                last_valid_target
                if (crop_output and last_valid_target is not None)
                else last_valid_frame
            )
            cv2.imwrite(str(save_path), image_to_save)
            saved_paths.append(save_path)
            print(f"  >>> [ĐÃ LƯU CUỐI VIDEO] {filename}")

    cap.release()
    print(f"\nHoàn tất! Đã trích xuất tổng cộng {len(saved_paths)} ảnh vào '{out_dir}'.")
    return saved_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Trích xuất các khung hình tĩnh từ video ván cờ tướng."
    )
    parser.add_argument("video", type=str, help="Đường dẫn file video đầu vào.")
    parser.add_argument(
        "-o", "--output-dir", type=str, default="extracted_frames", help="Thư mục lưu ảnh."
    )
    parser.add_argument(
        "--method",
        choices=("shadow_invariant", "basic"),
        default="shadow_invariant",
        help="Thuật toán phát hiện khung tĩnh.",
    )
    parser.add_argument("--static-sec", type=float, default=1.0)
    parser.add_argument("--interval-sec", type=float, default=0.2)
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), default=None)
    parser.add_argument("--no-roi-gui", action="store_true", help="Không mở cửa sổ chọn ROI.")
    parser.add_argument("--crop-output", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    roi = tuple(args.roi) if args.roi is not None else None
    if roi is None and not args.no_roi_gui:
        roi = select_roi_interactively(args.video)

    extract_static_scenes(
        video_path=args.video,
        output_dir=args.output_dir,
        method=args.method,
        static_duration_sec=args.static_sec,
        check_interval_sec=args.interval_sec,
        roi=roi,
        crop_output=args.crop_output,
        debug_log=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
