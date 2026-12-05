"""Luồng chạy thống nhất nhận diện quân cờ và ghi biên bản (hỗ trợ GUI và --no-gui)."""

from __future__ import annotations

from pathlib import Path

import cv2

from xiangqi_recorder.board.geometry import get_board_matrix, get_homography_matrix
from xiangqi_recorder.board.recorder import MoveRecorder
from xiangqi_recorder.config import AppConfig, load_corners
from xiangqi_recorder.constants import ORIENTATION_CYCLE
from xiangqi_recorder.pipeline.visualizer import draw_hud
from xiangqi_recorder.recognition import PieceDetector, create_detector

IMAGE_EXTENSIONS: tuple[str, ...] = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


def list_images_in_dir(source_dir: str | Path) -> list[Path]:
    """Liệt kê và sắp xếp tất cả ảnh hợp lệ trong thư mục nguồn."""
    folder = Path(source_dir)
    images: list[Path] = []
    for pattern in IMAGE_EXTENSIONS:
        images.extend(folder.glob(pattern))
    return sorted(images)


def run_recording_pipeline(
    config: AppConfig,
    detector: PieceDetector | None = None,
    *,
    no_gui: bool = False,
    max_frames: int | None = None,
) -> MoveRecorder:
    """Chạy luồng nhận diện quân cờ và ghi biên bản từ thư mục ảnh, video hoặc IP Camera.

    Args:
        config: Cấu hình tổng thể của phiên chạy.
        detector: Bộ nhận diện quân cờ tùy chọn (nếu None sẽ tự khởi tạo theo config.backend).
        no_gui: True để chạy chế độ headless (không gọi cv2.imshow/waitKey), tự động duyệt
            hết toàn bộ ảnh hoặc toàn bộ khung hình video.
        max_frames: Giới hạn số khung hình xử lý tối đa (hữu ích cho kiểm thử tự động).

    Returns:
        Đối tượng MoveRecorder chứa lịch sử nước đi và đường dẫn file biên bản đã ghi.
    """
    source_path = Path(config.source)
    is_image_folder = source_path.is_dir()

    image_list: list[Path] = []
    cap: cv2.VideoCapture | None = None
    initial_frame = None
    frame_size: tuple[int, int] | None = None

    if is_image_folder:
        image_list = list_images_in_dir(source_path)
        if not image_list:
            raise ValueError(f"Thư mục ảnh trống: '{source_path}'")
        for img_path in image_list:
            probe = cv2.imread(str(img_path))
            if probe is not None:
                frame_size = (probe.shape[1], probe.shape[0])
                break
    else:
        cap = cv2.VideoCapture(config.source)
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở nguồn video/camera: '{config.source}'")
        cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if cap_w > 0 and cap_h > 0:
            frame_size = (cap_w, cap_h)
        else:
            ret, first_frame = cap.read()
            if ret and first_frame is not None:
                initial_frame = first_frame
                frame_size = (first_frame.shape[1], first_frame.shape[0])

    try:
        corners = load_corners(config.corners_file, target_image_size=frame_size)
        active_detector = detector if detector is not None else create_detector(config)

        anchor_x = config.board.anchor_x
        anchor_y = config.board.anchor_y
        orientation = config.board.orientation
        max_dist = config.board.max_dist_threshold
        H, src_pts = get_homography_matrix(corners, orientation)

        header_tag = "" if active_detector.name == "YOLO" else active_detector.name
        window_title = (
            "Xiangqi Auto Move Recorder"
            if active_detector.name == "YOLO"
            else f"Xiangqi Auto Move Recorder ({active_detector.name})"
        )
        show_conf = active_detector.name != "YOLO"
        backend_hud_label = "" if active_detector.name == "YOLO" else active_detector.name

        recorder = MoveRecorder(
            log_path=config.log_file,
            stable_required=1 if is_image_folder else config.board.stable_frames_required,
            red_at_bottom=config.board.red_at_bottom,
            fix_config=config.auto_fix,
            header_tag=header_tag,
        )

        mode_desc = "HEADLESS (--no-gui)" if no_gui else "GUI"
        print(
            f"Đang chạy ghi log tự động [{active_detector.name} | {mode_desc}]. "
            f"Biên bản lưu tại: {config.log_file}"
        )
        if not no_gui:
            print(
                "Phím tắt: 'n/p' = Ảnh sau/trước | '1/2/3/4' = Bật/tắt từng lỗi | "
                "'a' = Bật/tắt tất cả | 'i/j/k/l' = Chỉnh neo | 'r' = Reset neo | "
                "'o' = Xoay | 'f' = Đảo Đỏ/Đen | 's' = Đồng bộ | 'q' = Thoát"
            )

        if no_gui:
            _run_headless_loop(
                is_image_folder=is_image_folder,
                image_list=image_list,
                cap=cap,
                initial_frame=initial_frame,
                detector=active_detector,
                recorder=recorder,
                H=H,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                max_dist=max_dist,
                max_frames=max_frames,
            )
        else:
            _run_gui_loop(
                is_image_folder=is_image_folder,
                image_list=image_list,
                cap=cap,
                initial_frame=initial_frame,
                detector=active_detector,
                recorder=recorder,
                corners=corners,
                H=H,
                src_pts=src_pts,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                default_anchor_x=config.board.anchor_x,
                default_anchor_y=config.board.anchor_y,
                orientation=orientation,
                max_dist=max_dist,
                window_title=window_title,
                backend_hud_label=backend_hud_label,
                show_conf=show_conf,
                max_frames=max_frames,
            )
    finally:
        if cap is not None:
            cap.release()
        if not no_gui:
            cv2.destroyAllWindows()

    print(
        f"\nHoàn tất! Đã lưu tổng cộng {len(recorder.moves_history)} nước đi vào file '{config.log_file}'."
    )
    return recorder


def _run_headless_loop(
    *,
    is_image_folder: bool,
    image_list: list[Path],
    cap: cv2.VideoCapture | None,
    initial_frame,
    detector: PieceDetector,
    recorder: MoveRecorder,
    H,
    anchor_x: float,
    anchor_y: float,
    max_dist: float,
    max_frames: int | None,
) -> None:
    processed = 0

    if is_image_folder:
        for img_path in image_list:
            if max_frames is not None and processed >= max_frames:
                break
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            detections = detector.detect(frame)
            current_board = get_board_matrix(
                detections,
                H,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                max_dist_threshold=max_dist,
            )
            recorder.update(current_board)
            processed += 1
        return

    assert cap is not None
    pending_frame = initial_frame
    while True:
        if max_frames is not None and processed >= max_frames:
            break
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
        else:
            ret, frame = cap.read()
            if not ret:
                break
        detections = detector.detect(frame)
        current_board = get_board_matrix(
            detections,
            H,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
            max_dist_threshold=max_dist,
        )
        recorder.update(current_board)
        processed += 1


def _run_gui_loop(
    *,
    is_image_folder: bool,
    image_list: list[Path],
    cap: cv2.VideoCapture | None,
    initial_frame,
    detector: PieceDetector,
    recorder: MoveRecorder,
    corners: list[list[float]],
    H,
    src_pts,
    anchor_x: float,
    anchor_y: float,
    default_anchor_x: float,
    default_anchor_y: float,
    orientation: str,
    max_dist: float,
    window_title: str,
    backend_hud_label: str,
    show_conf: bool,
    max_frames: int | None,
) -> None:
    img_idx = 0
    processed = 0
    pending_frame = initial_frame

    while True:
        if max_frames is not None and processed >= max_frames:
            break

        if is_image_folder:
            frame = cv2.imread(str(image_list[img_idx]))
            if frame is None:
                img_idx = (img_idx + 1) % len(image_list)
                continue
        else:
            assert cap is not None
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                ret, frame = cap.read()
                if not ret:
                    break

        detections = detector.detect(frame)
        current_board = get_board_matrix(
            detections,
            H,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
            max_dist_threshold=max_dist,
        )
        recorder.update(current_board)
        processed += 1

        vis = draw_hud(
            frame,
            src_pts,
            detections,
            recorder,
            anchor_x,
            anchor_y,
            orientation,
            backend_label=backend_hud_label,
            show_conf=show_conf,
        )
        cv2.imshow(window_title, vis)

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
            orientation = ORIENTATION_CYCLE[
                (ORIENTATION_CYCLE.index(orientation) + 1) % len(ORIENTATION_CYCLE)
            ]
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
            anchor_x, anchor_y = default_anchor_x, default_anchor_y
