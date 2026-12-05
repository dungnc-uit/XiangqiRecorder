"""Luồng chạy thống nhất nhận diện quân cờ và ghi biên bản (hỗ trợ GUI và --no-gui)."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.board.geometry import get_board_matrix, get_homography_matrix
from xiangqi_recorder.board.recorder import MoveRecorder
from xiangqi_recorder.config import AppConfig, load_corners, save_corners
from xiangqi_recorder.constants import ORIENTATION_CYCLE
from xiangqi_recorder.pipeline.auto_init import (
    AutoInitConfig,
    AutoInitResult,
    apply_roi_transform,
    is_live_stream_source,
    run_auto_calibration_loop,
)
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


def _open_video_source(source: str) -> cv2.VideoCapture:
    """Mở nguồn video, URL IP Camera (RTSP/HTTP) hoặc webcam theo chỉ số."""
    cleaned = source.strip()
    capture_arg: int | str = int(cleaned) if cleaned.isdigit() else source
    cap = cv2.VideoCapture(capture_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở nguồn video/camera: '{source}'")
    if is_live_stream_source(source):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def run_recording_pipeline(
    config: AppConfig,
    detector: PieceDetector | None = None,
    *,
    no_gui: bool = False,
    max_frames: int | None = None,
    corners_override: Sequence[Sequence[float]] | None = None,
    roi: tuple[int, int, int, int] | None = None,
    roi_padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    existing_cap: Any | None = None,
    initial_frame: np.ndarray | None = None,
) -> MoveRecorder:
    """Chạy luồng nhận diện quân cờ và ghi biên bản từ thư mục ảnh, video hoặc IP Camera.

    Args:
        config: Cấu hình tổng thể của phiên chạy.
        detector: Bộ nhận diện quân cờ tùy chọn (nếu None sẽ tự khởi tạo theo config.backend).
        no_gui: True để chạy chế độ headless (không gọi cv2.imshow/waitKey), tự động duyệt
            hết toàn bộ ảnh hoặc toàn bộ khung hình video.
        max_frames: Giới hạn số khung hình xử lý tối đa (hữu ích cho kiểm thử tự động).
        corners_override: Tọa độ 4 góc bàn cờ trực tiếp (bỏ qua đọc file config.corners_file).
        roi: Vùng cắt cố định (x1, y1, x2, y2) áp dụng lên từng khung hình trước khi nhận diện.
        roi_padding: Phần đệm viền (pad_top, pad_bottom, pad_left, pad_right) sau khi cắt ROI.
        existing_cap: Đối tượng VideoCapture đã mở sẵn (tái sử dụng sau bước Auto-Calibration).
        initial_frame: Khung hình đầu tiên đã đọc sẵn để xử lý ngay không bị bỏ sót.

    Returns:
        Đối tượng MoveRecorder chứa lịch sử nước đi và đường dẫn file biên bản đã ghi.
    """
    source_path = Path(config.source)
    is_image_folder = existing_cap is None and source_path.is_dir()

    image_list: list[Path] = []
    cap: Any | None = existing_cap
    owns_cap = existing_cap is None
    first_pending_frame = initial_frame
    frame_size: tuple[int, int] | None = None
    pad_top, pad_bottom, pad_left, pad_right = roi_padding

    if is_image_folder:
        image_list = list_images_in_dir(source_path)
        if not image_list:
            raise ValueError(f"Thư mục ảnh trống: '{source_path}'")
        for img_path in image_list:
            probe = cv2.imread(str(img_path))
            if probe is not None:
                cropped = apply_roi_transform(probe, roi, roi_padding)
                frame_size = (cropped.shape[1], cropped.shape[0])
                break
    else:
        if cap is None:
            cap = _open_video_source(config.source)

        if roi is not None:
            frame_size = (
                (roi[2] - roi[0]) + pad_left + pad_right,
                (roi[3] - roi[1]) + pad_top + pad_bottom,
            )
        elif first_pending_frame is not None:
            frame_size = (
                first_pending_frame.shape[1] + pad_left + pad_right,
                first_pending_frame.shape[0] + pad_top + pad_bottom,
            )
        else:
            cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if cap_w > 0 and cap_h > 0:
                frame_size = (cap_w + pad_left + pad_right, cap_h + pad_top + pad_bottom)
            else:
                ret, first_frame = cap.read()
                if ret and first_frame is not None:
                    first_pending_frame = first_frame
                    frame_size = (
                        first_frame.shape[1] + pad_left + pad_right,
                        first_frame.shape[0] + pad_top + pad_bottom,
                    )

    try:
        if corners_override is not None:
            corners = [[float(pt[0]), float(pt[1])] for pt in corners_override]
        else:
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
                initial_frame=first_pending_frame,
                roi=roi,
                roi_padding=roi_padding,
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
                initial_frame=first_pending_frame,
                roi=roi,
                roi_padding=roi_padding,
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
        if owns_cap and cap is not None:
            cap.release()
        if not no_gui:
            cv2.destroyAllWindows()

    print(
        f"\nHoàn tất! Đã lưu tổng cộng {len(recorder.moves_history)} nước đi vào file '{config.log_file}'."
    )
    return recorder


def run_auto_recording_pipeline(
    config: AppConfig,
    auto_init_config: AutoInitConfig | None = None,
    detector: PieceDetector | None = None,
    *,
    no_gui: bool = False,
    max_frames: int | None = None,
    save_corners_path: str | Path | None = None,
    cap: Any | None = None,
    is_live_stream: bool | None = None,
) -> tuple[AutoInitResult, MoveRecorder]:
    """Tự động canh khung bàn cờ từ IP Camera/video bằng 4 quân Xe rồi chạy ghi biên bản."""
    if cap is None and Path(config.source).is_dir():
        raise ValueError(
            "Chế độ tự động canh khung (--auto-init) yêu cầu nguồn là luồng IP Camera "
            "(RTSP/HTTP), webcam hoặc file video, không hỗ trợ thư mục ảnh tĩnh."
        )

    owns_cap = cap is None
    active_cap = cap if cap is not None else _open_video_source(config.source)
    live_flag = (
        is_live_stream
        if is_live_stream is not None
        else (is_live_stream_source(config.source) if cap is None else False)
    )

    try:
        active_detector = detector if detector is not None else create_detector(config)
        init_result, first_valid_frame = run_auto_calibration_loop(
            active_cap,
            active_detector,
            auto_init_config,
            is_live_stream=live_flag,
            anchor_x=config.board.anchor_x,
            anchor_y=config.board.anchor_y,
            no_gui=no_gui,
        )

        locked_config = copy.deepcopy(config)
        locked_config.board.orientation = init_result.orientation
        locked_config.board.red_at_bottom = init_result.red_at_bottom

        if save_corners_path is not None:
            saved_path = save_corners(
                init_result.roi_corners,
                save_corners_path,
                image_size=init_result.roi_size,
            )
            roi_w, roi_h = init_result.roi_size
            print(
                f"[AUTO-INIT] Đã lưu 4 góc bàn cờ ROI ({roi_w}x{roi_h}) tại: '{saved_path}'"
            )

        recorder = run_recording_pipeline(
            locked_config,
            detector=active_detector,
            no_gui=no_gui,
            max_frames=max_frames,
            corners_override=init_result.roi_corners,
            roi=init_result.roi,
            roi_padding=init_result.roi_padding,
            existing_cap=active_cap,
            initial_frame=first_valid_frame,
        )
        return init_result, recorder
    finally:
        if owns_cap and active_cap is not None:
            active_cap.release()


def _run_headless_loop(
    *,
    is_image_folder: bool,
    image_list: list[Path],
    cap: Any | None,
    initial_frame: np.ndarray | None,
    roi: tuple[int, int, int, int] | None,
    roi_padding: tuple[int, int, int, int],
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
            frame = apply_roi_transform(frame, roi, roi_padding)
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
            if not ret or frame is None:
                break
        frame = apply_roi_transform(frame, roi, roi_padding)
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
    cap: Any | None,
    initial_frame: np.ndarray | None,
    roi: tuple[int, int, int, int] | None,
    roi_padding: tuple[int, int, int, int],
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
                if not ret or frame is None:
                    break

        frame = apply_roi_transform(frame, roi, roi_padding)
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
