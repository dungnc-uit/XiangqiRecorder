"""Luồng chạy thống nhất nhận diện quân cờ và ghi biên bản (hỗ trợ GUI, --no-gui và MotionGate)."""

from __future__ import annotations

import copy
import time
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
from xiangqi_recorder.pipeline.stream import (
    BoardMotionGate,
    LatestFrameGrabber,
    MotionGateConfig,
)
from xiangqi_recorder.pipeline.visualizer import draw_hud, draw_motion_gate_overlay
from xiangqi_recorder.recognition import PieceDetector, create_detector
from xiangqi_recorder.recognition.base import Detection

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


def _resolve_video_fps(cap: Any) -> float:
    """Đọc FPS hợp lệ cho nguồn video offline (fallback 30.0 FPS)."""
    if cap is not None and hasattr(cap, "get"):
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if 1.0 <= raw_fps <= 120.0:
            return raw_fps
    return 30.0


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
    motion_gate: bool | None = None,
    motion_gate_config: MotionGateConfig | None = None,
    use_grabber: bool | None = None,
    is_live_stream: bool | None = None,
    show_mask_preview: bool = True,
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
        existing_cap: Đối tượng VideoCapture (hoặc LatestFrameGrabber) đã mở sẵn.
        initial_frame: Khung hình đầu tiên đã đọc sẵn để xử lý ngay không bị bỏ sót.
        motion_gate: Bật/tắt ``BoardMotionGate`` (chỉ gọi AI khi bên trong bàn cờ vừa đứng yên).
            Mặc định ``None``: tự bật cho luồng live (RTSP/HTTP/webcam), tắt cho video/ảnh offline.
        motion_gate_config: Tham số cấu hình cho ``BoardMotionGate``.
        use_grabber: Bật/tắt luồng nền ``LatestFrameGrabber`` xả buffer camera.
            Mặc định ``None``: tự bật cho luồng live, tắt cho video/ảnh offline.
        is_live_stream: Ghi đè cờ nhận biết nguồn live stream (nếu None sẽ tự suy từ config.source).
        show_mask_preview: Hiển thị ô xem trước vùng giám sát tĩnh nội bàn cờ trong GUI khi bật MotionGate.

    Returns:
        Đối tượng MoveRecorder chứa lịch sử nước đi và đường dẫn file biên bản đã ghi.
    """
    source_path = Path(config.source)
    is_image_folder = existing_cap is None and source_path.is_dir()

    live_flag = (
        is_live_stream
        if is_live_stream is not None
        else (
            False
            if (is_image_folder or existing_cap is not None)
            else is_live_stream_source(config.source)
        )
    )
    enable_motion_gate = (
        False
        if is_image_folder
        else (live_flag if motion_gate is None else bool(motion_gate))
    )
    enable_grabber = (
        False
        if is_image_folder
        else (live_flag if use_grabber is None else bool(use_grabber))
    )

    image_list: list[Path] = []
    raw_cap: Any | None = existing_cap
    owns_cap = existing_cap is None
    grabber: LatestFrameGrabber | None = None
    owns_grabber = False
    stream_cap: Any | None = None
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
        if raw_cap is None:
            raw_cap = _open_video_source(config.source)

        if isinstance(raw_cap, LatestFrameGrabber):
            grabber = raw_cap
            owns_grabber = False
            stream_cap = raw_cap
        elif enable_grabber:
            grabber = LatestFrameGrabber(raw_cap, auto_start=True)
            owns_grabber = True
            stream_cap = grabber
        else:
            stream_cap = raw_cap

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
            cap_w = int(stream_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cap_h = int(stream_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if cap_w > 0 and cap_h > 0:
                frame_size = (cap_w + pad_left + pad_right, cap_h + pad_top + pad_bottom)
            else:
                ret, first_frame = stream_cap.read()
                if ret and first_frame is not None:
                    first_pending_frame = first_frame
                    frame_size = (
                        first_frame.shape[1] + pad_left + pad_right,
                        first_frame.shape[0] + pad_top + pad_bottom,
                    )

    owns_detector = detector is None
    active_detector: PieceDetector | None = detector
    try:
        if corners_override is not None:
            corners = [[float(pt[0]), float(pt[1])] for pt in corners_override]
        else:
            corners = load_corners(config.corners_file, target_image_size=frame_size)

        if active_detector is None:
            active_detector = create_detector(config)

        anchor_x = config.board.anchor_x
        anchor_y = config.board.anchor_y
        orientation = config.board.orientation
        max_dist = config.board.max_dist_threshold
        H, src_pts = get_homography_matrix(corners, orientation)

        gate_cfg = motion_gate_config if motion_gate_config is not None else MotionGateConfig()
        gate = BoardMotionGate(H, gate_cfg) if enable_motion_gate else None

        header_tag = "" if active_detector.name == "YOLO" else active_detector.name
        window_title = (
            "Xiangqi Auto Move Recorder"
            if active_detector.name == "YOLO"
            else f"Xiangqi Auto Move Recorder ({active_detector.name})"
        )
        show_conf = active_detector.name != "YOLO"
        backend_hud_label = "" if active_detector.name == "YOLO" else active_detector.name

        if is_image_folder:
            stable_required = 1
        elif enable_motion_gate:
            stable_required = gate_cfg.confirm_detections
        else:
            stable_required = config.board.stable_frames_required

        recorder = MoveRecorder(
            log_path=config.log_file,
            stable_required=stable_required,
            red_at_bottom=config.board.red_at_bottom,
            fix_config=config.auto_fix,
            header_tag=header_tag,
        )

        mode_desc = "HEADLESS (--no-gui)" if no_gui else "GUI"
        gate_desc = (
            f"MotionGate=ON (tinh>={gate_cfg.static_duration_sec:.2f}s, "
            f"confirm={gate_cfg.confirm_detections})"
            if enable_motion_gate
            else f"MotionGate=OFF (continuous, stable={stable_required})"
        )
        grabber_desc = "Grabber=ON" if grabber is not None else "Grabber=OFF"
        print(
            f"Đang chạy ghi log tự động [{active_detector.name} | {mode_desc} | "
            f"{gate_desc} | {grabber_desc}]. Biên bản lưu tại: {config.log_file}"
        )
        if not no_gui:
            extra_keys = " | 'd' = Quét AI ngay | 'm' = Ẩn/hiện mask tĩnh" if gate is not None else ""
            print(
                "Phím tắt: 'n/p' = Ảnh sau/trước | '1/2/3/4' = Bật/tắt từng lỗi | "
                "'a' = Bật/tắt tất cả | 'i/j/k/l' = Chỉnh neo | 'r' = Reset neo | "
                f"'o' = Xoay | 'f' = Đảo Đỏ/Đen | 's' = Đồng bộ{extra_keys} | 'q' = Thoát"
            )

        run_start = time.perf_counter()
        if no_gui:
            stats = _run_headless_loop(
                is_image_folder=is_image_folder,
                image_list=image_list,
                cap=stream_cap,
                grabber=grabber,
                initial_frame=first_pending_frame,
                roi=roi,
                roi_padding=roi_padding,
                detector=active_detector,
                recorder=recorder,
                gate=gate,
                H=H,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                max_dist=max_dist,
                max_frames=max_frames,
            )
        else:
            stats = _run_gui_loop(
                is_image_folder=is_image_folder,
                image_list=image_list,
                cap=stream_cap,
                grabber=grabber,
                initial_frame=first_pending_frame,
                roi=roi,
                roi_padding=roi_padding,
                detector=active_detector,
                recorder=recorder,
                gate=gate,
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
                show_mask_preview=show_mask_preview,
                max_frames=max_frames,
            )
        elapsed = time.perf_counter() - run_start
    finally:
        if owns_detector and active_detector is not None:
            close_fn = getattr(active_detector, "close", None)
            if callable(close_fn):
                close_fn()
        if grabber is not None and owns_grabber:
            if owns_cap:
                grabber.release()
            else:
                grabber.stop()
        elif owns_cap and raw_cap is not None:
            raw_cap.release()
        if not no_gui:
            cv2.destroyAllWindows()

    if enable_motion_gate or grabber is not None:
        frames_done = stats["frames_processed"]
        detect_calls = stats["detect_calls"]
        avg_ms = (stats["total_detect_ms"] / detect_calls) if detect_calls > 0 else 0.0
        ui_fps = (frames_done / elapsed) if elapsed > 0.0 else 0.0
        dropped = grabber.dropped_frames if grabber is not None else 0
        print(
            f"\nHoàn tất! Đã lưu {len(recorder.moves_history)} nước đi vào '{config.log_file}' | "
            f"Duyệt {frames_done} khung ({ui_fps:.1f} FPS) | "
            f"Gọi AI {detect_calls} lần (TB {avg_ms:.1f} ms/lần) | "
            f"Xả {dropped} khung cũ trong buffer."
        )
    else:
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
    motion_gate: bool | None = None,
    motion_gate_config: MotionGateConfig | None = None,
    use_grabber: bool | None = None,
    show_mask_preview: bool = True,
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
    enable_grabber = live_flag if use_grabber is None else bool(use_grabber)
    enable_motion_gate = live_flag if motion_gate is None else bool(motion_gate)

    grabber: LatestFrameGrabber | None = None
    owns_grabber = False
    if isinstance(active_cap, LatestFrameGrabber):
        grabber = active_cap
        stream_cap: Any = active_cap
    elif enable_grabber:
        grabber = LatestFrameGrabber(active_cap, auto_start=True)
        owns_grabber = True
        stream_cap = grabber
    else:
        stream_cap = active_cap

    owns_detector = detector is None
    active_detector: PieceDetector | None = detector
    try:
        if active_detector is None:
            active_detector = create_detector(config)
        init_result, first_valid_frame = run_auto_calibration_loop(
            stream_cap,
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
            existing_cap=stream_cap,
            initial_frame=first_valid_frame,
            motion_gate=enable_motion_gate,
            motion_gate_config=motion_gate_config,
            use_grabber=False,
            is_live_stream=live_flag,
            show_mask_preview=show_mask_preview,
        )
        return init_result, recorder
    finally:
        if owns_detector and active_detector is not None:
            close_fn = getattr(active_detector, "close", None)
            if callable(close_fn):
                close_fn()
        if grabber is not None and owns_grabber:
            if owns_cap:
                grabber.release()
            else:
                grabber.stop()
        elif owns_cap and active_cap is not None:
            active_cap.release()


def _run_headless_loop(
    *,
    is_image_folder: bool,
    image_list: list[Path],
    cap: Any | None,
    grabber: LatestFrameGrabber | None,
    initial_frame: np.ndarray | None,
    roi: tuple[int, int, int, int] | None,
    roi_padding: tuple[int, int, int, int],
    detector: PieceDetector,
    recorder: MoveRecorder,
    gate: BoardMotionGate | None,
    H,
    anchor_x: float,
    anchor_y: float,
    max_dist: float,
    max_frames: int | None,
) -> dict[str, Any]:
    processed = 0
    detect_calls = 0
    total_detect_ms = 0.0

    if is_image_folder:
        for img_path in image_list:
            if max_frames is not None and processed >= max_frames:
                break
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            frame = apply_roi_transform(frame, roi, roi_padding)
            t0 = time.perf_counter()
            detections = detector.detect(frame)
            total_detect_ms += (time.perf_counter() - t0) * 1000.0
            detect_calls += 1
            current_board = get_board_matrix(
                detections,
                H,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                max_dist_threshold=max_dist,
            )
            recorder.update(current_board)
            processed += 1
        return {
            "frames_processed": processed,
            "detect_calls": detect_calls,
            "total_detect_ms": total_detect_ms,
        }

    assert cap is not None
    video_fps = _resolve_video_fps(cap) if grabber is None else 30.0
    pending_frame = initial_frame
    last_seq = 0

    while True:
        if max_frames is not None and processed >= max_frames:
            break
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
            now_ts = time.perf_counter() if grabber is not None else processed / video_fps
        elif grabber is not None:
            ok, frame, seq, ts = grabber.read_latest(last_seq=last_seq, timeout=0.5)
            if not ok or frame is None:
                if grabber.ended:
                    break
                continue
            last_seq = seq
            now_ts = ts
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            now_ts = processed / video_fps

        frame = apply_roi_transform(frame, roi, roi_padding)

        if gate is not None:
            decision = gate.evaluate(frame, now=now_ts)
            if decision.should_detect:
                t0 = time.perf_counter()
                detections = detector.detect(frame)
                total_detect_ms += (time.perf_counter() - t0) * 1000.0
                detect_calls += 1
                current_board = get_board_matrix(
                    detections,
                    H,
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    max_dist_threshold=max_dist,
                )
                recorder.update(current_board)
                if recorder.committed_board is None or recorder.candidate_count > 0:
                    gate.request_extra_confirm_if_needed()
        else:
            t0 = time.perf_counter()
            detections = detector.detect(frame)
            total_detect_ms += (time.perf_counter() - t0) * 1000.0
            detect_calls += 1
            current_board = get_board_matrix(
                detections,
                H,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                max_dist_threshold=max_dist,
            )
            recorder.update(current_board)

        processed += 1

    return {
        "frames_processed": processed,
        "detect_calls": detect_calls,
        "total_detect_ms": total_detect_ms,
    }


def _run_gui_loop(
    *,
    is_image_folder: bool,
    image_list: list[Path],
    cap: Any | None,
    grabber: LatestFrameGrabber | None,
    initial_frame: np.ndarray | None,
    roi: tuple[int, int, int, int] | None,
    roi_padding: tuple[int, int, int, int],
    detector: PieceDetector,
    recorder: MoveRecorder,
    gate: BoardMotionGate | None,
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
    show_mask_preview: bool,
    max_frames: int | None,
) -> dict[str, Any]:
    img_idx = 0
    processed = 0
    detect_calls = 0
    total_detect_ms = 0.0
    last_detect_ms = 0.0
    pending_frame = initial_frame
    last_seq = 0
    video_fps = _resolve_video_fps(cap) if (not is_image_folder and grabber is None) else 30.0
    last_detections: list[Detection] = []
    last_board = None
    mask_visible = show_mask_preview

    fps_window_start = time.perf_counter()
    fps_window_frames = 0
    ui_fps = 0.0

    while True:
        if max_frames is not None and processed >= max_frames:
            break

        if is_image_folder:
            frame = cv2.imread(str(image_list[img_idx]))
            if frame is None:
                img_idx = (img_idx + 1) % len(image_list)
                continue
            now_ts = float(processed)
        else:
            assert cap is not None
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
                now_ts = time.perf_counter() if grabber is not None else processed / video_fps
            elif grabber is not None:
                ok, frame, seq, ts = grabber.read_latest(last_seq=last_seq, timeout=0.5)
                if not ok or frame is None:
                    if grabber.ended:
                        break
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                    continue
                last_seq = seq
                now_ts = ts
            else:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                now_ts = processed / video_fps

        frame = apply_roi_transform(frame, roi, roi_padding)

        decision = None
        if gate is not None:
            decision = gate.evaluate(frame, now=now_ts)
            if decision.should_detect:
                t0 = time.perf_counter()
                last_detections = detector.detect(frame)
                last_detect_ms = (time.perf_counter() - t0) * 1000.0
                total_detect_ms += last_detect_ms
                detect_calls += 1
                last_board = get_board_matrix(
                    last_detections,
                    H,
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    max_dist_threshold=max_dist,
                )
                recorder.update(last_board)
                if recorder.committed_board is None or recorder.candidate_count > 0:
                    gate.request_extra_confirm_if_needed()
        else:
            t0 = time.perf_counter()
            last_detections = detector.detect(frame)
            last_detect_ms = (time.perf_counter() - t0) * 1000.0
            total_detect_ms += last_detect_ms
            detect_calls += 1
            last_board = get_board_matrix(
                last_detections,
                H,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                max_dist_threshold=max_dist,
            )
            recorder.update(last_board)

        processed += 1
        fps_window_frames += 1
        now_wall = time.perf_counter()
        if (now_wall - fps_window_start) >= 0.5:
            ui_fps = fps_window_frames / (now_wall - fps_window_start)
            fps_window_start = now_wall
            fps_window_frames = 0

        if gate is not None and decision is not None:
            vis = draw_motion_gate_overlay(
                frame,
                src_pts,
                last_detections,
                recorder,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                orientation=orientation,
                decision=decision,
                static_duration_sec=gate.config.static_duration_sec,
                ui_fps=ui_fps,
                detect_calls=detect_calls,
                last_detect_ms=last_detect_ms,
                dropped_frames=grabber.dropped_frames if grabber is not None else 0,
                backend_label=backend_hud_label,
                show_conf=show_conf,
                show_mask_preview=mask_visible,
            )
        else:
            vis = draw_hud(
                frame,
                src_pts,
                last_detections,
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
        elif key == ord("m") and gate is not None:
            mask_visible = not mask_visible
        elif key == ord("d") and gate is not None:
            gate.request_force_detect()
        elif key == ord("s") and last_board is not None:
            recorder.force_sync_board(last_board)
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
            if gate is not None:
                gate.update_homography(H)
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

    return {
        "frames_processed": processed,
        "detect_calls": detect_calls,
        "total_detect_ms": total_detect_ms,
    }
