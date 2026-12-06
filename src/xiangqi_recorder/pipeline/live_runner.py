"""Tiến trình thử nghiệm độc lập cho IP Camera độ trễ thấp (LatestFrameGrabber + BoardMotionGate).

Chạy hoàn toàn tách biệt với luồng chính (`runner.py` / `xiangqi-record` / `xiangqi-auto-record`)
để người dùng kiểm chứng trực tiếp trước khi quyết định áp dụng làm phương pháp mặc định.

Khởi chạy nhanh:
    xiangqi-live-test --source http://127.0.0.1:5000/video_feed
"""

from __future__ import annotations

import argparse
import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.board.geometry import get_board_matrix, get_homography_matrix
from xiangqi_recorder.board.recorder import MoveRecorder
from xiangqi_recorder.cli import (
    build_record_parser,
    resolve_auto_init_config,
    resolve_live_flags,
    resolve_motion_gate_config,
    resolve_record_config,
)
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
from xiangqi_recorder.pipeline.visualizer import draw_motion_gate_overlay
from xiangqi_recorder.recognition import PieceDetector, create_detector
from xiangqi_recorder.recognition.base import Detection

LIVE_WINDOW_TITLE = "Xiangqi Live-Test (LatestFrame + BoardMotionGate)"


@dataclass
class LiveRunStats:
    """Thống kê hiệu năng của phiên chạy thử nghiệm luồng trực tiếp."""

    frames_processed: int = 0
    yolo_calls: int = 0
    dropped_frames: int = 0
    total_yolo_ms: float = 0.0
    elapsed_seconds: float = 0.0

    @property
    def avg_yolo_ms(self) -> float:
        return (self.total_yolo_ms / self.yolo_calls) if self.yolo_calls > 0 else 0.0

    @property
    def ui_fps(self) -> float:
        return (
            self.frames_processed / self.elapsed_seconds
            if self.elapsed_seconds > 0.0
            else 0.0
        )


def _open_capture(source: str) -> cv2.VideoCapture:
    cleaned = source.strip()
    capture_arg: int | str = int(cleaned) if cleaned.isdigit() else source
    cap = cv2.VideoCapture(capture_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở nguồn video/camera: '{source}'")
    if is_live_stream_source(source):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def run_live_test_pipeline(
    config: AppConfig,
    *,
    auto_init: bool = True,
    auto_init_config: AutoInitConfig | None = None,
    motion_gate_config: MotionGateConfig | None = None,
    detector: PieceDetector | None = None,
    cap: Any | None = None,
    use_grabber: bool | None = None,
    no_gui: bool = False,
    show_mask_preview: bool = True,
    max_frames: int | None = None,
    save_corners_path: str | Path | None = None,
) -> tuple[AutoInitResult | None, MoveRecorder, LiveRunStats]:
    """Chạy tiến trình thử nghiệm độc lập với LatestFrameGrabber và BoardMotionGate."""
    if cap is None and Path(config.source).is_dir():
        raise ValueError(
            "Tiến trình xiangqi-live-test chỉ hỗ trợ luồng IP Camera (RTSP/HTTP), "
            "webcam hoặc file video."
        )

    gate_cfg = motion_gate_config if motion_gate_config is not None else MotionGateConfig()
    live_source = is_live_stream_source(config.source) if cap is None else False
    enable_grabber = live_source if use_grabber is None else bool(use_grabber)

    owns_cap = cap is None
    raw_cap = cap if cap is not None else _open_capture(config.source)
    grabber: LatestFrameGrabber | None = (
        LatestFrameGrabber(raw_cap, auto_start=True) if enable_grabber else None
    )
    stream_cap: Any = grabber if grabber is not None else raw_cap

    init_result: AutoInitResult | None = None
    stats = LiveRunStats()
    run_start = time.perf_counter()

    owns_detector = detector is None
    active_detector: PieceDetector | None = detector
    try:
        if active_detector is None:
            active_detector = create_detector(config)
        locked_config = copy.deepcopy(config)

        roi: tuple[int, int, int, int] | None = None
        roi_padding: tuple[int, int, int, int] = (0, 0, 0, 0)
        first_pending_frame: np.ndarray | None = None

        if auto_init:
            init_result, first_pending_frame = run_auto_calibration_loop(
                stream_cap,
                active_detector,
                auto_init_config,
                is_live_stream=False if grabber is not None else live_source,
                anchor_x=locked_config.board.anchor_x,
                anchor_y=locked_config.board.anchor_y,
                no_gui=no_gui,
            )
            roi = init_result.roi
            roi_padding = init_result.roi_padding
            corners = [pt[:] for pt in init_result.roi_corners]
            locked_config.board.orientation = init_result.orientation
            locked_config.board.red_at_bottom = init_result.red_at_bottom

            if save_corners_path is not None:
                saved_path = save_corners(
                    corners,
                    save_corners_path,
                    image_size=init_result.roi_size,
                )
                print(
                    f"[LIVE-TEST] Đã lưu 4 góc ROI ({init_result.roi_size[0]}x"
                    f"{init_result.roi_size[1]}) tại: '{saved_path}'"
                )
        else:
            ret, first_frame = stream_cap.read()
            if not ret or first_frame is None:
                raise RuntimeError(
                    f"Không đọc được khung hình đầu tiên từ nguồn '{config.source}'."
                )
            first_pending_frame = first_frame
            frame_size = (first_frame.shape[1], first_frame.shape[0])
            corners = load_corners(
                locked_config.corners_file,
                target_image_size=frame_size,
            )

        orientation = locked_config.board.orientation
        anchor_x = locked_config.board.anchor_x
        anchor_y = locked_config.board.anchor_y
        max_dist = locked_config.board.max_dist_threshold
        H, src_pts = get_homography_matrix(corners, orientation)

        gate = BoardMotionGate(H, gate_cfg)
        recorder = MoveRecorder(
            log_path=locked_config.log_file,
            stable_required=gate_cfg.confirm_detections,
            red_at_bottom=locked_config.board.red_at_bottom,
            fix_config=locked_config.auto_fix,
            header_tag="LIVE-TEST",
        )

        # Lấy FPS cho nguồn video offline (không dùng grabber) để tính mốc thời gian chính xác
        video_fps = 30.0
        if grabber is None:
            raw_fps = float(stream_cap.get(cv2.CAP_PROP_FPS))
            if 1.0 <= raw_fps <= 120.0:
                video_fps = raw_fps

        print(
            f"[LIVE-TEST] Khởi chạy thử nghiệm | grabber={grabber is not None} | "
            f"static_duration={gate_cfg.static_duration_sec:.2f}s | "
            f"motion_thresh={gate_cfg.motion_area_percent:.2f}% | "
            f"confirm={gate_cfg.confirm_detections} | log='{locked_config.log_file}'"
        )
        if not no_gui:
            print(
                "[LIVE-TEST] Phím tắt: 'd' = Quét YOLO ngay | 'm' = Ẩn/hiện mask nội bàn cờ | "
                "'s' = Đồng bộ | 'o' = Xoay | 'f' = Đảo Đỏ/Đen | 'q' = Thoát"
            )

        last_detections: list[Detection] = []
        last_board = None
        last_yolo_ms = 0.0
        last_seq = 0
        fps_window_start = time.perf_counter()
        fps_window_frames = 0
        ui_fps = 0.0
        mask_visible = show_mask_preview
        pending = first_pending_frame

        while True:
            if max_frames is not None and stats.frames_processed >= max_frames:
                break

            if pending is not None:
                frame = pending
                pending = None
                now_ts = (
                    time.perf_counter()
                    if grabber is not None
                    else stats.frames_processed / video_fps
                )
            elif grabber is not None:
                ok, frame, seq, ts = grabber.read_latest(last_seq=last_seq, timeout=0.5)
                if not ok or frame is None:
                    if grabber.ended:
                        break
                    if not no_gui and (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                    continue
                last_seq = seq
                now_ts = ts
            else:
                ret, frame = stream_cap.read()
                if not ret or frame is None:
                    break
                now_ts = stats.frames_processed / video_fps

            roi_frame = apply_roi_transform(frame, roi, roi_padding)
            decision = gate.evaluate(roi_frame, now=now_ts)

            if decision.should_detect:
                t_det = time.perf_counter()
                last_detections = active_detector.detect(roi_frame)
                last_yolo_ms = (time.perf_counter() - t_det) * 1000.0
                stats.yolo_calls += 1
                stats.total_yolo_ms += last_yolo_ms

                last_board = get_board_matrix(
                    last_detections,
                    H,
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    max_dist_threshold=max_dist,
                )
                recorder.update(last_board)

                # Nếu chưa khóa xong bàn cờ ban đầu hoặc đang có candidate chờ xác nhận
                # (do lệch nhẹ 1 khung), xin thêm lượt xác nhận kế tiếp thay vì đợi heartbeat
                if recorder.committed_board is None or recorder.candidate_count > 0:
                    gate.request_extra_confirm_if_needed()

            stats.frames_processed += 1
            fps_window_frames += 1
            now_wall = time.perf_counter()
            if (now_wall - fps_window_start) >= 0.5:
                ui_fps = fps_window_frames / (now_wall - fps_window_start)
                fps_window_start = now_wall
                fps_window_frames = 0

            if not no_gui:
                vis = draw_motion_gate_overlay(
                    roi_frame,
                    src_pts,
                    last_detections,
                    recorder,
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    orientation=orientation,
                    decision=decision,
                    static_duration_sec=gate_cfg.static_duration_sec,
                    ui_fps=ui_fps,
                    detect_calls=stats.yolo_calls,
                    last_detect_ms=last_yolo_ms,
                    dropped_frames=grabber.dropped_frames if grabber is not None else 0,
                    backend_label="LIVE-TEST",
                    show_conf=False,
                    show_mask_preview=mask_visible,
                )
                cv2.imshow(LIVE_WINDOW_TITLE, vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("m"):
                    mask_visible = not mask_visible
                elif key == ord("d"):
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
                        (ORIENTATION_CYCLE.index(orientation) + 1)
                        % len(ORIENTATION_CYCLE)
                    ]
                    H, src_pts = get_homography_matrix(corners, orientation)
                    gate.update_homography(H)
                    print(f"[LIVE-TEST] Đã đổi hướng camera sang: {orientation}")
                elif key == ord("i"):
                    anchor_y = max(0.0, round(anchor_y - 0.02, 2))
                elif key == ord("k"):
                    anchor_y = min(1.0, round(anchor_y + 0.02, 2))
                elif key == ord("j"):
                    anchor_x = max(0.0, round(anchor_x - 0.02, 2))
                elif key == ord("l"):
                    anchor_x = min(1.0, round(anchor_x + 0.02, 2))
                elif key == ord("r"):
                    anchor_x = locked_config.board.anchor_x
                    anchor_y = locked_config.board.anchor_y

        stats.elapsed_seconds = time.perf_counter() - run_start
        stats.dropped_frames = grabber.dropped_frames if grabber is not None else 0
        print(
            f"\n[LIVE-TEST] Hoàn tất! Ghi được {len(recorder.moves_history)} nước đi | "
            f"Đã duyệt {stats.frames_processed} khung ({stats.ui_fps:.1f} FPS) | "
            f"Gọi YOLO {stats.yolo_calls} lần (TB {stats.avg_yolo_ms:.1f} ms/lần) | "
            f"Bỏ qua {stats.dropped_frames} khung cũ trong buffer."
        )
        return init_result, recorder, stats
    finally:
        if owns_detector and active_detector is not None:
            close_fn = getattr(active_detector, "close", None)
            if callable(close_fn):
                close_fn()
        if grabber is not None:
            if owns_cap:
                grabber.release()
            else:
                grabber.stop()
        elif owns_cap and raw_cap is not None:
            raw_cap.release()
        if not no_gui:
            cv2.destroyAllWindows()


def build_live_test_parser(prog: str = "xiangqi-live-test") -> argparse.ArgumentParser:
    """Tạo ArgumentParser cho tiến trình độc lập xiangqi-live-test (tái sử dụng cờ của cli.py)."""
    parser = build_record_parser(prog=prog)
    parser.description = (
        "Tiến trình thử nghiệm độc lập cho IP Camera độ trễ thấp "
        "(LatestFrameGrabber + BoardMotionGate chỉ giám sát bên trong bàn cờ)."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho lệnh độc lập xiangqi-live-test."""
    parser = build_live_test_parser()
    args = parser.parse_args(argv)
    config = resolve_record_config(args)
    auto_cfg = resolve_auto_init_config(args)
    gate_cfg = resolve_motion_gate_config(args)
    _, use_grabber = resolve_live_flags(args)

    # Mặc định tự động canh khung 4 quân Xe trừ khi người dùng truyền --corners mà không bật --auto-init
    use_auto_init = bool(args.auto_init or args.corners is None)

    run_live_test_pipeline(
        config,
        auto_init=use_auto_init,
        auto_init_config=auto_cfg,
        motion_gate_config=gate_cfg,
        use_grabber=use_grabber,
        no_gui=args.no_gui,
        show_mask_preview=not args.hide_mask_preview,
        max_frames=args.max_frames,
        save_corners_path=args.save_corners,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
