"""Giao diện dòng lệnh (CLI) cho XiangqiRecorder."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from xiangqi_recorder.config import AppConfig, load_config
from xiangqi_recorder.constants import ORIENTATION_CYCLE
from xiangqi_recorder.pipeline.auto_init import ROI_MODES, AutoInitConfig
from xiangqi_recorder.pipeline.runner import (
    run_auto_recording_pipeline,
    run_recording_pipeline,
)
from xiangqi_recorder.pipeline.stream import MotionGateConfig
from xiangqi_recorder.recognition import is_yolo_backend, normalize_backend_name

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

CLI_BACKEND_CHOICES: tuple[str, ...] = (
    "yolo",
    "yolo-hailo",
    "yolo_hailo",
    "ric-cnn-hough",
    "ric-cnn-ellipse",
    "ric-cnn-onnx-hough",
    "ric-cnn-onnx-ellipse",
    "ric_cnn_hough",
    "ric_cnn_ellipse",
    "ric_cnn_onnx_hough",
    "ric_cnn_onnx_ellipse",
)


def build_record_parser(prog: str = "xiangqi-record") -> argparse.ArgumentParser:
    """Tạo ArgumentParser cho lệnh xiangqi-record (và alias xiangqi-auto-record)."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Tự động nhận diện quân cờ tướng và ghi biên bản ván đấu.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Đường dẫn file cấu hình YAML (mặc định: configs/default.yaml nếu tồn tại).",
    )
    parser.add_argument(
        "--backend",
        choices=CLI_BACKEND_CHOICES,
        default=None,
        help=(
            "Chọn bộ nhận diện quân cờ: yolo | yolo-hailo | ric-cnn-hough | "
            "ric-cnn-ellipse | ric-cnn-onnx-hough | ric-cnn-onnx-ellipse."
        ),
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Thư mục ảnh, file video, chỉ số webcam hoặc URL IP Camera (RTSP/HTTP).",
    )
    parser.add_argument(
        "--corners",
        type=str,
        default=None,
        help="Đường dẫn file JSON chứa tọa độ 4 góc bàn cờ (không cần khi dùng --auto-init).",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Đường dẫn file biên bản .txt đầu ra.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ghi đè đường dẫn file trọng số mô hình (.pt, .hef, .pth hoặc .onnx).",
    )
    parser.add_argument(
        "--orientation",
        choices=ORIENTATION_CYCLE,
        default=None,
        help="Hướng xoay camera bàn cờ: 0 | 90_cw | 90_ccw.",
    )
    side_group = parser.add_mutually_exclusive_group()
    side_group.add_argument(
        "--red-at-bottom",
        action="store_true",
        default=None,
        help="Đặt phe Đỏ ở phía dưới bàn cờ (hàng 9).",
    )
    side_group.add_argument(
        "--red-at-top",
        action="store_true",
        default=None,
        help="Đặt phe Đỏ ở phía trên bàn cờ (hàng 0).",
    )
    parser.add_argument(
        "--anchor-x",
        type=float,
        default=None,
        help="Tọa độ điểm neo tương đối theo trục X trong bbox (0.0 -> 1.0).",
    )
    parser.add_argument(
        "--anchor-y",
        type=float,
        default=None,
        help="Tọa độ điểm neo tương đối theo trục Y trong bbox (0.0 -> 1.0).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Ngưỡng độ tin cậy tối thiểu để chấp nhận quân cờ.",
    )
    parser.add_argument(
        "--stable-frames",
        type=int,
        default=None,
        help="Số khung hình ổn định liên tiếp cần thiết (chế độ video/camera).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Chạy chế độ headless (không mở cửa sổ OpenCV, phù hợp kiểm thử tự động hàng loạt).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Giới hạn số khung hình xử lý tối đa.",
    )

    auto_group = parser.add_argument_group(
        "Auto-Calibration (--auto-init)",
        "Tự động canh khung ROI, 4 góc và chiều bàn cờ từ IP Camera/video bằng 4 quân Xe.",
    )
    auto_group.add_argument(
        "--auto-init",
        action="store_true",
        help="Bật chế độ tự động canh khung bằng Sliding Window + 4 quân Xe (không cần --corners).",
    )
    auto_group.add_argument(
        "--roi-mode",
        choices=ROI_MODES,
        default="square-crop",
        help=(
            "Chế độ chuẩn hóa ROI cho YOLO: square-crop (vuông 1:1 từ ảnh gốc, tự fallback "
            "letterbox nếu vượt biên - mặc định) | letterbox (cắt ôm bàn + đệm viền xám 114 "
            "thành 1:1) | tight (cắt chữ nhật ôm sát bàn)."
        ),
    )
    auto_group.add_argument(
        "--window-size",
        type=int,
        default=640,
        help="Kích thước ô cửa sổ trượt khi Auto-Calibration (mặc định: 640).",
    )
    auto_group.add_argument(
        "--overlap",
        type=float,
        default=0.25,
        help="Tỷ lệ chồng lấn giữa các ô trượt (0.0 -> <1.0, mặc định: 0.25).",
    )
    auto_group.add_argument(
        "--roi-padding",
        type=float,
        default=0.07,
        help="Tỷ lệ lề mở rộng quanh 4 quân Xe khi cắt ROI (mặc định: 0.07).",
    )
    auto_group.add_argument(
        "--min-board-area",
        type=float,
        default=10000.0,
        help="Diện tích tối thiểu (px^2) của tứ giác 4 quân Xe hợp lệ (mặc định: 10000).",
    )
    auto_group.add_argument(
        "--max-init-attempts",
        type=int,
        default=None,
        help="Số khung hình thử tối đa trong bước Auto-Calibration (tránh chờ vô hạn).",
    )
    auto_group.add_argument(
        "--init-timeout",
        type=float,
        default=None,
        help="Thời gian chờ tối đa (giây) cho bước Auto-Calibration.",
    )
    auto_group.add_argument(
        "--retry-interval",
        type=float,
        default=0.30,
        help="Khoảng nghỉ (giây) giữa các lần thử lại kèm xả buffer trên luồng live (mặc định: 0.30).",
    )
    auto_group.add_argument(
        "--save-corners",
        type=str,
        default=None,
        help="Lưu tọa độ 4 góc ROI vừa canh chỉnh tự động ra file JSON (kèm image_size).",
    )

    live_group = parser.add_argument_group(
        "Live Stream & Motion Gate",
        "Tách luồng đọc frame mới nhất và chỉ gọi AI khi bên trong bàn cờ vừa đứng yên "
        "(mặc định tự bật cho luồng IP Camera/webcam, có thể bật/tắt để đối chiếu song song).",
    )
    gate_toggle = live_group.add_mutually_exclusive_group()
    gate_toggle.add_argument(
        "--motion-gate",
        action="store_true",
        default=None,
        help="Ép bật BoardMotionGate (chỉ giám sát tĩnh bên trong bàn cờ để kích hoạt AI).",
    )
    gate_toggle.add_argument(
        "--no-motion-gate",
        action="store_true",
        default=None,
        help="Tắt BoardMotionGate, chạy chế độ cũ nhận diện liên tục mọi khung hình (để đối chiếu).",
    )
    grabber_toggle = live_group.add_mutually_exclusive_group()
    grabber_toggle.add_argument(
        "--use-grabber",
        action="store_true",
        default=None,
        help="Ép bật luồng nền LatestFrameGrabber xả buffer (mặc định tự bật cho RTSP/HTTP/webcam).",
    )
    grabber_toggle.add_argument(
        "--no-grabber",
        action="store_true",
        default=None,
        help="Tắt luồng nền LatestFrameGrabber (đọc tuần tự từng khung hình).",
    )
    live_group.add_argument(
        "--static-duration",
        type=float,
        default=0.50,
        help="Thời gian bên trong bàn cờ cần đứng yên (giây) trước khi gọi AI (mặc định: 0.50).",
    )
    live_group.add_argument(
        "--motion-threshold",
        type=float,
        default=0.40,
        help="Ngưỡng %% diện tích bên trong bàn cờ thay đổi để coi là đang di chuyển (mặc định: 0.40).",
    )
    live_group.add_argument(
        "--change-threshold",
        type=float,
        default=0.25,
        help="Ngưỡng %% khác biệt tối thiểu so với thế cờ trước để kích hoạt AI (mặc định: 0.25).",
    )
    live_group.add_argument(
        "--confirm-detections",
        type=int,
        default=2,
        help="Số lần suy luận AI khớp nhau để chốt nước đi khi bật MotionGate (mặc định: 2).",
    )
    live_group.add_argument(
        "--heartbeat",
        type=float,
        default=3.0,
        help="Chu kỳ quét AI an toàn (giây) khi bàn cờ yên tĩnh lâu; đặt 0 để tắt (mặc định: 3.0).",
    )
    live_group.add_argument(
        "--board-margin-cells",
        type=float,
        default=0.55,
        help="Độ rộng lề (theo đơn vị ô cờ) quanh 4 cạnh bàn cờ cho mask tĩnh (mặc định: 0.55).",
    )
    live_group.add_argument(
        "--hide-mask-preview",
        action="store_true",
        help="Ẩn ô xem trước vùng giám sát tĩnh bên trong bàn cờ ở góc dưới-phải trong GUI.",
    )
    return parser


def resolve_record_config(args: argparse.Namespace) -> AppConfig:
    """Nạp cấu hình YAML và áp dụng các tham số ghi đè từ CLI."""
    if args.config is not None:
        config = load_config(args.config)
    elif DEFAULT_CONFIG_PATH.exists():
        config = load_config(DEFAULT_CONFIG_PATH)
    else:
        config = AppConfig()

    if args.backend is not None:
        config.backend = normalize_backend_name(args.backend)
    else:
        config.backend = normalize_backend_name(config.backend)

    if args.source is not None:
        config.source = args.source
    if args.corners is not None:
        config.corners_file = args.corners
    if args.log is not None:
        config.log_file = args.log
    if args.orientation is not None:
        config.board.orientation = args.orientation
    if args.red_at_bottom:
        config.board.red_at_bottom = True
    elif args.red_at_top:
        config.board.red_at_bottom = False
    if args.anchor_x is not None:
        config.board.anchor_x = args.anchor_x
    if args.anchor_y is not None:
        config.board.anchor_y = args.anchor_y
    if args.stable_frames is not None:
        config.board.stable_frames_required = args.stable_frames

    if args.model is not None:
        if is_yolo_backend(config.backend):
            config.yolo.model_path = args.model
        else:
            config.ric_cnn.model_path = args.model

    if args.conf is not None:
        if is_yolo_backend(config.backend):
            config.yolo.conf_threshold = args.conf
        else:
            config.ric_cnn.conf_threshold = args.conf

    return config


def resolve_auto_init_config(args: argparse.Namespace) -> AutoInitConfig:
    """Tạo AutoInitConfig từ các tham số dòng lệnh."""
    return AutoInitConfig(
        window_size=args.window_size,
        overlap=args.overlap,
        roi_mode=args.roi_mode,
        roi_padding_ratio=args.roi_padding,
        min_area_px=args.min_board_area,
        max_attempts=args.max_init_attempts,
        timeout_seconds=args.init_timeout,
        retry_interval=args.retry_interval,
    )


def resolve_motion_gate_config(args: argparse.Namespace) -> MotionGateConfig:
    """Tạo MotionGateConfig từ các tham số dòng lệnh."""
    return MotionGateConfig(
        margin_cells=args.board_margin_cells,
        motion_area_percent=args.motion_threshold,
        change_vs_eval_percent=args.change_threshold,
        static_duration_sec=args.static_duration,
        confirm_detections=args.confirm_detections,
        heartbeat_interval_sec=args.heartbeat,
    )


def resolve_live_flags(args: argparse.Namespace) -> tuple[bool | None, bool | None]:
    """Giải mã cặp cờ bật/tắt --motion-gate/--no-motion-gate và --use-grabber/--no-grabber."""
    motion_gate: bool | None = None
    if args.motion_gate:
        motion_gate = True
    elif args.no_motion_gate:
        motion_gate = False

    use_grabber: bool | None = None
    if args.use_grabber:
        use_grabber = True
    elif args.no_grabber:
        use_grabber = False

    return motion_gate, use_grabber


def record_cmd(
    argv: Sequence[str] | None = None,
    *,
    force_auto_init: bool = False,
    prog: str = "xiangqi-record",
) -> int:
    """Entrypoint chính của lệnh `xiangqi-record` (và alias `xiangqi-auto-record`)."""
    parser = build_record_parser(prog=prog)
    args = parser.parse_args(argv)
    config = resolve_record_config(args)
    gate_cfg = resolve_motion_gate_config(args)
    motion_gate, use_grabber = resolve_live_flags(args)

    if force_auto_init or args.auto_init:
        auto_cfg = resolve_auto_init_config(args)
        try:
            run_auto_recording_pipeline(
                config,
                auto_init_config=auto_cfg,
                no_gui=args.no_gui,
                max_frames=args.max_frames,
                save_corners_path=args.save_corners,
                motion_gate=motion_gate,
                motion_gate_config=gate_cfg,
                use_grabber=use_grabber,
                show_mask_preview=not args.hide_mask_preview,
            )
        except KeyboardInterrupt as exc:
            print(f"\n[HỆ THỐNG] {exc}")
            return 0
    else:
        run_recording_pipeline(
            config,
            no_gui=args.no_gui,
            max_frames=args.max_frames,
            motion_gate=motion_gate,
            motion_gate_config=gate_cfg,
            use_grabber=use_grabber,
            show_mask_preview=not args.hide_mask_preview,
        )
    return 0


def auto_record_cmd(argv: Sequence[str] | None = None) -> int:
    """Entrypoint alias `xiangqi-auto-record` (tự động bật --auto-init)."""
    return record_cmd(argv, force_auto_init=True, prog="xiangqi-auto-record")


if __name__ == "__main__":
    raise SystemExit(record_cmd())
