"""Giao diện dòng lệnh (CLI) cho XiangqiRecorder."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from xiangqi_recorder.config import AppConfig, load_config
from xiangqi_recorder.constants import ORIENTATION_CYCLE
from xiangqi_recorder.pipeline.runner import run_recording_pipeline
from xiangqi_recorder.recognition import normalize_backend_name

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

CLI_BACKEND_CHOICES: tuple[str, ...] = (
    "yolo",
    "ric-cnn-hough",
    "ric-cnn-ellipse",
    "ric_cnn_hough",
    "ric_cnn_ellipse",
)


def build_record_parser() -> argparse.ArgumentParser:
    """Tạo ArgumentParser cho lệnh xiangqi-record."""
    parser = argparse.ArgumentParser(
        prog="xiangqi-record",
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
        help="Chọn bộ nhận diện quân cờ: yolo | ric-cnn-hough | ric-cnn-ellipse.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Thư mục ảnh, file video hoặc URL IP Camera.",
    )
    parser.add_argument(
        "--corners",
        type=str,
        default=None,
        help="Đường dẫn file JSON chứa tọa độ 4 góc bàn cờ.",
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
        help="Ghi đè đường dẫn file trọng số mô hình (.pt hoặc .pth).",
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
        if config.backend == "yolo":
            config.yolo.model_path = args.model
        else:
            config.ric_cnn.model_path = args.model

    if args.conf is not None:
        if config.backend == "yolo":
            config.yolo.conf_threshold = args.conf
        else:
            config.ric_cnn.conf_threshold = args.conf

    return config


def record_cmd(argv: Sequence[str] | None = None) -> int:
    """Entrypoint chính của lệnh `xiangqi-record`."""
    parser = build_record_parser()
    args = parser.parse_args(argv)
    config = resolve_record_config(args)
    run_recording_pipeline(
        config,
        no_gui=args.no_gui,
        max_frames=args.max_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(record_cmd())
