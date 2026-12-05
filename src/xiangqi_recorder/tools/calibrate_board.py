"""Công cụ hiệu chỉnh 4 góc bàn cờ, kiểm tra Homography và tinh chỉnh điểm neo trực quan."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2

from xiangqi_recorder.board.geometry import get_homography_matrix, map_detections_to_grid
from xiangqi_recorder.config import load_config, load_corners
from xiangqi_recorder.constants import (
    DEFAULT_ANCHOR_X_RATIO,
    DEFAULT_ANCHOR_Y_RATIO,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_MAX_DIST_THRESHOLD,
    ORIENTATION_CYCLE,
)
from xiangqi_recorder.pipeline.runner import list_images_in_dir
from xiangqi_recorder.pipeline.visualizer import (
    draw_debug_views,
    print_board_matrix,
    select_four_corners,
)
from xiangqi_recorder.recognition.yolo import YoloPieceDetector

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xiangqi-calibrate",
        description="Hiệu chỉnh 4 góc bàn cờ, hướng xoay và điểm neo bounding box trực quan.",
    )
    parser.add_argument("--config", type=str, default=None, help="File cấu hình YAML.")
    parser.add_argument("--model", type=str, default=None, help="File trọng số YOLO (.pt).")
    parser.add_argument(
        "--source", type=str, default=None, help="Ảnh đơn, thư mục ảnh, video hoặc URL IP Camera."
    )
    parser.add_argument("--corners", type=str, default=None, help="File JSON lưu 4 góc bàn cờ.")
    parser.add_argument("--orientation", choices=ORIENTATION_CYCLE, default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--anchor-x", type=float, default=None)
    parser.add_argument("--anchor-y", type=float, default=None)
    parser.add_argument("--max-dist", type=float, default=None)
    parser.add_argument(
        "--reselect",
        action="store_true",
        help="Bỏ qua file góc đã lưu và mở cửa sổ chọn lại 4 góc ngay.",
    )
    return parser


def run_calibration(
    *,
    model_path: str | Path,
    source: str,
    corners_file: str | Path,
    orientation: str = "90_cw",
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    anchor_x: float = DEFAULT_ANCHOR_X_RATIO,
    anchor_y: float = DEFAULT_ANCHOR_Y_RATIO,
    max_dist_threshold: float = DEFAULT_MAX_DIST_THRESHOLD,
    reselect: bool = False,
) -> int:
    """Chạy công cụ trực quan kiểm tra nhận diện và lưới Homography 10x9."""
    detector = YoloPieceDetector(model_path=model_path, conf_threshold=conf_threshold)
    default_anchor_x, default_anchor_y = anchor_x, anchor_y

    image_list: list[Path] = []
    is_video = False
    cap: cv2.VideoCapture | None = None
    first_frame = None

    src_path = Path(source)
    if src_path.is_dir():
        image_list = list_images_in_dir(src_path)
        if not image_list:
            print(f"Không tìm thấy ảnh nào trong thư mục: {source}")
            return 1
        first_frame = cv2.imread(str(image_list[0]))
    elif src_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp") and src_path.exists():
        image_list = [src_path]
        first_frame = cv2.imread(str(src_path))
    else:
        is_video = True
        cap = cv2.VideoCapture(source)
        ret, frame = cap.read()
        if not ret:
            print(f"Không mở được nguồn video/camera: {source}")
            cap.release()
            return 1
        first_frame = frame

    if first_frame is None:
        print("Không đọc được khung hình đầu tiên.")
        if cap is not None:
            cap.release()
        return 1

    corners_path = Path(corners_file)
    corners: list[list[float]] | None = None
    frame_h, frame_w = first_frame.shape[:2]
    if not reselect and corners_path.exists():
        ans = (
            input(f"Tìm thấy tọa độ 4 góc đã lưu trong '{corners_path}'. Dùng lại? (y/n): ")
            .strip()
            .lower()
        )
        if ans == "y":
            corners = load_corners(corners_path, target_image_size=(frame_w, frame_h))

    if corners is None:
        selected = select_four_corners(first_frame, save_path=corners_path)
        if selected is None:
            if cap is not None:
                cap.release()
            return 0
        corners = [[float(pt[0]), float(pt[1])] for pt in selected]

    H, src_pts = get_homography_matrix(corners, orientation)
    img_idx = 0

    try:
        while True:
            if is_video:
                assert cap is not None
                ret, frame = cap.read()
                if not ret:
                    break
                current_name = "Video/Camera"
            else:
                current_path = image_list[img_idx]
                frame = cv2.imread(str(current_path))
                if frame is None:
                    img_idx = (img_idx + 1) % len(image_list)
                    continue
                current_name = f"[{img_idx + 1}/{len(image_list)}] {current_path.name}"

            detections = detector.detect(frame)
            board_state, mapped_items, rejected_items = map_detections_to_grid(
                detections,
                H,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                max_dist_threshold=max_dist_threshold,
            )
            orig_vis, warped_vis = draw_debug_views(
                frame,
                src_pts,
                H,
                detections,
                mapped_items,
                rejected_items,
                anchor_x,
                anchor_y,
                orientation,
            )

            cv2.imshow(
                "1. Camera Goc (w/a/s/d: chinh neo | r: reset | c: chon goc | o: doi huong | n/p: doi anh | q: thoat)",
                orig_vis,
            )
            cv2.imshow("2. Ban Co Nan Phang & Luoi Kiem Tra", warped_vis)

            if not is_video:
                print_board_matrix(board_state, current_name)
                key = cv2.waitKey(0) & 0xFF
            else:
                key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("c"):
                new_corners = select_four_corners(frame, save_path=corners_path)
                if new_corners is not None:
                    corners = [[float(pt[0]), float(pt[1])] for pt in new_corners]
                    H, src_pts = get_homography_matrix(corners, orientation)
            elif key == ord("o"):
                next_idx = (ORIENTATION_CYCLE.index(orientation) + 1) % len(ORIENTATION_CYCLE)
                orientation = ORIENTATION_CYCLE[next_idx]
                H, src_pts = get_homography_matrix(corners, orientation)
            elif key == ord("w"):
                anchor_y = max(0.0, round(anchor_y - 0.02, 2))
            elif key == ord("s"):
                anchor_y = min(1.0, round(anchor_y + 0.02, 2))
            elif key == ord("a"):
                anchor_x = max(0.0, round(anchor_x - 0.02, 2))
            elif key == ord("d"):
                anchor_x = min(1.0, round(anchor_x + 0.02, 2))
            elif key == ord("r"):
                anchor_x, anchor_y = default_anchor_x, default_anchor_y
            elif not is_video and key == ord("n"):
                img_idx = (img_idx + 1) % len(image_list)
            elif not is_video and key == ord("p"):
                img_idx = (img_idx - 1) % len(image_list)
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config is not None:
        cfg = load_config(args.config)
    elif DEFAULT_CONFIG_PATH.exists():
        cfg = load_config(DEFAULT_CONFIG_PATH)
    else:
        cfg = load_config(None)

    return run_calibration(
        model_path=args.model or cfg.yolo.model_path,
        source=args.source or cfg.source,
        corners_file=args.corners or cfg.corners_file,
        orientation=args.orientation or cfg.board.orientation,
        conf_threshold=args.conf if args.conf is not None else cfg.yolo.conf_threshold,
        anchor_x=args.anchor_x if args.anchor_x is not None else cfg.board.anchor_x,
        anchor_y=args.anchor_y if args.anchor_y is not None else cfg.board.anchor_y,
        max_dist_threshold=(
            args.max_dist if args.max_dist is not None else cfg.board.max_dist_threshold
        ),
        reselect=args.reselect,
    )


if __name__ == "__main__":
    raise SystemExit(main())
