"""Nắn phối cảnh bàn cờ tướng về mặt phẳng vuông chuẩn hóa kích thước."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def select_4_corners(image_path: str | Path) -> np.ndarray | None:
    """Mở ảnh đầu tiên để click chọn 4 góc bàn cờ theo chiều kim đồng hồ (TL->TR->BR->BL)."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Không thể đọc ảnh: {image_path}")
        return None

    h, w = img.shape[:2]
    scale = 1.0
    if w > 1280:
        scale = 1280 / w
        display_img = cv2.resize(img, (int(w * scale), int(h * scale)))
    else:
        display_img = img.copy()

    points: list[tuple[int, int]] = []
    clone = display_img.copy()

    def mouse_callback(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(display_img, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                display_img,
                str(len(points)),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            if len(points) > 1:
                cv2.line(display_img, points[-2], points[-1], (0, 255, 0), 2)
            if len(points) == 4:
                cv2.line(display_img, points[3], points[0], (0, 255, 0), 2)
            cv2.imshow("Chon 4 goc ban co", display_img)

    print("\n--- HƯỚNG DẪN CHỌN 4 GÓC BÀN CỜ ---")
    print("Click chuột trái lần lượt 4 góc theo chiều kim đồng hồ trên ảnh gốc:")
    print("  1. Góc Trên - Trái | 2. Trên - Phải | 3. Dưới - Phải | 4. Dưới - Trái")
    print("Phím [R]: Chọn lại | [ENTER / SPACE]: Xác nhận | [ESC]: Hủy")

    cv2.namedWindow("Chon 4 goc ban co")
    cv2.setMouseCallback("Chon 4 goc ban co", mouse_callback)
    cv2.imshow("Chon 4 goc ban co", display_img)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("r"), ord("R")):
            points.clear()
            display_img = clone.copy()
            cv2.imshow("Chon 4 goc ban co", display_img)
            print("Đã reset, mời chọn lại 4 góc.")
        elif key in (13, 32) and len(points) == 4:
            break
        elif key == 27:
            cv2.destroyAllWindows()
            return None

    cv2.destroyAllWindows()

    real_points = [[int(px / scale), int(py / scale)] for (px, py) in points]
    print(f"\nTọa độ 4 góc đã lưu:\ncorners = {real_points}\n")
    return np.array(real_points, dtype=np.float32)


def rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
    """Xoay ảnh theo các góc cố định: 0, 90, -90/270, 180/-180."""
    if angle == 0:
        return image
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle in (-90, 270):
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if abs(angle) == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    raise ValueError("Chỉ hỗ trợ các góc xoay: 0, 90, -90, 180, -180")


def compute_warp_transform(
    src_pts: np.ndarray,
    *,
    board_width: float = 305.0,
    board_height: float = 345.0,
    camera_view: str = "side_cw",
    max_size: int = 640,
    rotate_angle: int | None = None,
    padding_ratio: float = 0.03,
) -> tuple[np.ndarray, int, int, int]:
    """Tính ma trận biến đổi phối cảnh M, kích thước ảnh nắn và góc xoay dựng đứng."""
    if camera_view in ("side_cw", "side_ccw"):
        effective_w = board_height
        effective_h = board_width
        default_rotate = 90 if camera_view == "side_cw" else -90
    elif camera_view == "front":
        effective_w = board_width
        effective_h = board_height
        default_rotate = 0
    else:
        raise ValueError("camera_view chỉ nhận: 'front', 'side_cw', hoặc 'side_ccw'")

    final_rotate = default_rotate if rotate_angle is None else rotate_angle

    aspect_ratio = effective_w / effective_h
    if effective_w >= effective_h:
        warped_w = max_size
        warped_h = int(round(max_size / aspect_ratio))
    else:
        warped_h = max_size
        warped_w = int(round(max_size * aspect_ratio))

    pad_x = int(round(warped_w * padding_ratio))
    pad_y = int(round(warped_h * padding_ratio))

    dst_pts = np.array(
        [
            [pad_x, pad_y],
            [warped_w - 1 - pad_x, pad_y],
            [warped_w - 1 - pad_x, warped_h - 1 - pad_y],
            [pad_x, warped_h - 1 - pad_y],
        ],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(np.asarray(src_pts, dtype=np.float32), dst_pts)
    return M, warped_w, warped_h, final_rotate


def warp_and_center_board(
    img: np.ndarray,
    M: np.ndarray,
    warped_w: int,
    warped_h: int,
    max_size: int,
    final_rotate: int,
) -> np.ndarray:
    """Nắn phối cảnh, đặt vào giữa khung vuông đen max_size x max_size và xoay dựng đứng."""
    warped = cv2.warpPerspective(img, M, (warped_w, warped_h), flags=cv2.INTER_LANCZOS4)
    canvas = np.zeros((max_size, max_size, 3), dtype=np.uint8)
    x_offset = (max_size - warped_w) // 2
    y_offset = (max_size - warped_h) // 2
    canvas[y_offset : y_offset + warped_h, x_offset : x_offset + warped_w] = warped
    return rotate_image(canvas, final_rotate)


def batch_warp_chessboard(
    input_dir: str | Path,
    output_dir: str | Path,
    board_width: float = 305.0,
    board_height: float = 345.0,
    camera_view: str = "side_cw",
    max_size: int = 640,
    rotate_angle: int | None = None,
    padding_ratio: float = 0.03,
    fixed_corners: Sequence[Sequence[float]] | None = None,
) -> list[Path]:
    """Nắn phối cảnh hàng loạt ảnh bàn cờ trong thư mục nguồn sang thư mục đích."""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(list(in_dir.glob("*.jpg")) + list(in_dir.glob("*.png")))
    if not image_paths:
        print(f"Không tìm thấy ảnh nào trong thư mục '{in_dir}'")
        return []

    if fixed_corners is not None:
        src_pts = np.array(fixed_corners, dtype=np.float32)
    else:
        src_pts = select_4_corners(image_paths[0])
        if src_pts is None:
            print("Đã hủy thao tác.")
            return []

    M, warped_w, warped_h, final_rotate = compute_warp_transform(
        src_pts,
        board_width=board_width,
        board_height=board_height,
        camera_view=camera_view,
        max_size=max_size,
        rotate_angle=rotate_angle,
        padding_ratio=padding_ratio,
    )

    print(
        f"Đang xử lý {len(image_paths)} ảnh | Chế độ: {camera_view} | "
        f"Ảnh nắn trước xoay: {warped_w}x{warped_h}px | Khung đầu ra: {max_size}x{max_size}px | "
        f"Xoay: {final_rotate}°..."
    )

    saved_paths: list[Path] = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        final_img = warp_and_center_board(img, M, warped_w, warped_h, max_size, final_rotate)
        save_path = out_dir / img_path.name
        cv2.imwrite(str(save_path), final_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved_paths.append(save_path)

    print(f"Hoàn tất! Đã lưu toàn bộ {len(saved_paths)} ảnh chuẩn hóa vào '{out_dir}'.")
    return saved_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nắn phối cảnh bàn cờ hàng loạt.")
    parser.add_argument("input_dir", type=str)
    parser.add_argument("output_dir", type=str)
    parser.add_argument("--camera-view", choices=("front", "side_cw", "side_ccw"), default="side_cw")
    parser.add_argument("--board-width", type=float, default=305.0)
    parser.add_argument("--board-height", type=float, default=345.0)
    parser.add_argument("--max-size", type=int, default=640)
    parser.add_argument("--padding-ratio", type=float, default=0.03)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    batch_warp_chessboard(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        board_width=args.board_width,
        board_height=args.board_height,
        camera_view=args.camera_view,
        max_size=args.max_size,
        padding_ratio=args.padding_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
