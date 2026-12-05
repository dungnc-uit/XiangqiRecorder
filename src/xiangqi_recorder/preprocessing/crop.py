"""Cắt ảnh hàng loạt theo tỉ lệ cố định kèm chế độ xem trước tương tác."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def parse_ratio(ratio_str: str) -> tuple[float, float]:
    """Chuyển chuỗi tỉ lệ như '1:1', '4:3', '16:9' thành (w_ratio, h_ratio)."""
    parts = ratio_str.strip().split(":")
    if len(parts) != 2:
        raise ValueError("Tỉ lệ phải có dạng 'W:H', ví dụ '1:1' hoặc '4:3'.")
    rw, rh = float(parts[0]), float(parts[1])
    if rw <= 0 or rh <= 0:
        raise ValueError("Các giá trị tỉ lệ phải dương.")
    return rw, rh


def compute_target_size(aspect_ratio: str, target_width: int) -> tuple[int, int]:
    """Tính kích thước đầu ra (target_width, target_height) từ tỉ lệ và chiều rộng."""
    rw, rh = parse_ratio(aspect_ratio)
    target_height = int(round(target_width * (rh / rw)))
    return target_width, target_height


def crop_and_resize_image(
    img: np.ndarray,
    crop_box: tuple[int, int, int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    """Cắt ảnh theo (x, y, w, h) và resize về target_size (w, h) nếu cần."""
    x, y, w, h = crop_box
    target_w, target_h = target_size
    cropped = img[y : y + h, x : x + w]
    if w != target_w or h != target_h:
        cropped = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    return cropped


def interactive_crop_preview(
    image_path: str | Path, target_w: int, target_h: int
) -> tuple[int, int, int, int] | None:
    """Mở cửa sổ xem trước khung cắt với tỉ lệ cố định (kéo chuột / WASD / mũi tên / +/-)."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Không thể đọc ảnh: {image_path}")
        return None

    img_h, img_w = img.shape[:2]

    display_scale = 1.0
    if img_w > 1280 or img_h > 800:
        display_scale = min(1280 / img_w, 800 / img_h)

    box_w = min(target_w, img_w)
    box_h = int(round(box_w * (target_h / target_w)))
    if box_h > img_h:
        box_h = img_h
        box_w = int(round(box_h * (target_w / target_h)))

    state = {
        "x": (img_w - box_w) // 2,
        "y": (img_h - box_h) // 2,
        "w": box_w,
        "h": box_h,
        "dragging": False,
        "drag_offset_x": 0,
        "drag_offset_y": 0,
    }

    def clamp_box() -> None:
        state["w"] = max(20, min(state["w"], img_w))
        state["h"] = int(round(state["w"] * (target_h / target_w)))
        if state["h"] > img_h:
            state["h"] = img_h
            state["w"] = int(round(state["h"] * (target_w / target_h)))
        state["x"] = max(0, min(state["x"], img_w - state["w"]))
        state["y"] = max(0, min(state["y"], img_h - state["h"]))

    def mouse_callback(event: int, mx: int, my: int, flags: int, param: object) -> None:
        rx = int(mx / display_scale)
        ry = int(my / display_scale)

        if event == cv2.EVENT_LBUTTONDOWN:
            if (
                state["x"] <= rx <= state["x"] + state["w"]
                and state["y"] <= ry <= state["y"] + state["h"]
            ):
                state["dragging"] = True
                state["drag_offset_x"] = rx - state["x"]
                state["drag_offset_y"] = ry - state["y"]
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["x"] = rx - state["drag_offset_x"]
            state["y"] = ry - state["drag_offset_y"]
            clamp_box()
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False

    window_name = "Xem truoc khung cat (Keo chuot / WASD | +/- zoom | ENTER de cat)"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n--- HƯỚNG DẪN ĐIỀU CHỈNH KHUNG CẮT ---")
    print("  • Kéo chuột trái  : Di chuyển khung cắt tự do")
    print("  • W / A / S / D   : Tinh chỉnh vị trí lên / trái / xuống / phải (mỗi bước 5px)")
    print("  • Phím mũi tên    : Tinh chỉnh cực mịn (mỗi bước 1px)")
    print("  • Phím + / -      : Phóng to / thu nhỏ vùng cắt (giữ nguyên tỉ lệ)")
    print("  • ENTER / SPACE   : Xác nhận và cắt hàng loạt")
    print("  • ESC             : Hủy bỏ\n")

    while True:
        overlay = (img * 0.4).astype(np.uint8)
        x, y, w, h = state["x"], state["y"], state["w"], state["h"]
        overlay[y : y + h, x : x + w] = img[y : y + h, x : x + w]

        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.line(overlay, (x + w // 3, y), (x + w // 3, y + h), (0, 255, 0), 1)
        cv2.line(overlay, (x + 2 * w // 3, y), (x + 2 * w // 3, y + h), (0, 255, 0), 1)
        cv2.line(overlay, (x, y + h // 3), (x + w, y + h // 3), (0, 255, 0), 1)
        cv2.line(overlay, (x, y + 2 * h // 3), (x + w, y + 2 * h // 3), (0, 255, 0), 1)

        info_text = f"Vung cat: {w}x{h} -> Xuat: {target_w}x{target_h} | Pos: ({x}, {y})"
        cv2.putText(
            overlay, info_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2
        )

        if display_scale != 1.0:
            disp = cv2.resize(
                overlay, (int(img_w * display_scale), int(img_h * display_scale))
            )
        else:
            disp = overlay

        cv2.imshow(window_name, disp)
        key = cv2.waitKeyEx(20)

        if key == -1:
            continue
        if key in (13, 32):
            cv2.destroyAllWindows()
            return (state["x"], state["y"], state["w"], state["h"])
        if key == 27:
            cv2.destroyAllWindows()
            return None
        if key in (ord("w"), ord("W")):
            state["y"] -= 5
        elif key in (ord("s"), ord("S")):
            state["y"] += 5
        elif key in (ord("a"), ord("A")):
            state["x"] -= 5
        elif key in (ord("d"), ord("D")):
            state["x"] += 5
        elif key == 2490368:  # Up
            state["y"] -= 1
        elif key == 2621440:  # Down
            state["y"] += 1
        elif key == 2424832:  # Left
            state["x"] -= 1
        elif key == 2555904:  # Right
            state["x"] += 1
        elif key in (ord("+"), ord("=")):
            state["w"] = int(state["w"] * 1.05)
        elif key in (ord("-"), ord("_")):
            state["w"] = int(state["w"] * 0.95)

        clamp_box()


def batch_crop_fixed_ratio(
    input_dir: str | Path,
    output_dir: str | Path,
    aspect_ratio: str = "1:1",
    target_width: int = 640,
    crop_box: tuple[int, int, int, int] | None = None,
) -> list[Path]:
    """Cắt hàng loạt ảnh trong thư mục theo tỉ lệ cố định và lưu ra thư mục đích."""
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(list(in_dir.glob("*.jpg")) + list(in_dir.glob("*.png")))
    if not image_paths:
        print(f"Không tìm thấy ảnh nào trong thư mục '{in_dir}'.")
        return []

    target_w, target_h = compute_target_size(aspect_ratio, target_width)
    print(
        f"Cấu hình cắt: Tỉ lệ {aspect_ratio} | Kích thước đầu ra: {target_w}x{target_h}px"
    )

    active_box = (
        crop_box
        if crop_box is not None
        else interactive_crop_preview(image_paths[0], target_w, target_h)
    )
    if active_box is None:
        print("Đã hủy thao tác.")
        return []

    x, y, w, h = active_box
    print(f"Đang cắt {len(image_paths)} ảnh tại vùng (x={x}, y={y}, w={w}, h={h})...")

    saved_paths: list[Path] = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        cropped = crop_and_resize_image(img, active_box, (target_w, target_h))
        save_path = out_dir / img_path.name
        cv2.imwrite(str(save_path), cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved_paths.append(save_path)

    print(f"Hoàn tất! Đã lưu {len(saved_paths)} ảnh vào '{out_dir}'.")
    return saved_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cắt ảnh hàng loạt theo tỉ lệ cố định.")
    parser.add_argument("input_dir", type=str, help="Thư mục ảnh nguồn.")
    parser.add_argument("output_dir", type=str, help="Thư mục lưu ảnh đã cắt.")
    parser.add_argument("--ratio", type=str, default="1:1", help="Tỉ lệ W:H (VD: 1:1, 4:3).")
    parser.add_argument("--width", type=int, default=640, help="Chiều rộng đầu ra (px).")
    parser.add_argument(
        "--crop-box",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Tọa độ khung cắt cố định (bỏ qua cửa sổ xem trước).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    box = tuple(args.crop_box) if args.crop_box is not None else None
    batch_crop_fixed_ratio(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        aspect_ratio=args.ratio,
        target_width=args.width,
        crop_box=box,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
