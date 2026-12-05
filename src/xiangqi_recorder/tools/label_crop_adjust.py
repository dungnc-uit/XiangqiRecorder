"""Chuyển đổi tọa độ file nhãn YOLO (.txt) sau khi cắt vuông ở tâm ảnh gốc."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


def convert_yolo_label_lines(
    lines: Sequence[str],
    orig_w: int = 1920,
    orig_h: int = 1080,
) -> list[str]:
    """Quy đổi danh sách dòng nhãn YOLO từ ảnh gốc (orig_w x orig_h) sang khung vuông ở tâm."""
    crop_size = orig_h
    offset_x = (orig_w - crop_size) // 2
    new_labels: list[str] = []

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        cls_id = parts[0]
        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        new_x = (x_center * orig_w - offset_x) / crop_size
        new_w = (width * orig_w) / crop_size

        if 0.0 <= new_x <= 1.0:
            x_min = max(0.0, new_x - new_w / 2.0)
            x_max = min(1.0, new_x + new_w / 2.0)
            new_x = (x_min + x_max) / 2.0
            new_w = x_max - x_min

            if new_w > 0:
                new_labels.append(
                    f"{cls_id} {new_x:.6f} {y_center:.6f} {new_w:.6f} {height:.6f}\n"
                )

    return new_labels


def convert_yolo_labels(
    input_label_dir: str | Path,
    output_label_dir: str | Path,
    orig_w: int = 1920,
    orig_h: int = 1080,
) -> list[Path]:
    """Chuyển đổi hàng loạt file nhãn YOLO .txt trong thư mục nguồn sang thư mục đích."""
    in_dir = Path(input_label_dir)
    out_dir = Path(output_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_paths = sorted(in_dir.glob("*.txt"))
    print(f"Tìm thấy {len(label_paths)} file nhãn. Bắt đầu chuyển đổi...")

    written: list[Path] = []
    for label_path in label_paths:
        if label_path.name == "classes.txt":
            continue

        lines = label_path.read_text(encoding="utf-8").splitlines()
        new_labels = convert_yolo_label_lines(lines, orig_w=orig_w, orig_h=orig_h)

        out_path = out_dir / label_path.name
        out_path.write_text("".join(new_labels), encoding="utf-8")
        written.append(out_path)

    print(f"Hoàn tất cập nhật {len(written)} file nhãn!")
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quy đổi tọa độ nhãn YOLO sau khi cắt vuông ở tâm ảnh gốc."
    )
    parser.add_argument("input_label_dir", type=str)
    parser.add_argument("output_label_dir", type=str)
    parser.add_argument("--orig-w", type=int, default=1920)
    parser.add_argument("--orig-h", type=int, default=1080)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    convert_yolo_labels(
        input_label_dir=args.input_label_dir,
        output_label_dir=args.output_label_dir,
        orig_w=args.orig_w,
        orig_h=args.orig_h,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
