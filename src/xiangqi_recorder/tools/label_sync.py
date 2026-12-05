"""Theo dõi và tự động đồng bộ file nhãn LabelMe (.json) sang ảnh kế tiếp."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path


def copy_and_fix_json(
    src_json: str | Path,
    dst_json: str | Path,
    dst_image_filename: str,
    retries: int = 5,
    retry_delay: float = 0.1,
) -> bool:
    """Đọc JSON gốc, cập nhật đúng imagePath, xóa imageData và lưu sang file đích."""
    src_path = Path(src_json)
    dst_path = Path(dst_json)

    data = None
    for _ in range(retries):
        try:
            with src_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            break
        except (PermissionError, json.JSONDecodeError):
            time.sleep(retry_delay)
    else:
        return False

    data["imagePath"] = dst_image_filename
    if "imageData" in data:
        data["imageData"] = None

    with dst_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return True


def watch_and_propagate_json(
    image_dir: str | Path,
    poll_interval: float = 0.3,
) -> None:
    """Theo dõi thư mục ảnh và đồng bộ file .json mới lưu sang ảnh kế tiếp chưa sửa tay."""
    folder = Path(image_dir)
    images = sorted(list(folder.glob("*.jpg")) + list(folder.glob("*.png")))

    if len(images) < 2:
        print("Thư mục cần có ít nhất 2 ảnh.")
        return

    last_mtimes: dict[Path, float] = {}
    auto_generated_mtimes: dict[Path, float] = {}

    for img_path in images:
        json_path = img_path.with_suffix(".json")
        if json_path.exists():
            last_mtimes[json_path] = json_path.stat().st_mtime

    print(f"Đang theo dõi file .json trong '{folder}'...")
    print("Bấm Ctrl+S trên ảnh hiện tại -> Script tự đồng bộ sang ảnh tiếp theo.\n")

    try:
        while True:
            for i in range(len(images) - 1):
                curr_json = images[i].with_suffix(".json")
                next_img = images[i + 1]
                next_json = next_img.with_suffix(".json")

                if curr_json.exists():
                    curr_mtime = curr_json.stat().st_mtime
                    prev_mtime = last_mtimes.get(curr_json, 0.0)

                    if curr_mtime > prev_mtime:
                        last_mtimes[curr_json] = curr_mtime

                        can_overwrite = False
                        if not next_json.exists():
                            can_overwrite = True
                        else:
                            next_mtime = next_json.stat().st_mtime
                            if abs(next_mtime - auto_generated_mtimes.get(next_json, -1.0)) < 0.01:
                                can_overwrite = True

                        if can_overwrite:
                            time.sleep(0.1)
                            ok = copy_and_fix_json(curr_json, next_json, next_img.name)
                            if ok:
                                new_mtime = next_json.stat().st_mtime
                                last_mtimes[next_json] = new_mtime
                                auto_generated_mtimes[next_json] = new_mtime
                                print(f"[Đồng bộ] {curr_json.name} ---> {next_json.name}")
                        else:
                            print(
                                f"[Giữ nguyên] {next_json.name} đã được chỉnh sửa trước đó, không ghi đè."
                            )

            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\nĐã dừng chế độ theo dõi.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Theo dõi và tự động đồng bộ file nhãn LabelMe .json sang ảnh kế tiếp."
    )
    parser.add_argument("image_dir", type=str, help="Thư mục chứa ảnh và file .json LabelMe.")
    parser.add_argument("--poll-interval", type=float, default=0.3)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    watch_and_propagate_json(image_dir=args.image_dir, poll_interval=args.poll_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
