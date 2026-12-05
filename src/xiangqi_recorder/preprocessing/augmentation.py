"""Tăng cường dữ liệu tổng hợp: cắt ghép quân cờ & mảnh nền giả lên ảnh nền trống."""

from __future__ import annotations

import argparse
import random
from collections.abc import Collection, Sequence
from pathlib import Path

import cv2
import numpy as np

# 14 lớp quân cờ hợp lệ (bỏ qua 7: None và 15: intersection)
VALID_PIECE_CLASSES: frozenset[int] = frozenset(
    {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14}
)
IMG_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def read_img(path: str | Path) -> np.ndarray | None:
    """Đọc ảnh hỗ trợ đường dẫn Unicode trên Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_img(path: str | Path, img: np.ndarray) -> bool:
    """Ghi ảnh hỗ trợ đường dẫn Unicode trên Windows."""
    p = Path(path)
    ok, buf = cv2.imencode(p.suffix, img)
    if ok:
        buf.tofile(str(p))
    return bool(ok)


def compute_iou(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    """Tính chỉ số giao trên hợp (IoU) giữa hai bounding box (x1, y1, x2, y2)."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter)


def create_empty_bg_labels(
    bg_img_dir: str | Path, bg_lbl_dir: str | Path
) -> list[Path]:
    """Tạo file nhãn YOLO rỗng (0 byte) cho toàn bộ ảnh nền trống."""
    img_dir = Path(bg_img_dir)
    lbl_dir = Path(bg_lbl_dir)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    bg_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    for bf in bg_files:
        (lbl_dir / f"{bf.stem}.txt").write_text("", encoding="utf-8")
    print(f"[1/3] Đã tạo {len(bg_files)} file nhãn rỗng tại '{lbl_dir}'.")
    return bg_files


def extract_banks(
    dataset_img_dir: str | Path,
    dataset_lbl_dir: str | Path,
    valid_classes: Collection[int] = VALID_PIECE_CLASSES,
    rng: random.Random | None = None,
) -> tuple[list[tuple[int, np.ndarray]], list[np.ndarray]]:
    """Trích xuất ngân hàng quân cờ và mảnh nền không chứa quân cờ từ dataset YOLO."""
    rand = rng or random
    img_dir = Path(dataset_img_dir)
    lbl_dir = Path(dataset_lbl_dir)
    valid_set = set(valid_classes)

    pieces_bank: list[tuple[int, np.ndarray]] = []
    neg_patches_bank: list[np.ndarray] = []

    img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    for img_path in img_files:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        img = read_img(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes: list[tuple[int, int, int, int]] = []
        lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = max(0, int((cx - bw / 2) * w))
            y1 = max(0, int((cy - bh / 2) * h))
            x2 = min(w, int((cx + bw / 2) * w))
            y2 = min(h, int((cy + bh / 2) * h))

            if x2 - x1 < 15 or y2 - y1 < 15:
                continue

            gt_boxes.append((x1, y1, x2, y2))
            if cls_id in valid_set:
                pieces_bank.append((cls_id, img[y1:y2, x1:x2].copy()))

        if gt_boxes:
            avg_w = int(np.mean([b[2] - b[0] for b in gt_boxes]))
            avg_h = int(np.mean([b[3] - b[1] for b in gt_boxes]))
            sampled = 0
            for _ in range(30):
                if sampled >= 4:
                    break
                pw = max(25, int(avg_w * rand.uniform(0.8, 1.2)))
                ph = max(25, int(avg_h * rand.uniform(0.8, 1.2)))
                if w - pw <= 0 or h - ph <= 0:
                    continue
                nx1 = rand.randint(0, w - pw)
                ny1 = rand.randint(0, h - ph)
                cand_box = (nx1, ny1, nx1 + pw, ny1 + ph)

                if all(compute_iou(cand_box, b) == 0.0 for b in gt_boxes):
                    neg_patches_bank.append(img[ny1 : ny1 + ph, nx1 : nx1 + pw].copy())
                    sampled += 1

    print(
        f"[2/3] Đã trích xuất {len(pieces_bank)} quân cờ và {len(neg_patches_bank)} mảnh nền trống."
    )
    return pieces_bank, neg_patches_bank


def transform_and_paste(
    bg_img: np.ndarray,
    patch: np.ndarray,
    placed_boxes: list[tuple[int, int, int, int]],
    *,
    max_iou_overlap: float = 0.05,
    rng: random.Random | None = None,
) -> tuple[int, int, int, int] | None:
    """Xoay, co giãn nhẹ, cắt mặt nạ elip làm mềm viền và hòa trộn lên nền."""
    rand = rng or random
    bh_bg, bw_bg = bg_img.shape[:2]

    scale = rand.uniform(0.85, 1.15)
    ph, pw = patch.shape[:2]
    nw = max(20, min(bw_bg // 3, int(pw * scale)))
    nh = max(20, min(bh_bg // 3, int(ph * scale)))
    resized = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)

    angle = rand.uniform(0, 360)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
    rotated = cv2.warpAffine(resized, M, (nw, nh), borderMode=cv2.BORDER_REPLICATE)

    for _ in range(25):
        x1 = rand.randint(0, bw_bg - nw)
        y1 = rand.randint(0, bh_bg - nh)
        cand_box = (x1, y1, x1 + nw, y1 + nh)

        if all(compute_iou(cand_box, b) <= max_iou_overlap for b in placed_boxes):
            mask = np.zeros((nh, nw), dtype=np.float32)
            center = (nw // 2, nh // 2)
            axes = (max(1, int(nw * 0.46)), max(1, int(nh * 0.46)))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (5, 5), 0)
            alpha = mask[:, :, np.newaxis]

            roi = bg_img[y1 : y1 + nh, x1 : x1 + nw].astype(np.float32)
            blended = rotated.astype(np.float32) * alpha + roi * (1.0 - alpha)
            bg_img[y1 : y1 + nh, x1 : x1 + nw] = blended.astype(np.uint8)

            placed_boxes.append(cand_box)
            return cand_box

    return None


def generate_synthetic(
    bg_files: Sequence[Path],
    pieces_bank: Sequence[tuple[int, np.ndarray]],
    neg_patches_bank: Sequence[np.ndarray],
    out_img_dir: str | Path,
    out_lbl_dir: str | Path,
    *,
    num_images: int = 150,
    target_size: int = 640,
    min_pieces: int = 8,
    max_pieces: int = 18,
    neg_ratio_range: tuple[float, float] = (0.8, 1.2),
    max_iou_overlap: float = 0.05,
    seed: int | None = None,
) -> list[Path]:
    """Sinh bộ ảnh tổng hợp YOLO kèm nhãn tự động."""
    rand = random.Random(seed) if seed is not None else random
    img_out = Path(out_img_dir)
    lbl_out = Path(out_lbl_dir)
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    if not bg_files or not pieces_bank or not neg_patches_bank:
        print("Thiếu dữ liệu đầu vào (ảnh nền, quân cờ hoặc mảnh nền trống).")
        return []

    generated: list[Path] = []
    for idx in range(1, num_images + 1):
        bg_path = rand.choice(bg_files)
        bg = read_img(bg_path)
        if bg is None:
            continue

        bg = cv2.resize(bg, (target_size, target_size), interpolation=cv2.INTER_AREA)
        placed_boxes: list[tuple[int, int, int, int]] = []
        yolo_labels: list[str] = []

        n_pieces = rand.randint(min_pieces, max_pieces)
        n_negs = int(n_pieces * rand.uniform(*neg_ratio_range))

        tasks: list[tuple[str, object]] = [
            ("piece", rand.choice(pieces_bank)) for _ in range(n_pieces)
        ] + [("neg", rand.choice(neg_patches_bank)) for _ in range(n_negs)]
        rand.shuffle(tasks)

        for kind, item in tasks:
            if kind == "piece":
                cls_id, patch = item  # type: ignore[misc]
                box = transform_and_paste(
                    bg, patch, placed_boxes, max_iou_overlap=max_iou_overlap, rng=rand
                )
                if box is not None:
                    x1, y1, x2, y2 = box
                    cx = ((x1 + x2) / 2.0) / target_size
                    cy = ((y1 + y2) / 2.0) / target_size
                    bw = (x2 - x1) / target_size
                    bh = (y2 - y1) / target_size
                    yolo_labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            else:
                transform_and_paste(
                    bg,
                    item,  # type: ignore[arg-type]
                    placed_boxes,
                    max_iou_overlap=max_iou_overlap,
                    rng=rand,
                )

        out_stem = f"syn_{idx:04d}"
        out_img_path = img_out / f"{out_stem}.jpg"
        write_img(out_img_path, bg)
        (lbl_out / f"{out_stem}.txt").write_text("\n".join(yolo_labels), encoding="utf-8")
        generated.append(out_img_path)

    print(f"[3/3] Hoàn tất! Đã tạo {len(generated)} ảnh tổng hợp tại '{img_out}'.")
    return generated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sinh dữ liệu tổng hợp trên ảnh nền trống.")
    parser.add_argument("--dataset-dir", type=str, default="data/dataset")
    parser.add_argument("--bg-dir", type=str, default="data/empty_background")
    parser.add_argument("--out-dir", type=str, default="data/synthetic_dataset")
    parser.add_argument("--num-images", type=int, default=150)
    parser.add_argument("--target-size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ds = Path(args.dataset_dir)
    bg = Path(args.bg_dir)
    out = Path(args.out_dir)

    rng = random.Random(args.seed) if args.seed is not None else None
    bg_files = create_empty_bg_labels(bg / "images", bg / "labels")
    pieces_bank, neg_patches_bank = extract_banks(ds / "images", ds / "labels", rng=rng)
    generate_synthetic(
        bg_files,
        pieces_bank,
        neg_patches_bank,
        out / "images",
        out / "labels",
        num_images=args.num_images,
        target_size=args.target_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
