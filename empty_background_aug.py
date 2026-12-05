import random
from pathlib import Path
import cv2
import numpy as np

# ================= CẤU HÌNH =================
DATASET_IMG_DIR = Path("./dataset/images")
DATASET_LBL_DIR = Path("./dataset/labels")

BG_IMG_DIR = Path("./empty_background/images")
BG_LBL_DIR = Path("./empty_background/labels")

OUT_IMG_DIR = Path("./synthetic_dataset/images")
OUT_LBL_DIR = Path("./synthetic_dataset/labels")

NUM_SYNTHETIC_IMAGES = 150       # Tổng số ảnh cắt ghép muốn tạo
TARGET_SIZE = 640                # Resize nền về 640x640 cho khớp tỷ lệ ảnh train
MIN_PIECES_PER_IMG = 8           # Số quân cờ tối thiểu dán lên 1 ảnh
MAX_PIECES_PER_IMG = 18          # Số quân cờ tối đa dán lên 1 ảnh
NEG_RATIO_RANGE = (0.8, 1.2)     # Tỷ lệ mảnh nền giả so với số quân cờ (0.8 - 1.2 lần)
MAX_IOU_OVERLAP = 0.05           # Độ chồng lấn tối đa cho phép giữa các mảnh dán

# Chỉ lấy 14 lớp quân cờ (bỏ qua 7: None và 15: intersection nếu có)
VALID_CLASSES = {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14}
# ============================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_img(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_img(path: Path, img):
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / float(areaA + areaB - inter)


def create_empty_bg_labels():
    """Tạo file nhãn rỗng (0 byte) cho toàn bộ ảnh trong ./empty_background/images."""
    BG_LBL_DIR.mkdir(parents=True, exist_ok=True)
    bg_files = sorted([p for p in BG_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    for bf in bg_files:
        lbl_path = BG_LBL_DIR / f"{bf.stem}.txt"
        lbl_path.write_text("", encoding="utf-8")
    print(f"[1/3] Đã tạo {len(bg_files)} file nhãn rỗng tại '{BG_LBL_DIR}'.")
    return bg_files


def extract_banks():
    """Trích xuất ngân hàng quân cờ và mảnh nền không chứa quân cờ từ ./dataset."""
    pieces_bank = []      # List[(class_id, crop_img)]
    neg_patches_bank = [] # List[crop_img]

    img_files = sorted([p for p in DATASET_IMG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS])
    for img_path in img_files:
        lbl_path = DATASET_LBL_DIR / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        img = read_img(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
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
            if cls_id in VALID_CLASSES:
                pieces_bank.append((cls_id, img[y1:y2, x1:x2].copy()))

        # Cắt ngẫu nhiên tối đa 4 mảnh nền trống (không chạm bất kỳ bbox nào) từ mỗi ảnh gốc
        if gt_boxes:
            avg_w = int(np.mean([b[2] - b[0] for b in gt_boxes]))
            avg_h = int(np.mean([b[3] - b[1] for b in gt_boxes]))
            sampled = 0
            for _ in range(30):
                if sampled >= 4:
                    break
                pw = max(25, int(avg_w * random.uniform(0.8, 1.2)))
                ph = max(25, int(avg_h * random.uniform(0.8, 1.2)))
                if w - pw <= 0 or h - ph <= 0:
                    continue
                nx1 = random.randint(0, w - pw)
                ny1 = random.randint(0, h - ph)
                cand_box = (nx1, ny1, nx1 + pw, ny1 + ph)

                if all(compute_iou(cand_box, b) == 0.0 for b in gt_boxes):
                    neg_patches_bank.append(img[ny1:ny1 + ph, nx1:nx1 + pw].copy())
                    sampled += 1

    print(f"[2/3] Đã trích xuất {len(pieces_bank)} quân cờ và {len(neg_patches_bank)} mảnh nền trống.")
    return pieces_bank, neg_patches_bank


def transform_and_paste(bg_img, patch, placed_boxes):
    """Xoay, co giãn nhẹ, cắt mặt nạ elip làm mềm viền và dán lên nền."""
    bh_bg, bw_bg = bg_img.shape[:2]

    # Co giãn nhẹ kích thước
    scale = random.uniform(0.85, 1.15)
    ph, pw = patch.shape[:2]
    nw = max(20, min(bw_bg // 3, int(pw * scale)))
    nh = max(20, min(bh_bg // 3, int(ph * scale)))
    resized = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # Xoay góc ngẫu nhiên (dùng BORDER_REPLICATE để tránh viền đen ở góc)
    angle = random.uniform(0, 360)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
    rotated = cv2.warpAffine(resized, M, (nw, nh), borderMode=cv2.BORDER_REPLICATE)

    # Tìm vị trí dán không chồng lấn quá mức
    for _ in range(25):
        x1 = random.randint(0, bw_bg - nw)
        y1 = random.randint(0, bh_bg - nh)
        cand_box = (x1, y1, x1 + nw, y1 + nh)

        if all(compute_iou(cand_box, b) <= MAX_IOU_OVERLAP for b in placed_boxes):
            # Tạo mặt nạ elip nội tiếp và làm mềm viền (feathering)
            mask = np.zeros((nh, nw), dtype=np.float32)
            center = (nw // 2, nh // 2)
            axes = (max(1, int(nw * 0.46)), max(1, int(nh * 0.46)))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (5, 5), 0)
            alpha = mask[:, :, np.newaxis]

            # Hòa trộn (Alpha Blending) lên ảnh nền
            roi = bg_img[y1:y1 + nh, x1:x1 + nw].astype(np.float32)
            blended = rotated.astype(np.float32) * alpha + roi * (1.0 - alpha)
            bg_img[y1:y1 + nh, x1:x1 + nw] = blended.astype(np.uint8)

            placed_boxes.append(cand_box)
            return cand_box

    return None


def generate_synthetic(bg_files, pieces_bank, neg_patches_bank):
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_LBL_DIR.mkdir(parents=True, exist_ok=True)

    if not bg_files or not pieces_bank or not neg_patches_bank:
        print("Thiếu dữ liệu đầu vào (ảnh nền, quân cờ hoặc mảnh nền trống).")
        return

    for idx in range(1, NUM_SYNTHETIC_IMAGES + 1):
        bg_path = random.choice(bg_files)
        bg = read_img(bg_path)
        if bg is None:
            continue

        bg = cv2.resize(bg, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        placed_boxes = []
        yolo_labels = []

        n_pieces = random.randint(MIN_PIECES_PER_IMG, MAX_PIECES_PER_IMG)
        n_negs = int(n_pieces * random.uniform(*NEG_RATIO_RANGE))

        # Trộn thứ tự dán giữa quân cờ thật và mảnh nền giả
        tasks = [("piece", random.choice(pieces_bank)) for _ in range(n_pieces)] + \
                [("neg", random.choice(neg_patches_bank)) for _ in range(n_negs)]
        random.shuffle(tasks)

        for kind, item in tasks:
            if kind == "piece":
                cls_id, patch = item
                box = transform_and_paste(bg, patch, placed_boxes)
                if box is not None:
                    x1, y1, x2, y2 = box
                    cx = ((x1 + x2) / 2.0) / TARGET_SIZE
                    cy = ((y1 + y2) / 2.0) / TARGET_SIZE
                    bw = (x2 - x1) / TARGET_SIZE
                    bh = (y2 - y1) / TARGET_SIZE
                    yolo_labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            else:
                # Dán mảnh nền giả bằng cùng kỹ thuật nhưng KHÔNG ghi nhãn
                transform_and_paste(bg, item, placed_boxes)

        out_stem = f"syn_{idx:04d}"
        write_img(OUT_IMG_DIR / f"{out_stem}.jpg", bg)
        (OUT_LBL_DIR / f"{out_stem}.txt").write_text("\n".join(yolo_labels), encoding="utf-8")

    print(f"[3/3] Hoàn tất! Đã tạo {NUM_SYNTHETIC_IMAGES} ảnh tổng hợp tại '{OUT_IMG_DIR}'.")


if __name__ == "__main__":
    bg_files = create_empty_bg_labels()
    pieces_bank, neg_patches_bank = extract_banks()
    generate_synthetic(bg_files, pieces_bank, neg_patches_bank)