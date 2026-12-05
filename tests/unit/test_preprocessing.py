"""Unit tests cho nhóm tiền xử lý ảnh xiangqi_recorder.preprocessing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from xiangqi_recorder.preprocessing.augmentation import (
    compute_iou,
    create_empty_bg_labels,
    extract_banks,
    generate_synthetic,
    read_img,
    write_img,
)
from xiangqi_recorder.preprocessing.crop import (
    batch_crop_fixed_ratio,
    compute_target_size,
    crop_and_resize_image,
    parse_ratio,
)
from xiangqi_recorder.preprocessing.static_scenes import (
    compute_changed_percent,
    extract_shadow_invariant_map,
    extract_static_scenes,
)
from xiangqi_recorder.preprocessing.warp import (
    batch_warp_chessboard,
    compute_warp_transform,
    rotate_image,
    warp_and_center_board,
)


def test_parse_ratio_and_target_size() -> None:
    assert parse_ratio("1:1") == (1.0, 1.0)
    assert parse_ratio("16:9") == (16.0, 9.0)
    assert compute_target_size("4:3", 640) == (640, 480)
    with pytest.raises(ValueError):
        parse_ratio("invalid")
    with pytest.raises(ValueError):
        parse_ratio("0:4")


def test_crop_and_resize_and_batch_crop(tmp_path: Path) -> None:
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[20:120, 50:150] = (0, 255, 0)
    cropped = crop_and_resize_image(img, (50, 20, 100, 100), (64, 64))
    assert cropped.shape == (64, 64, 3)
    assert int(cropped[32, 32, 1]) > 200

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    cv2.imwrite(str(in_dir / "a.jpg"), img)

    saved = batch_crop_fixed_ratio(
        in_dir, out_dir, aspect_ratio="1:1", target_width=64, crop_box=(50, 20, 100, 100)
    )
    assert len(saved) == 1
    out_img = cv2.imread(str(saved[0]))
    assert out_img is not None and out_img.shape == (64, 64, 3)


def test_rotate_image_and_warp_board(tmp_path: Path) -> None:
    rect = np.zeros((40, 60, 3), dtype=np.uint8)
    assert rotate_image(rect, 0).shape == (40, 60, 3)
    assert rotate_image(rect, 90).shape == (60, 40, 3)
    assert rotate_image(rect, -90).shape == (60, 40, 3)
    assert rotate_image(rect, 180).shape == (40, 60, 3)
    with pytest.raises(ValueError):
        rotate_image(rect, 45)

    corners = np.array([[10, 10], [190, 10], [190, 170], [10, 170]], dtype=np.float32)
    M, w, h, rot = compute_warp_transform(corners, camera_view="side_cw", max_size=128)
    assert rot == 90
    assert max(w, h) == 128

    src_img = np.full((200, 200, 3), 150, dtype=np.uint8)
    warped = warp_and_center_board(src_img, M, w, h, 128, rot)
    assert warped.shape == (128, 128, 3)

    in_dir = tmp_path / "raw"
    out_dir = tmp_path / "warped"
    in_dir.mkdir()
    cv2.imwrite(str(in_dir / "board.jpg"), src_img)

    saved = batch_warp_chessboard(
        in_dir,
        out_dir,
        camera_view="front",
        max_size=128,
        fixed_corners=corners.tolist(),
    )
    assert len(saved) == 1
    assert cv2.imread(str(saved[0])).shape == (128, 128, 3)


def test_shadow_invariant_map_and_static_scene_extraction(tmp_path: Path) -> None:
    frame_a = np.full((80, 80, 3), 120, dtype=np.uint8)
    cv2.circle(frame_a, (30, 30), 10, (0, 0, 220), -1)

    feat_a = extract_shadow_invariant_map(frame_a)
    assert feat_a.shape == frame_a.shape
    assert compute_changed_percent(feat_a, feat_a, diff_threshold=12) == pytest.approx(0.0)

    # Tạo video tổng hợp: 10 frame giữ nguyên -> 2 frame chuyển động -> 10 frame trạng thái mới
    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (80, 80),
    )
    frame_b = np.full((80, 80, 3), 120, dtype=np.uint8)
    cv2.circle(frame_b, (50, 50), 10, (0, 0, 220), -1)

    for _ in range(10):
        writer.write(frame_a)
    # Khung chuyển tiếp tạo độ biến thiên để reset bộ đếm tĩnh
    moving = frame_a.copy()
    cv2.rectangle(moving, (5, 5), (75, 75), (255, 255, 255), -1)
    writer.write(moving)
    for _ in range(10):
        writer.write(frame_b)
    writer.release()

    out_dir = tmp_path / "static_out"
    saved = extract_static_scenes(
        video_path,
        out_dir,
        method="basic",
        static_duration_sec=0.4,
        check_interval_sec=0.1,
        debug_log=False,
    )
    assert len(saved) >= 2


def test_augmentation_iou_banks_and_synthetic_generation(tmp_path: Path) -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)

    ds_img = tmp_path / "ds" / "images"
    ds_lbl = tmp_path / "ds" / "labels"
    bg_img = tmp_path / "bg" / "images"
    bg_lbl = tmp_path / "bg" / "labels"
    out_img = tmp_path / "syn" / "images"
    out_lbl = tmp_path / "syn" / "labels"
    for d in (ds_img, ds_lbl, bg_img):
        d.mkdir(parents=True)

    sample = np.full((200, 200, 3), 180, dtype=np.uint8)
    cv2.circle(sample, (40, 40), 18, (0, 0, 200), -1)
    assert write_img(ds_img / "s1.jpg", sample)
    assert read_img(ds_img / "s1.jpg") is not None
    # Nhãn YOLO đặt 1 quân cờ lớp 8 ở góc trên-trái (40, 40), kích thước 36x36
    (ds_lbl / "s1.txt").write_text("8 0.20 0.20 0.18 0.18\n", encoding="utf-8")

    bg_sample = np.full((200, 200, 3), 100, dtype=np.uint8)
    write_img(bg_img / "bg1.jpg", bg_sample)

    bg_files = create_empty_bg_labels(bg_img, bg_lbl)
    assert len(bg_files) == 1
    assert (bg_lbl / "bg1.txt").read_text(encoding="utf-8") == ""

    pieces_bank, neg_bank = extract_banks(ds_img, ds_lbl)
    assert len(pieces_bank) == 1
    assert pieces_bank[0][0] == 8
    assert len(neg_bank) >= 1

    generated = generate_synthetic(
        bg_files,
        pieces_bank,
        neg_bank,
        out_img,
        out_lbl,
        num_images=2,
        target_size=256,
        min_pieces=2,
        max_pieces=3,
        seed=42,
    )
    assert len(generated) == 2
    assert (out_lbl / "syn_0001.txt").exists()
