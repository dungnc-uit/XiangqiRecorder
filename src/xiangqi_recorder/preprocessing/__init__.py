"""Tiền xử lý ảnh & dữ liệu: trích khung tĩnh, cắt ảnh, nắn phối cảnh và tăng cường dữ liệu."""

from xiangqi_recorder.preprocessing.augmentation import (
    VALID_PIECE_CLASSES,
    compute_iou,
    create_empty_bg_labels,
    extract_banks,
    generate_synthetic,
    read_img,
    transform_and_paste,
    write_img,
)
from xiangqi_recorder.preprocessing.crop import (
    batch_crop_fixed_ratio,
    compute_target_size,
    crop_and_resize_image,
    interactive_crop_preview,
    parse_ratio,
)
from xiangqi_recorder.preprocessing.static_scenes import (
    compute_changed_percent,
    extract_shadow_invariant_map,
    extract_static_scenes,
    select_roi_interactively,
)
from xiangqi_recorder.preprocessing.warp import (
    batch_warp_chessboard,
    compute_warp_transform,
    rotate_image,
    select_4_corners,
    warp_and_center_board,
)

__all__ = [
    "VALID_PIECE_CLASSES",
    "batch_crop_fixed_ratio",
    "batch_warp_chessboard",
    "compute_changed_percent",
    "compute_iou",
    "compute_target_size",
    "compute_warp_transform",
    "create_empty_bg_labels",
    "crop_and_resize_image",
    "extract_banks",
    "extract_shadow_invariant_map",
    "extract_static_scenes",
    "generate_synthetic",
    "interactive_crop_preview",
    "parse_ratio",
    "read_img",
    "rotate_image",
    "select_4_corners",
    "select_roi_interactively",
    "transform_and_paste",
    "warp_and_center_board",
    "write_img",
]
