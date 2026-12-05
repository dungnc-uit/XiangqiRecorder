"""Điều phối vòng lặp nhận diện (GUI & headless) và hiển thị trực quan."""

from xiangqi_recorder.pipeline.auto_init import (
    ROI_MODES,
    AutoInitConfig,
    AutoInitResult,
    ValidationResult,
    apply_roi_transform,
)
from xiangqi_recorder.pipeline.runner import (
    list_images_in_dir,
    run_auto_recording_pipeline,
    run_recording_pipeline,
)
from xiangqi_recorder.pipeline.visualizer import (
    draw_debug_views,
    draw_hud,
    print_board_matrix,
    select_four_corners,
)

__all__ = [
    "AutoInitConfig",
    "AutoInitResult",
    "ROI_MODES",
    "ValidationResult",
    "apply_roi_transform",
    "draw_debug_views",
    "draw_hud",
    "list_images_in_dir",
    "print_board_matrix",
    "run_auto_recording_pipeline",
    "run_recording_pipeline",
    "select_four_corners",
]
