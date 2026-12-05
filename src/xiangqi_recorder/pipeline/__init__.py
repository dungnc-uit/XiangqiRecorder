"""Điều phối vòng lặp nhận diện (GUI & headless) và hiển thị trực quan."""

from xiangqi_recorder.pipeline.runner import list_images_in_dir, run_recording_pipeline
from xiangqi_recorder.pipeline.visualizer import (
    draw_debug_views,
    draw_hud,
    print_board_matrix,
    select_four_corners,
)

__all__ = [
    "draw_debug_views",
    "draw_hud",
    "list_images_in_dir",
    "print_board_matrix",
    "run_recording_pipeline",
    "select_four_corners",
]
