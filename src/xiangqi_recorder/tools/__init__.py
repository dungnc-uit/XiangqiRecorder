"""Các công cụ phụ trợ: hiệu chỉnh góc bàn cờ, đánh giá UCI, đồng bộ/chỉnh nhãn và giả lập IP Camera."""

from xiangqi_recorder.tools.label_crop_adjust import (
    convert_yolo_label_lines,
    convert_yolo_labels,
)
from xiangqi_recorder.tools.label_sync import (
    copy_and_fix_json,
    watch_and_propagate_json,
)
from xiangqi_recorder.tools.run_scenarios import (
    ScenarioResult,
    ScenarioSpec,
    load_scenarios,
    run_single_scenario,
)

__all__ = [
    "ScenarioResult",
    "ScenarioSpec",
    "convert_yolo_label_lines",
    "convert_yolo_labels",
    "copy_and_fix_json",
    "load_scenarios",
    "run_single_scenario",
    "watch_and_propagate_json",
]
