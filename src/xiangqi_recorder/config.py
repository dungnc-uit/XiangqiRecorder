"""Quản lý cấu hình hệ thống từ file YAML và tọa độ 4 góc bàn cờ JSON."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from xiangqi_recorder.constants import (
    DEFAULT_ANCHOR_X_RATIO,
    DEFAULT_ANCHOR_Y_RATIO,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_MAX_DIST_THRESHOLD,
    DEFAULT_STABLE_FRAMES_REQUIRED,
    ORIENTATION_CYCLE,
)


@dataclass
class AutoFixConfig:
    """Cấu hình bật/tắt độc lập 4 cơ chế tự sửa lỗi khi ghi biên bản."""

    fix_init_board: bool = True
    fix_missing_pieces: bool = True
    fix_wrong_label_move: bool = True
    fix_multi_move_recovery: bool = True

    def to_dict(self) -> dict[str, bool]:
        return {
            "fix_init_board": self.fix_init_board,
            "fix_missing_pieces": self.fix_missing_pieces,
            "fix_wrong_label_move": self.fix_wrong_label_move,
            "fix_multi_move_recovery": self.fix_multi_move_recovery,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> AutoFixConfig:
        if not data:
            return cls()
        return cls(
            fix_init_board=bool(data.get("fix_init_board", True)),
            fix_missing_pieces=bool(data.get("fix_missing_pieces", True)),
            fix_wrong_label_move=bool(data.get("fix_wrong_label_move", True)),
            fix_multi_move_recovery=bool(data.get("fix_multi_move_recovery", True)),
        )


@dataclass
class BoardConfig:
    """Cấu hình bàn cờ, hướng camera, điểm neo và độ ổn định khung hình."""

    orientation: str = "90_cw"
    red_at_bottom: bool = False
    anchor_x: float = DEFAULT_ANCHOR_X_RATIO
    anchor_y: float = DEFAULT_ANCHOR_Y_RATIO
    max_dist_threshold: float = DEFAULT_MAX_DIST_THRESHOLD
    stable_frames_required: int = DEFAULT_STABLE_FRAMES_REQUIRED

    def __post_init__(self) -> None:
        if self.orientation not in ORIENTATION_CYCLE:
            raise ValueError(
                f"orientation không hợp lệ: '{self.orientation}'. "
                f"Chỉ hỗ trợ: {ORIENTATION_CYCLE}"
            )


@dataclass
class YoloConfig:
    """Cấu hình mô hình nhận diện YOLO."""

    model_path: str = "models/yolo/yolo_best_v3.pt"
    imgsz: int = 640
    conf_threshold: float = DEFAULT_CONF_THRESHOLD


@dataclass
class HoughConfig:
    """Tham số bộ phát hiện hình tròn HoughCircles."""

    dp: float = 1.0
    min_dist: float = 30.0
    param1: float = 100.0
    param2: float = 20.0
    min_radius: int = 18
    max_radius: int = 26


@dataclass
class EllipseConfig:
    """Tham số bộ phát hiện hình elip AdaptiveThreshold + fitEllipse."""

    min_axis: int = 22
    max_axis: int = 72
    max_aspect_ratio: float = 1.8
    min_dist: int = 32
    canny_low: int = 25
    canny_high: int = 100


@dataclass
class RicCnnConfig:
    """Cấu hình mô hình phân loại quân cờ RIC-CNN."""

    model_path: str = "models/ric_cnn/best_model.pth"
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    crop_box_size: int = 56
    hough: HoughConfig = field(default_factory=HoughConfig)
    ellipse: EllipseConfig = field(default_factory=EllipseConfig)


@dataclass
class AppConfig:
    """Cấu hình tổng thể cho phiên chạy XiangqiRecorder."""

    backend: str = "yolo"
    source: str = "http://127.0.0.1:5000/video_feed"
    corners_file: str = "configs/corners/board_corners_90_60_cropted.json"
    log_file: str = "outputs/logs/bien_ban.txt"
    board: BoardConfig = field(default_factory=BoardConfig)
    auto_fix: AutoFixConfig = field(default_factory=AutoFixConfig)
    yolo: YoloConfig = field(default_factory=YoloConfig)
    ric_cnn: RicCnnConfig = field(default_factory=RicCnnConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> AppConfig:
        if not data:
            return cls()

        board_raw = data.get("board") or {}
        yolo_raw = data.get("yolo") or {}
        ric_raw = data.get("ric_cnn") or {}
        hough_raw = ric_raw.get("hough") or {}
        ellipse_raw = ric_raw.get("ellipse") or {}

        return cls(
            backend=str(data.get("backend", "yolo")),
            source=str(data.get("source", cls.source)),
            corners_file=str(data.get("corners_file", cls.corners_file)),
            log_file=str(data.get("log_file", cls.log_file)),
            board=BoardConfig(
                orientation=str(board_raw.get("orientation", "90_cw")),
                red_at_bottom=bool(board_raw.get("red_at_bottom", False)),
                anchor_x=float(board_raw.get("anchor_x", DEFAULT_ANCHOR_X_RATIO)),
                anchor_y=float(board_raw.get("anchor_y", DEFAULT_ANCHOR_Y_RATIO)),
                max_dist_threshold=float(
                    board_raw.get("max_dist_threshold", DEFAULT_MAX_DIST_THRESHOLD)
                ),
                stable_frames_required=int(
                    board_raw.get("stable_frames_required", DEFAULT_STABLE_FRAMES_REQUIRED)
                ),
            ),
            auto_fix=AutoFixConfig.from_dict(data.get("auto_fix")),
            yolo=YoloConfig(
                model_path=str(yolo_raw.get("model_path", YoloConfig.model_path)),
                imgsz=int(yolo_raw.get("imgsz", YoloConfig.imgsz)),
                conf_threshold=float(
                    yolo_raw.get("conf_threshold", DEFAULT_CONF_THRESHOLD)
                ),
            ),
            ric_cnn=RicCnnConfig(
                model_path=str(ric_raw.get("model_path", RicCnnConfig.model_path)),
                conf_threshold=float(
                    ric_raw.get("conf_threshold", DEFAULT_CONF_THRESHOLD)
                ),
                crop_box_size=int(ric_raw.get("crop_box_size", RicCnnConfig.crop_box_size)),
                hough=HoughConfig(
                    dp=float(hough_raw.get("dp", HoughConfig.dp)),
                    min_dist=float(hough_raw.get("min_dist", HoughConfig.min_dist)),
                    param1=float(hough_raw.get("param1", HoughConfig.param1)),
                    param2=float(hough_raw.get("param2", HoughConfig.param2)),
                    min_radius=int(hough_raw.get("min_radius", HoughConfig.min_radius)),
                    max_radius=int(hough_raw.get("max_radius", HoughConfig.max_radius)),
                ),
                ellipse=EllipseConfig(
                    min_axis=int(ellipse_raw.get("min_axis", EllipseConfig.min_axis)),
                    max_axis=int(ellipse_raw.get("max_axis", EllipseConfig.max_axis)),
                    max_aspect_ratio=float(
                        ellipse_raw.get("max_aspect_ratio", EllipseConfig.max_aspect_ratio)
                    ),
                    min_dist=int(ellipse_raw.get("min_dist", EllipseConfig.min_dist)),
                    canny_low=int(ellipse_raw.get("canny_low", EllipseConfig.canny_low)),
                    canny_high=int(ellipse_raw.get("canny_high", EllipseConfig.canny_high)),
                ),
            ),
        )


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Nạp cấu hình từ file YAML; trả về cấu hình mặc định nếu không truyền đường dẫn."""
    if config_path is None:
        return AppConfig()

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: '{path}'")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if not isinstance(raw, Mapping):
        raise ValueError(f"File cấu hình YAML không hợp lệ (cần dạng mapping): '{path}'")

    return AppConfig.from_dict(raw)


def load_corners(corners_path: str | Path) -> list[list[float]]:
    """Đọc tọa độ 4 góc bàn cờ từ file JSON."""
    path = Path(corners_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file tọa độ góc bàn cờ: '{path}'")

    with path.open("r", encoding="utf-8") as f:
        corners = json.load(f)

    if not isinstance(corners, list) or len(corners) != 4:
        raise ValueError(f"File góc bàn cờ phải chứa đúng 4 điểm tọa độ: '{path}'")

    return [[float(pt[0]), float(pt[1])] for pt in corners]


def save_corners(
    corners: Sequence[Sequence[float]], corners_path: str | Path
) -> Path:
    """Lưu tọa độ 4 góc bàn cờ ra file JSON."""
    if len(corners) != 4:
        raise ValueError("Cần truyền đúng 4 điểm tọa độ góc bàn cờ.")

    path = Path(corners_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [[int(round(pt[0])), int(round(pt[1]))] for pt in corners]

    with path.open("w", encoding="utf-8") as f:
        json.dump(serialized, f)

    return path
