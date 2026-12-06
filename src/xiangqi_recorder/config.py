"""Quản lý cấu hình hệ thống từ file YAML và tọa độ 4 góc bàn cờ JSON."""

from __future__ import annotations

import json
import math
import warnings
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
    DEFAULT_NMS_IOU_THRESHOLD,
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
    """Cấu hình mô hình nhận diện YOLO (.pt hoặc Hailo .hef)."""

    model_path: str = "models/yolo/yolo_best_v3.pt"
    imgsz: int = 640
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD
    classes_path: str | None = None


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
    """Cấu hình mô hình phân loại quân cờ RIC-CNN (.pth hoặc ONNX .onnx)."""

    model_path: str = "models/ric_cnn/best_model.pth"
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    crop_box_size: int = 56
    onnx_threads: int = 4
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

        raw_classes_path = yolo_raw.get("classes_path")
        classes_path = str(raw_classes_path) if raw_classes_path is not None else None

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
                iou_threshold=float(
                    yolo_raw.get("iou_threshold", DEFAULT_NMS_IOU_THRESHOLD)
                ),
                classes_path=classes_path,
            ),
            ric_cnn=RicCnnConfig(
                model_path=str(ric_raw.get("model_path", RicCnnConfig.model_path)),
                conf_threshold=float(
                    ric_raw.get("conf_threshold", DEFAULT_CONF_THRESHOLD)
                ),
                crop_box_size=int(ric_raw.get("crop_box_size", RicCnnConfig.crop_box_size)),
                onnx_threads=int(ric_raw.get("onnx_threads", RicCnnConfig.onnx_threads)),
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


def _validate_image_size(
    image_size: Sequence[float] | Any,
    label: str,
) -> tuple[float, float]:
    """Kiểm tra cặp kích thước (width, height) hợp lệ và dương."""
    if isinstance(image_size, (str, bytes)) or not isinstance(image_size, Sequence) or len(image_size) != 2:
        raise ValueError(f"{label} phải là cặp 2 số dương [width, height], nhận được: {image_size!r}")

    raw_w, raw_h = image_size[0], image_size[1]
    if isinstance(raw_w, bool) or isinstance(raw_h, bool):
        raise ValueError(f"{label} phải là cặp 2 số dương [width, height], nhận được: {image_size!r}")

    try:
        w, h = float(raw_w), float(raw_h)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} phải là cặp 2 số dương [width, height], nhận được: {image_size!r}"
        ) from exc

    if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0):
        raise ValueError(f"{label} phải có width > 0 và height > 0, nhận được: {image_size!r}")

    return w, h


def load_corners(
    corners_path: str | Path,
    target_image_size: tuple[int, int] | None = None,
) -> list[list[float]]:
    """Đọc tọa độ 4 góc bàn cờ từ file JSON, hỗ trợ scale theo độ phân giải ảnh.

    Hỗ trợ đồng thời:
    - Định dạng mới: ``{"corners": [[x1, y1], ...], "image_size": [width, height]}``
    - Định dạng cũ: ``[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]``

    Nếu truyền ``target_image_size=(width, height)``:
    - File có ``image_size`` khác ``target_image_size`` -> tự động scale tọa độ theo tỷ lệ.
    - File định dạng cũ không có ``image_size`` nhưng có tọa độ vượt ngoài khung hình ->
      phát cảnh báo ``UserWarning`` và in cảnh báo rõ ràng ra console.
    """
    path = Path(corners_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file tọa độ góc bàn cờ: '{path}'")

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    saved_size: tuple[float, float] | None = None
    if isinstance(raw, list):
        raw_corners = raw
    elif isinstance(raw, Mapping):
        raw_corners = raw.get("corners")
        if "image_size" in raw and raw["image_size"] is not None:
            saved_size = _validate_image_size(raw["image_size"], f"image_size trong '{path}'")
    else:
        raise ValueError(
            f"File góc bàn cờ không hợp lệ (cần list 4 điểm hoặc object chứa 'corners'): '{path}'"
        )

    if not isinstance(raw_corners, list) or len(raw_corners) != 4:
        raise ValueError(f"File góc bàn cờ phải chứa đúng 4 điểm tọa độ: '{path}'")

    parsed: list[list[float]] = []
    for pt in raw_corners:
        if isinstance(pt, (str, bytes)) or not isinstance(pt, Sequence) or len(pt) != 2:
            raise ValueError(f"Mỗi điểm góc phải chứa đúng 2 tọa độ [x, y]: '{path}'")
        parsed.append([float(pt[0]), float(pt[1])])

    if target_image_size is not None:
        target_w, target_h = _validate_image_size(target_image_size, "target_image_size")
        if saved_size is not None:
            saved_w, saved_h = saved_size
            if saved_w != target_w or saved_h != target_h:
                scale_x = target_w / saved_w
                scale_y = target_h / saved_h
                parsed = [[pt[0] * scale_x, pt[1] * scale_y] for pt in parsed]
                print(
                    f"[THÔNG TIN] Đã tự động scale 4 góc bàn cờ trong '{path}' "
                    f"từ {int(round(saved_w))}x{int(round(saved_h))} "
                    f"sang {int(round(target_w))}x{int(round(target_h))}."
                )
        else:
            out_of_bounds = any(
                pt[0] < 0 or pt[1] < 0 or pt[0] > target_w or pt[1] > target_h
                for pt in parsed
            )
            if out_of_bounds:
                msg = (
                    f"File góc '{path}' dùng định dạng cũ (không có 'image_size') "
                    f"nhưng có tọa độ vượt ngoài kích thước khung hình hiện tại "
                    f"({int(round(target_w))}x{int(round(target_h))}). "
                    f"File góc có thể đã lưu ở độ phân giải khác — hãy hiệu chuẩn lại "
                    f"bằng 'xiangqi-calibrate --reselect'."
                )
                warnings.warn(msg, UserWarning, stacklevel=2)
                print(f"[CẢNH BÁO] {msg}")

    return parsed


def save_corners(
    corners: Sequence[Sequence[float]],
    corners_path: str | Path,
    image_size: tuple[int, int] | None = None,
) -> Path:
    """Lưu tọa độ 4 góc bàn cờ ra file JSON (kèm ``image_size: [width, height]`` nếu cung cấp)."""
    if len(corners) != 4:
        raise ValueError("Cần truyền đúng 4 điểm tọa độ góc bàn cờ.")

    serialized: list[list[int]] = []
    for pt in corners:
        if isinstance(pt, (str, bytes)) or not isinstance(pt, Sequence) or len(pt) != 2:
            raise ValueError("Mỗi điểm góc phải chứa đúng 2 tọa độ [x, y].")
        serialized.append([int(round(pt[0])), int(round(pt[1]))])

    path = Path(corners_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if image_size is not None:
        w, h = _validate_image_size(image_size, "image_size")
        payload: Any = {
            "corners": serialized,
            "image_size": [int(round(w)), int(round(h))],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    else:
        with path.open("w", encoding="utf-8") as f:
            json.dump(serialized, f)

    return path
