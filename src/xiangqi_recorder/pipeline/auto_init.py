"""Tự động canh khung bàn cờ (Auto-Calibration) bằng Sliding Window và 4 quân Xe."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.board.geometry import order_points
from xiangqi_recorder.constants import (
    BLACK_CHARIOT_CLASS,
    DEFAULT_ANCHOR_X_RATIO,
    DEFAULT_ANCHOR_Y_RATIO,
    RED_CHARIOT_CLASS,
)
from xiangqi_recorder.recognition.base import Detection, PieceDetector

LIVE_STREAM_PREFIXES: tuple[str, ...] = (
    "rtsp://",
    "rtsps://",
    "http://",
    "https://",
    "rtmp://",
    "udp://",
)

CALIBRATION_WINDOW_NAME = "Xiangqi Auto-Calibration (4 Quan Xe) - Nhan 'q' de huy"

ROI_MODES: tuple[str, ...] = ("square-crop", "letterbox", "tight")
LETTERBOX_PAD_COLOR: tuple[int, int, int] = (114, 114, 114)


@dataclass
class AutoInitConfig:
    """Tham số cấu hình cho bước tự động canh khung bằng 4 quân Xe."""

    window_size: int = 640
    overlap: float = 0.25
    nms_iou: float = 0.45
    merge_dist_ratio: float = 0.50
    min_area_px: float = 10000.0
    roi_mode: str = "square-crop"
    roi_padding_ratio: float = 0.07
    roi_min_padding_px: int = 40
    max_attempts: int | None = None
    timeout_seconds: float | None = None
    retry_interval: float = 0.30
    drain_buffer_frames: int = 8

    def __post_init__(self) -> None:
        if self.window_size <= 0:
            raise ValueError(f"window_size phải > 0, nhận được: {self.window_size}")
        if not (0.0 <= self.overlap < 1.0):
            raise ValueError(f"overlap phải nằm trong [0.0, 1.0), nhận được: {self.overlap}")
        if not (0.0 < self.nms_iou <= 1.0):
            raise ValueError(f"nms_iou phải nằm trong (0.0, 1.0], nhận được: {self.nms_iou}")
        if self.merge_dist_ratio < 0.0:
            raise ValueError(
                f"merge_dist_ratio phải >= 0, nhận được: {self.merge_dist_ratio}"
            )
        if self.min_area_px <= 0.0:
            raise ValueError(f"min_area_px phải > 0, nhận được: {self.min_area_px}")
        if self.roi_mode not in ROI_MODES:
            raise ValueError(
                f"roi_mode không hợp lệ: '{self.roi_mode}'. Chỉ hỗ trợ {ROI_MODES}."
            )
        if self.roi_padding_ratio < 0.0:
            raise ValueError(
                f"roi_padding_ratio phải >= 0, nhận được: {self.roi_padding_ratio}"
            )
        if self.roi_min_padding_px < 0:
            raise ValueError(
                f"roi_min_padding_px phải >= 0, nhận được: {self.roi_min_padding_px}"
            )
        if self.max_attempts is not None and self.max_attempts <= 0:
            raise ValueError(
                f"max_attempts phải > 0 hoặc None, nhận được: {self.max_attempts}"
            )
        if self.timeout_seconds is not None and self.timeout_seconds <= 0.0:
            raise ValueError(
                f"timeout_seconds phải > 0 hoặc None, nhận được: {self.timeout_seconds}"
            )
        if self.retry_interval < 0.0:
            raise ValueError(f"retry_interval phải >= 0, nhận được: {self.retry_interval}")
        if self.drain_buffer_frames < 0:
            raise ValueError(
                f"drain_buffer_frames phải >= 0, nhận được: {self.drain_buffer_frames}"
            )


@dataclass
class ValidationResult:
    """Kết quả kiểm tra điều kiện hợp lệ của 4 quân Xe trên một khung hình."""

    is_valid: bool
    reason: str
    red_chariots: list[Detection] = field(default_factory=list)
    black_chariots: list[Detection] = field(default_factory=list)


@dataclass
class AutoInitResult:
    """Kết quả tự động canh khung sau khi phát hiện hợp lệ 4 quân Xe."""

    roi: tuple[int, int, int, int]  # (x1, y1, x2, y2) trên khung hình gốc
    roi_corners: list[list[float]]  # 4 góc bàn cờ theo hệ tọa độ ảnh sau ROI + padding
    frame_corners: list[list[float]]  # 4 góc bàn cờ theo hệ tọa độ khung hình gốc
    orientation: str  # "0" | "90_cw" | "90_ccw"
    red_at_bottom: bool
    roi_padding: tuple[int, int, int, int] = (0, 0, 0, 0)  # (top, bottom, left, right)
    roi_mode: str = "square-crop"
    chariots: list[Detection] = field(default_factory=list)
    attempts: int = 1
    elapsed_seconds: float = 0.0

    @property
    def roi_size(self) -> tuple[int, int]:
        """Trả về kích thước (width, height) của ảnh đầu ra sau cắt ROI và đệm viền."""
        x1, y1, x2, y2 = self.roi
        pad_top, pad_bottom, pad_left, pad_right = self.roi_padding
        return ((x2 - x1) + pad_left + pad_right, (y2 - y1) + pad_top + pad_bottom)


def is_live_stream_source(source: str | int) -> bool:
    """Xác định nguồn đầu vào có phải luồng camera trực tiếp (RTSP/HTTP/webcam) không."""
    if isinstance(source, int):
        return True
    cleaned = source.strip()
    if cleaned.isdigit():
        return True
    lower = cleaned.lower()
    return lower.startswith(LIVE_STREAM_PREFIXES)


def generate_sliding_windows(
    frame_w: int,
    frame_h: int,
    window_size: int = 640,
    overlap: float = 0.25,
) -> list[tuple[int, int, int, int]]:
    """Sinh danh sách tọa độ cửa sổ trượt (x1, y1, x2, y2) phủ kín khung hình."""
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError(f"Kích thước khung hình không hợp lệ: {frame_w}x{frame_h}")
    if window_size <= 0:
        raise ValueError(f"window_size phải > 0, nhận được: {window_size}")
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap phải nằm trong [0.0, 1.0), nhận được: {overlap}")

    step = max(1, int(round(window_size * (1.0 - overlap))))

    def _axis_starts(length: int) -> list[int]:
        if length <= window_size:
            return [0]
        starts = list(range(0, length - window_size, step))
        last = length - window_size
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    xs = _axis_starts(frame_w)
    ys = _axis_starts(frame_h)
    win_w = min(window_size, frame_w)
    win_h = min(window_size, frame_h)

    windows: list[tuple[int, int, int, int]] = []
    for y in ys:
        for x in xs:
            windows.append((x, y, x + win_w, y + win_h))
    return windows


def _compute_iou(a: Detection, b: Detection) -> float:
    """Tính chỉ số IoU giữa hai bounding box."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter_area
    return (inter_area / union) if union > 0.0 else 0.0


def _det_center(det: Detection, anchor_x: float = 0.5, anchor_y: float = 0.5) -> tuple[float, float]:
    return (
        det.x1 + (det.x2 - det.x1) * anchor_x,
        det.y1 + (det.y2 - det.y1) * anchor_y,
    )


def deduplicate_detections(
    detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.45,
    merge_dist_ratio: float = 0.50,
    border_flags: Sequence[bool] | None = None,
) -> list[Detection]:
    """Khử trùng lặp quân cờ ở vùng chồng lấn bằng Class-aware IoU NMS + gộp tâm gần nhau."""
    if not detections:
        return []

    if border_flags is not None and len(border_flags) != len(detections):
        raise ValueError("border_flags phải có cùng độ dài với detections.")

    flags = list(border_flags) if border_flags is not None else [False] * len(detections)

    by_class: dict[str, list[tuple[Detection, bool]]] = {}
    for det, touches_border in zip(detections, flags):
        by_class.setdefault(det.cls_name, []).append((det, touches_border))

    kept_all: list[Detection] = []
    for items in by_class.values():
        # Ưu tiên box không bị cắt ở biên cửa sổ trượt khi độ tin cậy tương đương
        ordered = sorted(
            items,
            key=lambda item: item[0].conf - (0.10 if item[1] else 0.0),
            reverse=True,
        )
        kept_class: list[Detection] = []
        for cand, _ in ordered:
            cx, cy = _det_center(cand)
            cand_size = 0.5 * ((cand.x2 - cand.x1) + (cand.y2 - cand.y1))
            is_duplicate = False
            for existing in kept_class:
                if _compute_iou(cand, existing) >= iou_threshold:
                    is_duplicate = True
                    break
                if merge_dist_ratio > 0.0:
                    ex, ey = _det_center(existing)
                    ex_size = 0.5 * ((existing.x2 - existing.x1) + (existing.y2 - existing.y1))
                    dist_thresh = merge_dist_ratio * max(cand_size, ex_size)
                    if math.hypot(cx - ex, cy - ey) <= dist_thresh:
                        is_duplicate = True
                        break
            if not is_duplicate:
                kept_class.append(cand)
        kept_all.extend(kept_class)

    kept_all.sort(key=lambda d: d.conf, reverse=True)
    return kept_all


def detect_with_sliding_window(
    frame: np.ndarray,
    detector: PieceDetector,
    config: AutoInitConfig | None = None,
) -> list[Detection]:
    """Trượt cửa sổ 640x640 trên khung hình lớn, quy đổi tọa độ và khử trùng lặp."""
    cfg = config if config is not None else AutoInitConfig()
    frame_h, frame_w = frame.shape[:2]
    windows = generate_sliding_windows(
        frame_w,
        frame_h,
        window_size=cfg.window_size,
        overlap=cfg.overlap,
    )

    raw_detections: list[Detection] = []
    border_flags: list[bool] = []
    edge_margin = 2.0

    for wx1, wy1, wx2, wy2 in windows:
        tile = frame[wy1:wy2, wx1:wx2]
        tile_h, tile_w = tile.shape[:2]
        tile_dets = detector.detect(tile)
        for det in tile_dets:
            touches_internal_edge = (
                (wx1 > 0 and det.x1 <= edge_margin)
                or (wy1 > 0 and det.y1 <= edge_margin)
                or (wx2 < frame_w and det.x2 >= tile_w - edge_margin)
                or (wy2 < frame_h and det.y2 >= tile_h - edge_margin)
            )
            shifted = Detection(
                cls_name=det.cls_name,
                x1=det.x1 + wx1,
                y1=det.y1 + wy1,
                x2=det.x2 + wx1,
                y2=det.y2 + wy1,
                conf=det.conf,
            )
            raw_detections.append(shifted)
            border_flags.append(touches_internal_edge)

    return deduplicate_detections(
        raw_detections,
        iou_threshold=cfg.nms_iou,
        merge_dist_ratio=cfg.merge_dist_ratio,
        border_flags=border_flags,
    )


def _polygon_area(pts: np.ndarray) -> float:
    """Tính diện tích đa giác theo công thức Shoelace."""
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _is_strictly_convex_quad(pts: np.ndarray, eps: float = 1e-3) -> bool:
    """Kiểm tra 4 đỉnh liên tiếp tạo thành tứ giác lồi nghiêm ngặt (không thẳng hàng/tự cắt)."""
    if pts.shape != (4, 2):
        return False
    crosses: list[float] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cross = float(v1[0] * v2[1] - v1[1] * v2[0])
        if abs(cross) <= eps:
            return False
        crosses.append(cross)
    return all(c > 0.0 for c in crosses) or all(c < 0.0 for c in crosses)


def _match_ordered_indices(
    ordered_pts: np.ndarray,
    points: Sequence[tuple[float, float]],
) -> list[int] | None:
    """Ánh xạ song ánh từng điểm đầu vào về chỉ số tương ứng trên ordered_pts [TL, TR, BR, BL]."""
    used: set[int] = set()
    indices: list[int] = []
    for px, py in points:
        best_idx = -1
        best_dist = float("inf")
        for idx in range(4):
            if idx in used:
                continue
            d = math.hypot(float(ordered_pts[idx][0]) - px, float(ordered_pts[idx][1]) - py)
            if d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx < 0 or best_dist > 1e-2:
            return None
        used.add(best_idx)
        indices.append(best_idx)
    return indices


def infer_board_orientation(
    ordered_corners: np.ndarray,
    red_indices: set[int],
) -> tuple[str, bool] | None:
    """Suy luận (orientation, red_at_bottom) từ vị trí cặp Xe Đỏ trên [TL(0), TR(1), BR(2), BL(3)].

    Trả về None nếu 2 Xe Đỏ nằm chéo đường chéo (không hợp lệ về mặt cờ tướng).
    """
    if red_indices == {2, 3}:
        # Cạnh dưới (BL, BR) -> ánh xạ tới hàng 9 (Đỏ ở dưới)
        return ("0", True)
    if red_indices == {0, 1}:
        # Cạnh trên (TL, TR) -> ánh xạ tới hàng 0 (Đỏ ở trên)
        return ("0", False)
    if red_indices == {1, 2}:
        # Cạnh phải (TR, BR) -> xoay 90_cw đưa cạnh phải xuống hàng 9 (Đỏ ở dưới)
        return ("90_cw", True)
    if red_indices == {0, 3}:
        # Cạnh trái (TL, BL) -> xoay 90_ccw đưa cạnh trái xuống hàng 9 (Đỏ ở dưới)
        return ("90_ccw", True)
    return None


def compute_board_roi(
    chariots: Sequence[Detection],
    frame_w: int,
    frame_h: int,
    *,
    padding_ratio: float = 0.07,
    min_padding_px: int = 40,
    roi_mode: str = "square-crop",
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Tính vùng cắt ROI và phần viền đệm (nếu có) bao quanh 4 quân Xe.

    Các chế độ chuẩn hóa vùng ROI (``roi_mode``):
    - ``"square-crop"`` (mặc định): Mở rộng vùng cắt thành hình vuông 1:1 bằng pixel thật
      từ khung hình gốc (giữ tâm gần bàn cờ và dịch vào trong biên ảnh). Chỉ đệm thêm
      viền xám cho phần dư bất khả kháng khi cạnh vuông vượt quá kích thước khung hình gốc.
    - ``"letterbox"``: Cắt sát quanh 4 quân Xe + lề rồi đệm viền xám (114, 114, 114) đều
      hai bên cạnh ngắn để đạt đúng tỷ lệ 1:1 cho đầu vào YOLO.
    - ``"tight"``: Cắt sát hình chữ nhật không đệm viền (hành vi cũ).

    Returns:
        Bộ ``(roi, roi_padding)`` gồm:
        - ``roi = (x1, y1, x2, y2)`` trên khung hình gốc.
        - ``roi_padding = (pad_top, pad_bottom, pad_left, pad_right)`` tính theo pixel.
    """
    if roi_mode not in ROI_MODES:
        raise ValueError(f"roi_mode không hợp lệ: '{roi_mode}'. Chỉ hỗ trợ {ROI_MODES}.")

    min_x = min(d.x1 for d in chariots)
    min_y = min(d.y1 for d in chariots)
    max_x = max(d.x2 for d in chariots)
    max_y = max(d.y2 for d in chariots)

    span_w = max(1.0, max_x - min_x)
    span_h = max(1.0, max_y - min_y)

    pad_x = max(min_padding_px, int(round(span_w * padding_ratio)))
    pad_y = max(min_padding_px, int(round(span_h * padding_ratio)))

    tx1 = max(0, int(math.floor(min_x)) - pad_x)
    ty1 = max(0, int(math.floor(min_y)) - pad_y)
    tx2 = min(frame_w, int(math.ceil(max_x)) + pad_x)
    ty2 = min(frame_h, int(math.ceil(max_y)) + pad_y)

    tw = max(1, tx2 - tx1)
    th = max(1, ty2 - ty1)
    side = max(tw, th)

    if roi_mode == "tight":
        return (tx1, ty1, tx2, ty2), (0, 0, 0, 0)

    if roi_mode == "letterbox":
        diff_w = side - tw
        pad_left = diff_w // 2
        pad_right = diff_w - pad_left
        diff_h = side - th
        pad_top = diff_h // 2
        pad_bottom = diff_h - pad_top
        return (tx1, ty1, tx2, ty2), (pad_top, pad_bottom, pad_left, pad_right)

    # roi_mode == "square-crop"
    crop_w = min(side, frame_w)
    crop_h = min(side, frame_h)
    cx = 0.5 * (tx1 + tx2)
    cy = 0.5 * (ty1 + ty2)

    sx1 = max(0, min(int(round(cx - crop_w / 2.0)), frame_w - crop_w))
    sy1 = max(0, min(int(round(cy - crop_h / 2.0)), frame_h - crop_h))
    sx2 = sx1 + crop_w
    sy2 = sy1 + crop_h

    diff_w = side - crop_w
    pad_left = diff_w // 2
    pad_right = diff_w - pad_left
    diff_h = side - crop_h
    pad_top = diff_h // 2
    pad_bottom = diff_h - pad_top

    return (sx1, sy1, sx2, sy2), (pad_top, pad_bottom, pad_left, pad_right)


def apply_roi_transform(
    frame: np.ndarray,
    roi: tuple[int, int, int, int] | None,
    roi_padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    *,
    pad_value: tuple[int, int, int] = LETTERBOX_PAD_COLOR,
) -> np.ndarray:
    """Cắt khung hình theo ROI và đệm viền (letterbox) nếu roi_padding > 0."""
    out = frame
    if roi is not None:
        x1, y1, x2, y2 = roi
        out = frame[y1:y2, x1:x2]

    pad_top, pad_bottom, pad_left, pad_right = roi_padding
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        out = cv2.copyMakeBorder(
            out,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=pad_value,
        )
    return out


def validate_and_extract_board(
    detections: Sequence[Detection],
    frame_shape: tuple[int, ...],
    config: AutoInitConfig | None = None,
    *,
    anchor_x: float = DEFAULT_ANCHOR_X_RATIO,
    anchor_y: float = DEFAULT_ANCHOR_Y_RATIO,
) -> tuple[ValidationResult, AutoInitResult | None]:
    """Kiểm tra điều kiện đúng 2 Xe đỏ + 2 Xe đen và suy luận ROI, 4 góc, chiều bàn cờ."""
    cfg = config if config is not None else AutoInitConfig()
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])

    red_chariots = [d for d in detections if d.cls_name == RED_CHARIOT_CLASS]
    black_chariots = [d for d in detections if d.cls_name == BLACK_CHARIOT_CLASS]

    n_red = len(red_chariots)
    n_black = len(black_chariots)

    if n_red != 2 or n_black != 2:
        if n_red > 2 or n_black > 2:
            reason = (
                f"Phát hiện dư quân Xe (cần đúng 2 Đỏ + 2 Đen): "
                f"{n_red}/2 {RED_CHARIOT_CLASS}, {n_black}/2 {BLACK_CHARIOT_CLASS}."
            )
        else:
            reason = (
                f"Chưa đủ 4 quân Xe (cần đúng 2 Đỏ + 2 Đen): "
                f"{n_red}/2 {RED_CHARIOT_CLASS}, {n_black}/2 {BLACK_CHARIOT_CLASS}."
            )
        return (
            ValidationResult(
                is_valid=False,
                reason=reason,
                red_chariots=red_chariots,
                black_chariots=black_chariots,
            ),
            None,
        )

    all_chariots = red_chariots + black_chariots
    centers = [_det_center(d, anchor_x=anchor_x, anchor_y=anchor_y) for d in all_chariots]
    ordered = order_points(centers)

    matched_indices = _match_ordered_indices(ordered, centers)
    if matched_indices is None:
        return (
            ValidationResult(
                is_valid=False,
                reason="4 tâm quân Xe bị suy biến hoặc trùng góc khi sắp xếp tứ giác.",
                red_chariots=red_chariots,
                black_chariots=black_chariots,
            ),
            None,
        )

    if not _is_strictly_convex_quad(ordered):
        return (
            ValidationResult(
                is_valid=False,
                reason="4 quân Xe không tạo thành tứ giác lồi hợp lệ (thẳng hàng hoặc lõm).",
                red_chariots=red_chariots,
                black_chariots=black_chariots,
            ),
            None,
        )

    area = _polygon_area(ordered)
    if area < cfg.min_area_px:
        return (
            ValidationResult(
                is_valid=False,
                reason=(
                    f"Diện tích tứ giác bàn cờ quá nhỏ ({area:.0f} px² < {cfg.min_area_px:.0f} px²)."
                ),
                red_chariots=red_chariots,
                black_chariots=black_chariots,
            ),
            None,
        )

    red_indices = {matched_indices[0], matched_indices[1]}
    inferred = infer_board_orientation(ordered, red_indices)
    if inferred is None:
        return (
            ValidationResult(
                is_valid=False,
                reason="Hình học bất thường: 2 Xe cùng màu nằm chéo góc thay vì cùng một cạnh đáy.",
                red_chariots=red_chariots,
                black_chariots=black_chariots,
            ),
            None,
        )

    orientation, red_at_bottom = inferred
    roi, roi_padding = compute_board_roi(
        all_chariots,
        frame_w,
        frame_h,
        padding_ratio=cfg.roi_padding_ratio,
        min_padding_px=cfg.roi_min_padding_px,
        roi_mode=cfg.roi_mode,
    )
    roi_x1, roi_y1, _, _ = roi
    pad_top, _, pad_left, _ = roi_padding
    frame_corners = [[float(pt[0]), float(pt[1])] for pt in ordered]
    roi_corners = [
        [float(pt[0]) - roi_x1 + pad_left, float(pt[1]) - roi_y1 + pad_top]
        for pt in ordered
    ]

    return (
        ValidationResult(
            is_valid=True,
            reason="Hợp lệ: phát hiện đủ 2 Xe đỏ + 2 Xe đen tạo tứ giác bàn cờ chuẩn.",
            red_chariots=red_chariots,
            black_chariots=black_chariots,
        ),
        AutoInitResult(
            roi=roi,
            roi_corners=roi_corners,
            frame_corners=frame_corners,
            orientation=orientation,
            red_at_bottom=red_at_bottom,
            roi_padding=roi_padding,
            roi_mode=cfg.roi_mode,
            chariots=all_chariots,
        ),
    )


def draw_calibration_overlay(
    frame: np.ndarray,
    validation: ValidationResult,
    *,
    attempt: int,
    max_attempts: int | None = None,
    elapsed_seconds: float = 0.0,
) -> np.ndarray:
    """Vẽ khung trạng thái tự động canh chỉnh lên ảnh phục vụ hiển thị GUI."""
    vis = frame.copy()

    for det in validation.red_chariots:
        cv2.rectangle(
            vis,
            (int(det.x1), int(det.y1)),
            (int(det.x2), int(det.y2)),
            (0, 0, 255),
            2,
        )
        cv2.putText(
            vis,
            f"Red-X {det.conf:.2f}",
            (int(det.x1), max(20, int(det.y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )

    for det in validation.black_chariots:
        cv2.rectangle(
            vis,
            (int(det.x1), int(det.y1)),
            (int(det.x2), int(det.y2)),
            (255, 180, 0),
            2,
        )
        cv2.putText(
            vis,
            f"Black-X {det.conf:.2f}",
            (int(det.x1), max(20, int(det.y1) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 180, 0),
            2,
        )

    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 72), (20, 20, 20), -1)
    attempt_str = f"{attempt}/{max_attempts}" if max_attempts is not None else str(attempt)
    status_color = (0, 255, 0) if validation.is_valid else (0, 180, 255)
    header = (
        f"AUTO-CALIBRATION | Lan thu: {attempt_str} | "
        f"Red-Chariot: {len(validation.red_chariots)}/2 | "
        f"Black-Chariot: {len(validation.black_chariots)}/2 | {elapsed_seconds:.1f}s"
    )
    cv2.putText(
        vis,
        header,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        2,
    )
    ascii_reason = (
        "OK - Da khoa khung ban co!"
        if validation.is_valid
        else "Chua dat dieu kien - Dang thu lai... (Xem chi tiet o console | Nhan 'q' de thoat)"
    )
    cv2.putText(
        vis,
        ascii_reason,
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
    )

    # Thu nhỏ cửa sổ hiển thị nếu khung hình gốc quá lớn để vừa màn hình
    max_preview_w = 1280
    if w > max_preview_w:
        scale = max_preview_w / w
        vis = cv2.resize(vis, (max_preview_w, max(1, int(round(h * scale)))))
    return vis


def drain_stream_buffer(
    cap: Any,
    *,
    max_grabs: int = 8,
    wait_seconds: float = 0.0,
    no_gui: bool = False,
) -> bool:
    """Xả các khung hình cũ tồn đọng trong buffer stream trực tiếp để lấy frame mới nhất.

    Returns:
        True nếu người dùng nhấn phím 'q' để hủy trong chế độ GUI, ngược lại False.
    """
    has_grab = callable(getattr(cap, "grab", None))
    deadline = time.perf_counter() + max(0.0, wait_seconds)
    grabs_done = 0

    while True:
        if not no_gui:
            if (cv2.waitKey(10) & 0xFF) == ord("q"):
                return True

        if has_grab and grabs_done < max_grabs:
            t_grab = time.perf_counter()
            ok = cap.grab()
            grab_dt = time.perf_counter() - t_grab
            grabs_done += 1
            # Nếu grab() mất >= 15ms nghĩa là buffer đã cạn và vừa nhận frame mới từ mạng
            if not ok or grab_dt >= 0.015:
                if time.perf_counter() >= deadline:
                    break
                if no_gui:
                    remaining = deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(min(0.02, remaining))
                continue
        else:
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                break
            if no_gui:
                time.sleep(min(0.02, remaining))

        if time.perf_counter() >= deadline and (not has_grab or grabs_done >= max_grabs):
            break

    return False


def run_auto_calibration_loop(
    cap: Any,
    detector: PieceDetector,
    config: AutoInitConfig | None = None,
    *,
    is_live_stream: bool = False,
    anchor_x: float = DEFAULT_ANCHOR_X_RATIO,
    anchor_y: float = DEFAULT_ANCHOR_Y_RATIO,
    no_gui: bool = False,
) -> tuple[AutoInitResult, np.ndarray]:
    """Lặp đọc khung hình từ stream/video và tự động canh khung bằng 4 quân Xe."""
    cfg = config if config is not None else AutoInitConfig()
    start_time = time.perf_counter()
    attempt = 0
    last_reason = "Không đọc được khung hình nào từ nguồn đầu vào."

    print(
        f"[AUTO-INIT] Bắt đầu tự động canh khung bàn cờ bằng 4 quân Xe "
        f"(window={cfg.window_size}, overlap={cfg.overlap:.0%}, live_stream={is_live_stream})..."
    )

    try:
        while True:
            elapsed = time.perf_counter() - start_time
            if cfg.max_attempts is not None and attempt >= cfg.max_attempts:
                raise RuntimeError(
                    f"Auto-Calibration thất bại sau {attempt} lần thử. "
                    f"Nguyên nhân gần nhất: {last_reason}"
                )
            if cfg.timeout_seconds is not None and elapsed >= cfg.timeout_seconds:
                raise TimeoutError(
                    f"Auto-Calibration quá thời gian ({cfg.timeout_seconds:.1f}s) "
                    f"sau {attempt} lần thử. Nguyên nhân gần nhất: {last_reason}"
                )

            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError(
                    f"Hết khung hình hoặc mất kết nối nguồn trước khi canh khung thành công "
                    f"(sau {attempt} lần thử). Nguyên nhân gần nhất: {last_reason}"
                )

            attempt += 1
            detections = detect_with_sliding_window(frame, detector, cfg)
            validation, init_result = validate_and_extract_board(
                detections,
                frame.shape,
                cfg,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
            )
            elapsed = time.perf_counter() - start_time

            if not no_gui:
                overlay = draw_calibration_overlay(
                    frame,
                    validation,
                    attempt=attempt,
                    max_attempts=cfg.max_attempts,
                    elapsed_seconds=elapsed,
                )
                cv2.imshow(CALIBRATION_WINDOW_NAME, overlay)

            if validation.is_valid and init_result is not None:
                init_result.attempts = attempt
                init_result.elapsed_seconds = elapsed
                roi_w, roi_h = init_result.roi_size
                pad_info = (
                    f", pad={init_result.roi_padding}"
                    if any(init_result.roi_padding)
                    else ""
                )
                print(
                    f"[AUTO-INIT] Thành công ở lần thử #{attempt} ({elapsed:.2f}s)! "
                    f"ROI={init_result.roi} ({roi_w}x{roi_h}, mode='{init_result.roi_mode}'{pad_info}), "
                    f"orientation='{init_result.orientation}', "
                    f"red_at_bottom={init_result.red_at_bottom}."
                )
                return init_result, frame

            last_reason = validation.reason
            print(f"[AUTO-INIT] Lần thử #{attempt} chưa đạt: {last_reason}")

            if is_live_stream:
                user_quit = drain_stream_buffer(
                    cap,
                    max_grabs=cfg.drain_buffer_frames,
                    wait_seconds=cfg.retry_interval,
                    no_gui=no_gui,
                )
                if user_quit:
                    raise KeyboardInterrupt("Người dùng đã hủy Auto-Calibration (phím 'q').")
            elif not no_gui:
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    raise KeyboardInterrupt("Người dùng đã hủy Auto-Calibration (phím 'q').")
    finally:
        if not no_gui:
            try:
                cv2.destroyWindow(CALIBRATION_WINDOW_NAME)
            except cv2.error:
                pass
