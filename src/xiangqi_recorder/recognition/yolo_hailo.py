"""Bộ nhận diện quân cờ YOLO chạy trên phần cứng tăng tốc Hailo-8L (.hef)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.constants import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_NMS_IOU_THRESHOLD,
    IGNORE_CLASSES,
    YOLO_CLASS_NAMES,
)
from xiangqi_recorder.recognition.base import Detection


def load_yolo_class_names(classes_path: str | Path | None = None) -> tuple[str, ...]:
    """Đọc danh sách tên lớp YOLO theo chỉ số từ file text hoặc dùng bảng 16 lớp mặc định."""
    if classes_path is None:
        return YOLO_CLASS_NAMES

    path = Path(classes_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file danh sách lớp YOLO tại '{path}'")

    names = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not names:
        raise ValueError(f"File danh sách lớp YOLO bị rỗng: '{path}'")
    return names


def letterbox(
    img: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Thu phóng ảnh giữ tỷ lệ và đệm viền (chuẩn Ultralytics) về kích thước ``(H, W)``."""
    h, w = img.shape[:2]
    target_h, target_w = int(new_shape[0]), int(new_shape[1])
    if h <= 0 or w <= 0 or target_h <= 0 or target_w <= 0:
        raise ValueError(
            f"Kích thước ảnh/đầu vào không hợp lệ: img=({h}, {w}), target=({target_h}, {target_w})"
        )

    ratio = min(target_h / h, target_w / w)
    new_w = int(round(w * ratio))
    new_h = int(round(h * ratio))
    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0

    if (w, h) != (new_w, new_h):
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return padded, float(ratio), (left, top)


def _compute_iou(box_a: Detection, box_b: Detection) -> float:
    """Tính chỉ số IoU giữa 2 bounding box."""
    ix1 = max(box_a.x1, box_b.x1)
    iy1 = max(box_a.y1, box_b.y1)
    ix2 = min(box_a.x2, box_b.x2)
    iy2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a.x2 - box_a.x1) * max(0.0, box_a.y2 - box_a.y1)
    area_b = max(0.0, box_b.x2 - box_b.x1) * max(0.0, box_b.y2 - box_b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def class_agnostic_nms(
    detections: Sequence[Detection],
    iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
) -> list[Detection]:
    """Lọc trùng lặp không phân biệt lớp (cần thiết vì NMS trong HEF chỉ chạy theo từng lớp)."""
    if len(detections) <= 1:
        return list(detections)

    ordered = sorted(detections, key=lambda det: det.conf, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        if all(_compute_iou(candidate, prev) <= iou_threshold for prev in kept):
            kept.append(candidate)
    return kept


def _extract_per_class_outputs(raw_output: Any) -> Sequence[Any]:
    """Chuẩn hóa đầu ra HAILO_NMS_BY_CLASS về danh sách/mảng theo từng lớp."""
    if raw_output is None:
        return ()

    if isinstance(raw_output, np.ndarray):
        if raw_output.ndim == 4 and raw_output.shape[0] == 1:
            return raw_output[0]
        return raw_output

    if isinstance(raw_output, (list, tuple)):
        if len(raw_output) == 1 and isinstance(raw_output[0], (list, tuple, np.ndarray)):
            inner = raw_output[0]
            if isinstance(inner, np.ndarray):
                if inner.ndim >= 2:
                    return inner
            else:
                return inner
        return raw_output

    return ()


def _iter_class_boxes(cls_dets: Any) -> list[tuple[float, float, float, float, float]]:
    """Trích xuất các bộ ``(ymin, xmin, ymax, xmax, conf)`` từ mảng detection của 1 lớp."""
    if cls_dets is None:
        return []

    arr = np.asarray(cls_dets, dtype=np.float32)
    if arr.size == 0:
        return []

    if arr.ndim == 1:
        if arr.shape[0] < 5:
            return []
        rows = arr[:5].reshape(1, 5)
    elif arr.ndim == 2:
        if arr.shape[1] == 5:
            rows = arr
        elif arr.shape[0] == 5:
            # Một số phiên bản HailoRT trả tensor (num_classes, 5, max_dets)
            rows = arr.T
        else:
            return []
    else:
        return []

    return [
        (float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]))
        for row in rows
    ]


def parse_hailo_nms_output(
    raw_output: Any,
    orig_shape: tuple[int, int],
    input_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    *,
    class_names: Sequence[str] = YOLO_CLASS_NAMES,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    ignore_classes: AbstractSet[str] = IGNORE_CLASSES,
    iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
) -> list[Detection]:
    """Giải mã đầu ra ``HAILO_NMS_BY_CLASS``, quy đổi ngược letterbox và chạy NMS không phân biệt lớp."""
    orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
    input_h, input_w = int(input_shape[0]), int(input_shape[1])
    pad_w, pad_h = pad

    per_class = _extract_per_class_outputs(raw_output)
    detections: list[Detection] = []

    for cls_id, cls_dets in enumerate(per_class):
        if cls_id >= len(class_names):
            continue
        cls_name = class_names[cls_id]
        if cls_name in ignore_classes:
            continue

        for ymin, xmin, ymax, xmax, conf in _iter_class_boxes(cls_dets):
            if conf < conf_threshold:
                continue

            x1 = (xmin * input_w - pad_w) / ratio
            y1 = (ymin * input_h - pad_h) / ratio
            x2 = (xmax * input_w - pad_w) / ratio
            y2 = (ymax * input_h - pad_h) / ratio

            x1 = max(0.0, min(float(orig_w), x1))
            y1 = max(0.0, min(float(orig_h), y1))
            x2 = max(0.0, min(float(orig_w), x2))
            y2 = max(0.0, min(float(orig_h), y2))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(Detection(cls_name, x1, y1, x2, y2, conf))

    return class_agnostic_nms(detections, iou_threshold=iou_threshold)


class HailoYoloPieceDetector:
    """Bộ nhận diện quân cờ YOLO chạy trên NPU Hailo-8L thông qua HailoRT (``hailo_platform``).

    Giữ phiên ``VDevice`` / ``InferVStreams`` / ``network_group.activate()`` mở xuyên suốt
    vòng đời đối tượng để đạt tốc độ cao nhất. Hãy gọi :meth:`close` hoặc dùng ``with`` khi kết thúc.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
        class_names: Sequence[str] | None = None,
        classes_path: str | Path | None = None,
        ignore_classes: AbstractSet[str] = IGNORE_CLASSES,
        infer_fn: Callable[[np.ndarray], Any] | None = None,
        input_shape: tuple[int, int] = (640, 640),
        warmup: bool = True,
    ) -> None:
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.class_names: tuple[str, ...] = (
            tuple(class_names)
            if class_names is not None
            else load_yolo_class_names(classes_path)
        )
        self.ignore_classes = frozenset(ignore_classes)
        self._lock = threading.Lock()
        self._exit_stack = contextlib.ExitStack()
        self._closed = False
        self.model_path: Path | None = Path(model_path) if model_path is not None else None

        if infer_fn is not None:
            self._input_h = int(input_shape[0])
            self._input_w = int(input_shape[1])
            self._infer_fn = infer_fn
            return

        if model_path is None:
            raise ValueError("Cần truyền 'model_path' (.hef) hoặc hàm 'infer_fn' để khởi tạo Hailo YOLO.")

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file mô hình Hailo HEF tại '{path}'")
        self.model_path = path

        try:
            from hailo_platform import (
                HEF,
                ConfigureParams,
                FormatType,
                HailoStreamInterface,
                InferVStreams,
                InputVStreamParams,
                OutputVStreamParams,
                VDevice,
            )
        except ImportError as exc:
            raise ImportError(
                "Không tìm thấy thư viện 'hailo_platform' (HailoRT). "
                "Backend 'yolo-hailo' yêu cầu chạy trên Raspberry Pi 5 có Hailo-8L "
                "và đã cài gói hệ thống 'python3-hailort' (tạo venv với --system-site-packages)."
            ) from exc

        try:
            hef = HEF(str(path))
            input_info = hef.get_input_vstream_infos()[0]
            output_info = hef.get_output_vstream_infos()[0]
            input_name = input_info.name
            output_name = output_info.name
            self._input_h = int(input_info.shape[0])
            self._input_w = int(input_info.shape[1])

            vdevice = self._exit_stack.enter_context(VDevice())
            configure_params = ConfigureParams.create_from_hef(
                hef=hef,
                interface=HailoStreamInterface.PCIe,
            )
            network_group = vdevice.configure(hef, configure_params)[0]
            network_group_params = network_group.create_params()

            input_vstreams_params = InputVStreamParams.make(
                network_group,
                format_type=FormatType.UINT8,
            )
            output_vstreams_params = OutputVStreamParams.make(
                network_group,
                format_type=FormatType.FLOAT32,
            )

            infer_pipeline = self._exit_stack.enter_context(
                InferVStreams(
                    network_group,
                    input_vstreams_params,
                    output_vstreams_params,
                )
            )
            self._exit_stack.enter_context(network_group.activate(network_group_params))

            def _run_infer(input_tensor: np.ndarray) -> Any:
                return infer_pipeline.infer({input_name: input_tensor})[output_name]

            self._infer_fn = _run_infer

            if warmup:
                dummy = np.zeros((1, self._input_h, self._input_w, 3), dtype=np.uint8)
                self._infer_fn(dummy)
        except Exception:
            self._exit_stack.close()
            self._closed = True
            raise

    @property
    def name(self) -> str:
        return "YOLO-Hailo"

    @property
    def input_shape(self) -> tuple[int, int]:
        return (self._input_h, self._input_w)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Nhận diện tất cả quân cờ hợp lệ trên một khung hình BGR bằng Hailo-8L."""
        if self._closed:
            raise RuntimeError("HailoYoloPieceDetector đã đóng, không thể gọi detect().")

        orig_h, orig_w = frame.shape[:2]
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        padded, ratio, pad = letterbox(
            img_rgb,
            new_shape=(self._input_h, self._input_w),
        )
        input_tensor = np.ascontiguousarray(padded[np.newaxis, ...], dtype=np.uint8)

        with self._lock:
            raw_output = self._infer_fn(input_tensor)

        return parse_hailo_nms_output(
            raw_output,
            orig_shape=(orig_h, orig_w),
            input_shape=(self._input_h, self._input_w),
            ratio=ratio,
            pad=pad,
            class_names=self.class_names,
            conf_threshold=self.conf_threshold,
            ignore_classes=self.ignore_classes,
            iou_threshold=self.iou_threshold,
        )

    def close(self) -> None:
        """Giải phóng thiết bị Hailo PCIe (``VDevice`` và ``InferVStreams``)."""
        if not self._closed:
            self._closed = True
            self._exit_stack.close()

    def __enter__(self) -> HailoYoloPieceDetector:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
