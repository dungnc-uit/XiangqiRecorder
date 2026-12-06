"""Bộ nhận diện quân cờ RIC-CNN chạy bằng ONNX Runtime INT8 (tối ưu cho Raspberry Pi 5)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.constants import DEFAULT_CONF_THRESHOLD, RIC_LABEL_TO_STANDARD
from xiangqi_recorder.recognition.base import Detection
from xiangqi_recorder.recognition.proposals import HoughCircleProposal, ProposalStrategy

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RIC_CNN_INPUT_SIZE = 32


def preprocess_ric_cnn_crop(
    cropped_rgb: np.ndarray,
    size: int = RIC_CNN_INPUT_SIZE,
) -> np.ndarray:
    """Tiền xử lý ảnh cắt quân cờ RGB về tensor NCHW ``float32`` kích thước ``(1, 3, 32, 32)``."""
    resized = cv2.resize(cropped_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    """Tính phân phối xác suất softmax ổn định số học bằng NumPy."""
    flat = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = flat - float(np.max(flat))
    exp_vals = np.exp(shifted)
    total = float(np.sum(exp_vals))
    if total <= 0.0:
        return np.zeros_like(flat)
    return exp_vals / total


class RicCnnOnnxPieceDetector:
    """Bộ nhận diện quân cờ hai bước: đề xuất vùng ứng viên + phân loại bằng RIC-CNN ONNX.

    Hoạt động hoàn toàn bằng ``onnxruntime`` + ``numpy`` + ``opencv`` (không cần PyTorch),
    phù hợp chạy trên Raspberry Pi 5 (4 nhân ARM Cortex-A76) hoặc CPU phổ thông.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        proposal_strategy: ProposalStrategy | None = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        crop_box_size: int = 56,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        providers: Sequence[str] | None = None,
        session: Any | None = None,
        board_polygon: np.ndarray | None = None,
    ) -> None:
        if intra_op_num_threads < 1 or inter_op_num_threads < 1:
            raise ValueError("intra_op_num_threads và inter_op_num_threads phải >= 1.")

        self.proposal_strategy: ProposalStrategy = (
            proposal_strategy or HoughCircleProposal()
        )
        self.conf_threshold = float(conf_threshold)
        self.crop_box_size = int(crop_box_size)
        self.board_polygon = board_polygon
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.inter_op_num_threads = int(inter_op_num_threads)
        self.model_path: Path | None = Path(model_path) if model_path is not None else None

        if session is not None:
            self.session = session
        else:
            if model_path is None:
                raise ValueError("Cần truyền 'model_path' (.onnx) hoặc đối tượng 'session'.")
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy trọng số RIC-CNN ONNX tại '{path}'"
                )
            self.model_path = path

            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise ImportError(
                    "Không tìm thấy thư viện 'onnxruntime'. "
                    "Hãy cài đặt bằng: pip install onnxruntime (hoặc pip install -e '.[pi5]')."
                ) from exc

            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = self.intra_op_num_threads
            sess_options.inter_op_num_threads = self.inter_op_num_threads
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )

            active_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(
                str(path),
                sess_options=sess_options,
                providers=active_providers,
            )

        self._input_name: str = self.session.get_inputs()[0].name
        self._output_name: str = self.session.get_outputs()[0].name

    @property
    def name(self) -> str:
        return "RIC-CNN-ONNX"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Tìm vùng ứng viên, cắt ảnh quân cờ và phân loại bằng RIC-CNN ONNX."""
        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_h, img_w = img_rgb.shape[:2]

        candidates = self.proposal_strategy(img_gray, self.board_polygon)
        half_box = self.crop_box_size // 2
        detections: list[Detection] = []

        for cand in candidates:
            x, y = int(cand["x"]), int(cand["y"])
            start_y = max(0, y - half_box)
            end_y = min(img_h, y + half_box)
            start_x = max(0, x - half_box)
            end_x = min(img_w, x + half_box)

            cropped_img = img_rgb[start_y:end_y, start_x:end_x]
            if (
                cropped_img.size == 0
                or cropped_img.shape[0] < 2
                or cropped_img.shape[1] < 2
            ):
                continue

            input_tensor = preprocess_ric_cnn_crop(cropped_img)
            outputs = self.session.run(
                [self._output_name],
                {self._input_name: input_tensor},
            )
            probs = softmax_1d(outputs[0])
            pred_idx = int(np.argmax(probs))
            conf_score = float(probs[pred_idx])

            if conf_score < self.conf_threshold:
                continue
            if pred_idx >= len(RIC_LABEL_TO_STANDARD):
                continue

            cls_name = RIC_LABEL_TO_STANDARD[pred_idx]
            x1, y1 = float(x - half_box), float(y - half_box)
            x2, y2 = float(x + half_box), float(y + half_box)
            detections.append(Detection(cls_name, x1, y1, x2, y2, conf_score))

        return detections

    def close(self) -> None:
        """Giải phóng tham chiếu phiên ONNX Runtime."""
        self.session = None
