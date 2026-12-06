"""Lõi nhận diện quân cờ (YOLO, RIC-CNN và bộ đề xuất vùng quân cờ)."""

from __future__ import annotations

from pathlib import Path

from xiangqi_recorder.config import AppConfig, RicCnnConfig, YoloConfig
from xiangqi_recorder.constants import (
    DEFAULT_HAILO_YOLO_MODEL,
    DEFAULT_ONNX_RIC_CNN_MODEL,
)
from xiangqi_recorder.recognition.base import Detection, PieceDetector
from xiangqi_recorder.recognition.proposals import (
    EllipseProposal,
    HoughCircleProposal,
    ProposalStrategy,
    find_circles,
    find_ellipses,
)

SUPPORTED_BACKENDS: tuple[str, ...] = (
    "yolo",
    "yolo_hailo",
    "ric_cnn_hough",
    "ric_cnn_ellipse",
    "ric_cnn_onnx_hough",
    "ric_cnn_onnx_ellipse",
)

YOLO_BACKENDS: frozenset[str] = frozenset({"yolo", "yolo_hailo"})
ONNX_RIC_CNN_BACKENDS: frozenset[str] = frozenset(
    {"ric_cnn_onnx_hough", "ric_cnn_onnx_ellipse"}
)


def normalize_backend_name(backend: str) -> str:
    """Chuẩn hóa tên backend (hỗ trợ cả dấu '-' từ CLI và '_' từ YAML)."""
    normalized = backend.strip().lower().replace("-", "_")
    if normalized not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Backend không hợp lệ: '{backend}'. "
            "Chỉ hỗ trợ: yolo, yolo-hailo, ric-cnn-hough, ric-cnn-ellipse, "
            "ric-cnn-onnx-hough, ric-cnn-onnx-ellipse."
        )
    return normalized


def is_yolo_backend(backend: str) -> bool:
    """Kiểm tra backend thuộc nhóm YOLO (Ultralytics .pt hoặc Hailo-8L .hef)."""
    return normalize_backend_name(backend) in YOLO_BACKENDS


def create_detector(config: AppConfig) -> PieceDetector:
    """Khởi tạo bộ nhận diện quân cờ tương ứng với cấu hình hiện tại.

    Hỗ trợ đồng thời:
    - Chọn tường minh backend: ``yolo-hailo``, ``ric-cnn-onnx-hough``, ``ric-cnn-onnx-ellipse``.
    - Tự nhận diện theo đuôi file: ``.hef`` với ``yolo``, hoặc ``.onnx`` với ``ric-cnn-*``.
    """
    backend = normalize_backend_name(config.backend)

    if backend in YOLO_BACKENDS:
        model_path = config.yolo.model_path
        use_hailo = (
            backend == "yolo_hailo"
            or Path(model_path).suffix.lower() == ".hef"
        )
        if use_hailo:
            if backend == "yolo_hailo" and model_path == YoloConfig.model_path:
                model_path = DEFAULT_HAILO_YOLO_MODEL

            from xiangqi_recorder.recognition.yolo_hailo import HailoYoloPieceDetector

            return HailoYoloPieceDetector(
                model_path=model_path,
                conf_threshold=config.yolo.conf_threshold,
                iou_threshold=config.yolo.iou_threshold,
                classes_path=config.yolo.classes_path,
            )

        from xiangqi_recorder.recognition.yolo import YoloPieceDetector

        return YoloPieceDetector(
            model_path=model_path,
            conf_threshold=config.yolo.conf_threshold,
            imgsz=config.yolo.imgsz,
        )

    if "hough" in backend:
        proposal: ProposalStrategy = HoughCircleProposal(config.ric_cnn.hough)
    else:
        proposal = EllipseProposal(config.ric_cnn.ellipse)

    ric_model_path = config.ric_cnn.model_path
    use_onnx = (
        backend in ONNX_RIC_CNN_BACKENDS
        or Path(ric_model_path).suffix.lower() == ".onnx"
    )
    if use_onnx:
        if backend in ONNX_RIC_CNN_BACKENDS and ric_model_path == RicCnnConfig.model_path:
            ric_model_path = DEFAULT_ONNX_RIC_CNN_MODEL

        from xiangqi_recorder.recognition.ric_cnn_onnx import RicCnnOnnxPieceDetector

        return RicCnnOnnxPieceDetector(
            model_path=ric_model_path,
            proposal_strategy=proposal,
            conf_threshold=config.ric_cnn.conf_threshold,
            crop_box_size=config.ric_cnn.crop_box_size,
            intra_op_num_threads=config.ric_cnn.onnx_threads,
        )

    from xiangqi_recorder.recognition.ric_cnn import RicCnnPieceDetector

    return RicCnnPieceDetector(
        model_path=ric_model_path,
        proposal_strategy=proposal,
        conf_threshold=config.ric_cnn.conf_threshold,
        crop_box_size=config.ric_cnn.crop_box_size,
    )


__all__ = [
    "Detection",
    "EllipseProposal",
    "HoughCircleProposal",
    "ONNX_RIC_CNN_BACKENDS",
    "PieceDetector",
    "ProposalStrategy",
    "SUPPORTED_BACKENDS",
    "YOLO_BACKENDS",
    "create_detector",
    "find_circles",
    "find_ellipses",
    "is_yolo_backend",
    "normalize_backend_name",
]
