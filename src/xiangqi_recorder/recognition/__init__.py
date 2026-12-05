"""Lõi nhận diện quân cờ (YOLO, RIC-CNN và bộ đề xuất vùng quân cờ)."""

from __future__ import annotations

from xiangqi_recorder.config import AppConfig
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
    "ric_cnn_hough",
    "ric_cnn_ellipse",
)


def normalize_backend_name(backend: str) -> str:
    """Chuẩn hóa tên backend (hỗ trợ cả dấu '-' từ CLI và '_' từ YAML)."""
    normalized = backend.strip().lower().replace("-", "_")
    if normalized not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Backend không hợp lệ: '{backend}'. "
            f"Chỉ hỗ trợ: yolo, ric-cnn-hough, ric-cnn-ellipse."
        )
    return normalized


def create_detector(config: AppConfig) -> PieceDetector:
    """Khởi tạo bộ nhận diện quân cờ tương ứng với cấu hình hiện tại."""
    backend = normalize_backend_name(config.backend)

    if backend == "yolo":
        from xiangqi_recorder.recognition.yolo import YoloPieceDetector

        return YoloPieceDetector(
            model_path=config.yolo.model_path,
            conf_threshold=config.yolo.conf_threshold,
            imgsz=config.yolo.imgsz,
        )

    from xiangqi_recorder.recognition.ric_cnn import RicCnnPieceDetector

    if backend == "ric_cnn_hough":
        proposal: ProposalStrategy = HoughCircleProposal(config.ric_cnn.hough)
    else:
        proposal = EllipseProposal(config.ric_cnn.ellipse)

    return RicCnnPieceDetector(
        model_path=config.ric_cnn.model_path,
        proposal_strategy=proposal,
        conf_threshold=config.ric_cnn.conf_threshold,
        crop_box_size=config.ric_cnn.crop_box_size,
    )


__all__ = [
    "Detection",
    "EllipseProposal",
    "HoughCircleProposal",
    "PieceDetector",
    "ProposalStrategy",
    "SUPPORTED_BACKENDS",
    "create_detector",
    "find_circles",
    "find_ellipses",
    "normalize_backend_name",
]
