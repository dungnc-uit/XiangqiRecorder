"""Unit test cho backend Raspberry Pi 5 (RIC-CNN ONNX) và Hailo-8L (YOLO HEF)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from xiangqi_recorder.cli import build_record_parser, resolve_record_config
from xiangqi_recorder.config import AppConfig, load_config
from xiangqi_recorder.constants import (
    DEFAULT_HAILO_YOLO_MODEL,
    DEFAULT_ONNX_RIC_CNN_MODEL,
    RIC_LABEL_TO_STANDARD,
    YOLO_CLASS_NAMES,
)
from xiangqi_recorder.pipeline.runner import run_recording_pipeline
from xiangqi_recorder.recognition import (
    Detection,
    EllipseProposal,
    HoughCircleProposal,
    create_detector,
    is_yolo_backend,
    normalize_backend_name,
)
from xiangqi_recorder.recognition.ric_cnn_onnx import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    RicCnnOnnxPieceDetector,
    preprocess_ric_cnn_crop,
    softmax_1d,
)
from xiangqi_recorder.recognition.yolo_hailo import (
    HailoYoloPieceDetector,
    class_agnostic_nms,
    letterbox,
    load_yolo_class_names,
    parse_hailo_nms_output,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_ONNX_MODEL = PROJECT_ROOT / DEFAULT_ONNX_RIC_CNN_MODEL
REAL_CLASSES_FILE = PROJECT_ROOT / "configs" / "classes.txt"
REAL_PI5_CONFIG = PROJECT_ROOT / "configs" / "pi5_hailo.yaml"
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None


class _MockTensorInfo:
    def __init__(self, name: str) -> None:
        self.name = name


class _MockOnnxSession:
    """Giả lập onnxruntime.InferenceSession để kiểm thử độc lập."""

    def __init__(self, logits_by_call: list[np.ndarray] | np.ndarray) -> None:
        self._logits_by_call = logits_by_call
        self.received_tensors: list[np.ndarray] = []

    def get_inputs(self) -> list[_MockTensorInfo]:
        return [_MockTensorInfo("input")]

    def get_outputs(self) -> list[_MockTensorInfo]:
        return [_MockTensorInfo("output")]

    def run(
        self,
        output_names: list[str],
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        assert output_names == ["output"]
        tensor = input_feed["input"]
        self.received_tensors.append(tensor)
        idx = len(self.received_tensors) - 1
        if isinstance(self._logits_by_call, list):
            logits = self._logits_by_call[min(idx, len(self._logits_by_call) - 1)]
        else:
            logits = self._logits_by_call
        return [logits]


class _FixedProposal:
    """Chiến lược đề xuất cố định cho unit test RIC-CNN ONNX."""

    def __init__(self, candidates: list[dict[str, float]]) -> None:
        self._candidates = candidates

    def __call__(
        self,
        img_gray: np.ndarray,
        board_polygon: np.ndarray | None = None,
    ) -> list[dict[str, float]]:
        return list(self._candidates)


# =========================================================================
# 1. Hailo-8L YOLO (.hef)
# =========================================================================


def test_load_yolo_class_names_matches_configs_classes_txt() -> None:
    names = load_yolo_class_names(REAL_CLASSES_FILE)
    assert len(names) == 16
    assert names == YOLO_CLASS_NAMES
    assert names[1] == "Black-Chariot"
    assert names[7] == "None"
    assert names[9] == "Red-Chariot"
    assert names[15] == "intersection"


def test_letterbox_preserves_aspect_ratio_and_padding() -> None:
    img = np.full((720, 1280, 3), 255, dtype=np.uint8)
    padded, ratio, (pad_w, pad_h) = letterbox(img, new_shape=(640, 640))

    assert padded.shape == (640, 640, 3)
    assert padded.dtype == np.uint8
    assert ratio == pytest.approx(0.5)
    assert pad_w == 0
    assert pad_h == 140
    # Viền đệm phía trên phải là màu xám (114, 114, 114)
    assert tuple(padded[0, 0].tolist()) == (114, 114, 114)
    # Vùng nội dung giữa ảnh là ảnh gốc màu trắng
    assert tuple(padded[320, 320].tolist()) == (255, 255, 255)


def test_parse_hailo_nms_output_unletterbox_filters_unused_and_applies_nms() -> None:
    # Ảnh gốc 1280x720 -> letterbox 640x640 có ratio=0.5, pad=(0, 140)
    # Box thật ở ảnh gốc: x=[200, 300], y=[100, 200]
    # Trên ảnh 640x640: x=[100, 150], y=[190, 240]
    orig_h, orig_w = 720, 1280
    input_h, input_w = 640, 640
    ratio = 0.5
    pad = (0, 140)

    box_red_chariot = [190 / 640, 100 / 640, 240 / 640, 150 / 640, 0.92]
    # Box trùng vị trí nhưng khác lớp với conf thấp hơn -> phải bị class-agnostic NMS loại bỏ
    box_overlap_lower = [192 / 640, 102 / 640, 238 / 640, 148 / 640, 0.70]
    # Box thấp hơn ngưỡng conf -> loại
    box_low_conf = [300 / 640, 200 / 640, 350 / 640, 250 / 640, 0.35]
    # Box nằm trên lớp 7 (None) và lớp 15 (intersection) -> loại
    box_unused = [300 / 640, 400 / 640, 360 / 640, 460 / 640, 0.99]

    per_class: list[np.ndarray] = [np.empty((0, 5), dtype=np.float32) for _ in range(16)]
    per_class[9] = np.array([box_red_chariot], dtype=np.float32)  # Red-Chariot
    per_class[1] = np.array([box_overlap_lower, box_low_conf], dtype=np.float32)  # Black-Chariot
    per_class[7] = np.array([box_unused], dtype=np.float32)  # None
    per_class[15] = np.array([box_unused], dtype=np.float32)  # intersection

    # Bọc thêm 1 chiều batch list giống đầu ra thực tế của HailoRT
    raw_output = [per_class]

    dets = parse_hailo_nms_output(
        raw_output,
        orig_shape=(orig_h, orig_w),
        input_shape=(input_h, input_w),
        ratio=ratio,
        pad=pad,
        conf_threshold=0.5,
        iou_threshold=0.45,
    )

    assert len(dets) == 1
    det = dets[0]
    assert det.cls_name == "Red-Chariot"
    assert det.x1 == pytest.approx(200.0, abs=1e-2)
    assert det.y1 == pytest.approx(100.0, abs=1e-2)
    assert det.x2 == pytest.approx(300.0, abs=1e-2)
    assert det.y2 == pytest.approx(200.0, abs=1e-2)
    assert det.conf == pytest.approx(0.92, abs=1e-4)


def test_parse_hailo_nms_output_supports_5_by_n_tensor_layout() -> None:
    # Kiểm tra layout (16, 5, 10)
    raw = np.zeros((16, 5, 10), dtype=np.float32)
    raw[1, :, 0] = [0.25, 0.125, 0.50, 0.375, 0.88]  # Black-Chariot

    dets = parse_hailo_nms_output(
        raw,
        orig_shape=(640, 640),
        input_shape=(640, 640),
        ratio=1.0,
        pad=(0, 0),
        conf_threshold=0.5,
    )

    assert len(dets) == 1
    assert dets[0].cls_name == "Black-Chariot"
    assert (dets[0].x1, dets[0].y1, dets[0].x2, dets[0].y2) == pytest.approx(
        (80.0, 160.0, 240.0, 320.0), abs=1e-2
    )


def test_class_agnostic_nms_keeps_disjoint_and_drops_overlapping() -> None:
    d1 = Detection("Red-Chariot", 10, 10, 60, 60, 0.90)
    d2 = Detection("Black-Chariot", 12, 12, 58, 58, 0.80)
    d3 = Detection("Red-Horse", 200, 200, 250, 250, 0.75)

    kept = class_agnostic_nms([d2, d3, d1], iou_threshold=0.45)
    assert [d.cls_name for d in kept] == ["Red-Chariot", "Red-Horse"]


def test_hailo_detector_detect_and_close_lifecycle() -> None:
    seen_inputs: list[np.ndarray] = []

    def fake_infer(input_tensor: np.ndarray) -> list[list[np.ndarray]]:
        seen_inputs.append(input_tensor.copy())
        per_class = [np.empty((0, 5), dtype=np.float32) for _ in range(16)]
        per_class[9] = np.array([[0.1, 0.2, 0.3, 0.4, 0.95]], dtype=np.float32)
        return [per_class]

    detector = HailoYoloPieceDetector(
        infer_fn=fake_infer,
        input_shape=(640, 640),
        conf_threshold=0.5,
    )
    assert detector.name == "YOLO-Hailo"

    # Frame BGR có màu xanh dương (B=255, G=0, R=0) -> sau BGR->RGB phải thành (0, 0, 255)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    frame[:, :] = (255, 0, 0)

    dets = detector.detect(frame)
    assert len(seen_inputs) == 1
    assert seen_inputs[0].shape == (1, 640, 640, 3)
    assert seen_inputs[0].dtype == np.uint8
    assert tuple(seen_inputs[0][0, 10, 10].tolist()) == (0, 0, 255)
    assert len(dets) == 1
    assert dets[0].cls_name == "Red-Chariot"

    detector.close()
    # Gọi close() lần 2 phải an toàn (idempotent)
    detector.close()
    with pytest.raises(RuntimeError, match="đã đóng"):
        detector.detect(frame)


# =========================================================================
# 2. RIC-CNN ONNX INT8 (Raspberry Pi 5)
# =========================================================================


def test_preprocess_ric_cnn_crop_and_softmax() -> None:
    crop_rgb = np.full((56, 56, 3), 255, dtype=np.uint8)
    tensor = preprocess_ric_cnn_crop(crop_rgb)

    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == np.float32
    expected = (1.0 - IMAGENET_MEAN) / IMAGENET_STD
    for ch in range(3):
        assert np.allclose(tensor[0, ch], expected[ch], atol=1e-5)

    probs = softmax_1d(np.array([10.0, 0.0, 0.0], dtype=np.float32))
    assert probs.sum() == pytest.approx(1.0, abs=1e-6)
    assert probs[0] > 0.999


def test_ric_cnn_onnx_detector_with_mock_session() -> None:
    # 2 ứng viên: ứng viên 1 ra Red-Chariot (idx=8) conf cao, ứng viên 2 conf thấp
    high_logits = np.full((1, 14), -5.0, dtype=np.float32)
    high_logits[0, 8] = 8.0  # Red-Chariot
    low_logits = np.zeros((1, 14), dtype=np.float32)  # đều nhau -> conf ~ 1/14 < 0.5

    mock_session = _MockOnnxSession([high_logits, low_logits])
    proposal = _FixedProposal([{"x": 100, "y": 120}, {"x": 200, "y": 220}])

    detector = RicCnnOnnxPieceDetector(
        proposal_strategy=proposal,
        conf_threshold=0.5,
        crop_box_size=56,
        session=mock_session,
    )
    assert detector.name == "RIC-CNN-ONNX"

    frame = np.full((300, 300, 3), 128, dtype=np.uint8)
    dets = detector.detect(frame)

    assert len(mock_session.received_tensors) == 2
    assert mock_session.received_tensors[0].shape == (1, 3, 32, 32)
    assert len(dets) == 1
    det = dets[0]
    assert det.cls_name == RIC_LABEL_TO_STANDARD[8] == "Red-Chariot"
    assert (det.x1, det.y1, det.x2, det.y2) == (72.0, 92.0, 128.0, 148.0)
    assert det.conf > 0.99


@pytest.mark.skipif(
    not (HAS_ONNXRUNTIME and REAL_ONNX_MODEL.exists()),
    reason="Cần onnxruntime và file models/ric_cnn/ric_cnn_int8.onnx để smoke test thật",
)
def test_ric_cnn_onnx_real_model_smoke_test() -> None:
    proposal = _FixedProposal([{"x": 64, "y": 64}])
    detector = RicCnnOnnxPieceDetector(
        model_path=REAL_ONNX_MODEL,
        proposal_strategy=proposal,
        conf_threshold=0.0,
        crop_box_size=56,
        intra_op_num_threads=2,
    )
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(frame, (64, 64), 24, (40, 40, 210), -1)

    dets = detector.detect(frame)
    assert len(dets) == 1
    assert dets[0].cls_name in RIC_LABEL_TO_STANDARD
    assert 0.0 <= dets[0].conf <= 1.0
    detector.close()


# =========================================================================
# 3. Factory, CLI, Config & Resource Cleanup
# =========================================================================


def test_backend_normalization_and_yolo_helper() -> None:
    assert normalize_backend_name("yolo-hailo") == "yolo_hailo"
    assert normalize_backend_name("ric-cnn-onnx-hough") == "ric_cnn_onnx_hough"
    assert normalize_backend_name("ric-cnn-onnx-ellipse") == "ric_cnn_onnx_ellipse"
    assert is_yolo_backend("yolo") is True
    assert is_yolo_backend("yolo-hailo") is True
    assert is_yolo_backend("ric-cnn-onnx-hough") is False


def test_create_detector_routes_explicit_and_extension_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    class _FakeHailo:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(("hailo", kwargs))

        @property
        def name(self) -> str:
            return "YOLO-Hailo"

        def detect(self, frame: np.ndarray) -> list[Detection]:
            return []

    class _FakeOnnx:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(("onnx", kwargs))

        @property
        def name(self) -> str:
            return "RIC-CNN-ONNX"

        def detect(self, frame: np.ndarray) -> list[Detection]:
            return []

    import xiangqi_recorder.recognition.ric_cnn_onnx as ric_onnx_mod
    import xiangqi_recorder.recognition.yolo_hailo as hailo_mod

    monkeypatch.setattr(hailo_mod, "HailoYoloPieceDetector", _FakeHailo)
    monkeypatch.setattr(ric_onnx_mod, "RicCnnOnnxPieceDetector", _FakeOnnx)

    # 1. Explicit yolo-hailo với model_path mặc định (.pt) -> tự đổi sang DEFAULT_HAILO_YOLO_MODEL
    cfg_hailo = AppConfig(backend="yolo_hailo")
    create_detector(cfg_hailo)
    assert captured[-1][0] == "hailo"
    assert captured[-1][1]["model_path"] == DEFAULT_HAILO_YOLO_MODEL

    # 2. Backend yolo cũ nhưng truyền model .hef -> tự nhận diện Hailo
    cfg_auto_hef = AppConfig(backend="yolo")
    cfg_auto_hef.yolo.model_path = "custom/model.hef"
    create_detector(cfg_auto_hef)
    assert captured[-1][0] == "hailo"
    assert captured[-1][1]["model_path"] == "custom/model.hef"

    # 3. Explicit ric-cnn-onnx-hough -> dùng DEFAULT_ONNX_RIC_CNN_MODEL + HoughCircleProposal
    cfg_onnx_hough = AppConfig(backend="ric_cnn_onnx_hough")
    create_detector(cfg_onnx_hough)
    assert captured[-1][0] == "onnx"
    assert captured[-1][1]["model_path"] == DEFAULT_ONNX_RIC_CNN_MODEL
    assert isinstance(captured[-1][1]["proposal_strategy"], HoughCircleProposal)

    # 4. Backend ric-cnn-ellipse cũ nhưng truyền file .onnx -> tự nhận diện ONNX + EllipseProposal
    cfg_auto_onnx = AppConfig(backend="ric_cnn_ellipse")
    cfg_auto_onnx.ric_cnn.model_path = "custom/ric.onnx"
    create_detector(cfg_auto_onnx)
    assert captured[-1][0] == "onnx"
    assert captured[-1][1]["model_path"] == "custom/ric.onnx"
    assert isinstance(captured[-1][1]["proposal_strategy"], EllipseProposal)


def test_cli_and_pi5_yaml_config_resolution() -> None:
    cfg = load_config(REAL_PI5_CONFIG)
    assert cfg.backend == "yolo_hailo"
    assert cfg.yolo.model_path == DEFAULT_HAILO_YOLO_MODEL
    assert cfg.yolo.iou_threshold == pytest.approx(0.45)
    assert cfg.ric_cnn.model_path == DEFAULT_ONNX_RIC_CNN_MODEL
    assert cfg.ric_cnn.onnx_threads == 4

    parser = build_record_parser()
    args = parser.parse_args(
        [
            "--config",
            str(REAL_PI5_CONFIG),
            "--backend",
            "yolo-hailo",
            "--model",
            "custom/chess.hef",
            "--conf",
            "0.65",
        ]
    )
    resolved = resolve_record_config(args)
    assert resolved.backend == "yolo_hailo"
    assert resolved.yolo.model_path == "custom/chess.hef"
    assert resolved.yolo.conf_threshold == pytest.approx(0.65)


def test_runner_closes_owned_detector_on_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Tạo thư mục 1 ảnh và file 4 góc giả
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    cv2.imwrite(str(img_dir / "001.jpg"), np.zeros((200, 200, 3), dtype=np.uint8))

    corners_file = tmp_path / "corners.json"
    corners_file.write_text("[[10, 10], [190, 10], [190, 190], [10, 190]]", encoding="utf-8")

    closed_flags: list[bool] = []

    class _ClosableDetector:
        @property
        def name(self) -> str:
            return "YOLO-Hailo"

        def detect(self, frame: np.ndarray) -> list[Detection]:
            return []

        def close(self) -> None:
            closed_flags.append(True)

    import xiangqi_recorder.pipeline.runner as runner_mod

    monkeypatch.setattr(runner_mod, "create_detector", lambda cfg: _ClosableDetector())

    cfg = AppConfig(
        backend="yolo_hailo",
        source=str(img_dir),
        corners_file=str(corners_file),
        log_file=str(tmp_path / "log.txt"),
    )
    run_recording_pipeline(cfg, no_gui=True)
    assert closed_flags == [True]
