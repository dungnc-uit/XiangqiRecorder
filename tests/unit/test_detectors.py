"""Unit tests cho recognition (YOLO, RIC-CNN, proposals), pipeline --no-gui và CLI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from xiangqi_recorder.board.notation import log_file_to_uci
from xiangqi_recorder.board.rules import BoardMatrix
from xiangqi_recorder.cli import build_record_parser, resolve_record_config
from xiangqi_recorder.config import AppConfig, BoardConfig, EllipseConfig, HoughConfig, save_corners
from xiangqi_recorder.constants import RIC_LABEL_TO_STANDARD
from xiangqi_recorder.pipeline.runner import run_recording_pipeline
from xiangqi_recorder.recognition import (
    Detection,
    EllipseProposal,
    HoughCircleProposal,
    PieceDetector,
    find_circles,
    find_ellipses,
    normalize_backend_name,
)
from xiangqi_recorder.recognition.ric_cnn import RicCnnPieceDetector, RotInvConvNet
from xiangqi_recorder.recognition.yolo import YoloPieceDetector


class _FakeTensor:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def __getitem__(self, idx: int) -> _FakeTensor:
        val = self._values[idx]
        if isinstance(val, list):
            return _FakeTensor(val)
        return _FakeTensor([val])

    def tolist(self) -> list[float]:
        return list(self._values)

    def __int__(self) -> int:
        return int(self._values[0])

    def __float__(self) -> float:
        return float(self._values[0])


class _FakeYoloBox:
    def __init__(self, cls_id: int, xyxy: list[float], conf: float) -> None:
        self.cls = _FakeTensor([cls_id])
        self.xyxy = _FakeTensor([xyxy])
        self.conf = _FakeTensor([conf])


class _FakeYoloModel:
    names = {
        0: "Black-Cannon",
        7: "None",
        8: "Red-Cannon",
        15: "intersection",
    }

    def __init__(self, boxes: list[_FakeYoloBox]) -> None:
        self._boxes = boxes
        self.calls: list[dict[str, object]] = []

    def predict(
        self, frame: np.ndarray, imgsz: int, conf: float, verbose: bool = False
    ) -> list[SimpleNamespace]:
        self.calls.append({"shape": frame.shape, "imgsz": imgsz, "conf": conf})
        return [SimpleNamespace(boxes=self._boxes)]


class _FixedLogitsNet(nn.Module):
    """Mô hình PyTorch giả lập trả về logits xác định cho mỗi lần gọi forward."""

    def __init__(self, logits_sequence: list[list[float]]) -> None:
        super().__init__()
        self._seq = logits_sequence
        self._idx = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        row = self._seq[self._idx % len(self._seq)]
        self._idx += 1
        return torch.tensor([row], dtype=torch.float32, device=x.device)


def _board_to_detections(board: BoardMatrix) -> list[Detection]:
    """Chuyển ma trận 10x9 thành danh sách Detection khớp lưới identity (100px/ô)."""
    dets: list[Detection] = []
    for r in range(10):
        for c in range(9):
            piece = board[r][c]
            if piece is not None:
                cx, cy = c * 100.0, r * 100.0
                dets.append(Detection(piece, cx - 20.0, cy - 20.0, cx + 20.0, cy + 20.0, 0.95))
    return dets


class _SequenceDetector:
    """Bộ nhận diện giả lập trả về chuỗi trạng thái bàn cờ theo từng frame."""

    def __init__(self, boards: list[BoardMatrix]) -> None:
        self._boards = boards
        self._idx = 0

    @property
    def name(self) -> str:
        return "MOCK"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        board = self._boards[min(self._idx, len(self._boards) - 1)]
        self._idx += 1
        return _board_to_detections(board)


def test_detection_namedtuple_compatibility() -> None:
    det = Detection("Red-Cannon", 10.0, 20.0, 50.0, 60.0, 0.91)
    assert det.cls_name == "Red-Cannon"
    assert det.conf == pytest.approx(0.91)
    cls_name, x1, y1, x2, y2, conf = det
    assert (cls_name, x1, y1, x2, y2, conf) == ("Red-Cannon", 10.0, 20.0, 50.0, 60.0, 0.91)


def test_normalize_backend_name() -> None:
    assert normalize_backend_name("yolo") == "yolo"
    assert normalize_backend_name("ric-cnn-hough") == "ric_cnn_hough"
    assert normalize_backend_name("ric-cnn-ellipse") == "ric_cnn_ellipse"
    assert normalize_backend_name("RIC_CNN_HOUGH") == "ric_cnn_hough"
    with pytest.raises(ValueError):
        normalize_backend_name("unknown-backend")


def test_yolo_detector_filters_ignore_classes() -> None:
    fake_model = _FakeYoloModel(
        [
            _FakeYoloBox(8, [100.0, 200.0, 140.0, 240.0], 0.92),
            _FakeYoloBox(7, [10.0, 10.0, 30.0, 30.0], 0.88),      # None -> bỏ
            _FakeYoloBox(15, [50.0, 50.0, 70.0, 70.0], 0.85),     # intersection -> bỏ
            _FakeYoloBox(0, [300.0, 100.0, 340.0, 140.0], 0.80),
        ]
    )
    detector = YoloPieceDetector(model=fake_model, conf_threshold=0.5, imgsz=640)
    assert isinstance(detector, PieceDetector)
    assert detector.name == "YOLO"

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = detector.detect(frame)

    assert len(dets) == 2
    assert dets[0] == Detection("Red-Cannon", 100.0, 200.0, 140.0, 240.0, 0.92)
    assert dets[1] == Detection("Black-Cannon", 300.0, 100.0, 340.0, 140.0, 0.80)
    assert fake_model.calls[0]["imgsz"] == 640


def test_hough_circle_proposal_on_synthetic_image() -> None:
    img = np.full((200, 200), 220, dtype=np.uint8)
    cv2.circle(img, (60, 60), 22, 30, -1)
    cv2.circle(img, (140, 140), 22, 30, -1)

    circles = find_circles(img, dp=1.0, min_dist=30.0, param1=100.0, param2=15.0, min_radius=18, max_radius=26)
    assert len(circles) >= 2

    strategy = HoughCircleProposal(HoughConfig(param2=15.0))
    assert strategy.name == "hough"
    assert len(strategy(img)) >= 2


def test_ellipse_proposal_on_synthetic_image_and_polygon_mask() -> None:
    img = np.full((260, 260), 235, dtype=np.uint8)
    # Vòng tròn đậm trong bàn cờ tại (100, 100)
    cv2.circle(img, (100, 100), 20, 20, 2)
    # Vòng tròn nhiễu xa ngoài bàn cờ tại (235, 235)
    cv2.circle(img, (235, 235), 20, 20, 2)

    all_found = find_ellipses(img, min_axis=22, max_axis=72, max_aspect_ratio=1.8, min_dist=30)
    assert len(all_found) >= 2

    # Tạo polygon chỉ bao quanh vùng góc trên-trái (chứa (100, 100), loại (235, 235))
    polygon = np.array([[50, 50], [130, 50], [130, 130], [50, 130]], dtype=np.float32)
    strategy = EllipseProposal(EllipseConfig(min_axis=22, max_axis=72, min_dist=30))
    masked = strategy(img, board_polygon=polygon)
    assert len(masked) == 1
    assert abs(masked[0]["x"] - 100) <= 3
    assert abs(masked[0]["y"] - 100) <= 3


def test_rot_inv_convnet_forward_shape_cpu() -> None:
    device = torch.device("cpu")
    net = RotInvConvNet(batch_size=1, device=device).to(device)
    net.eval()

    x = torch.randn(1, 3, 32, 32, device=device)
    with torch.no_grad():
        out = net(x)
    assert out.shape == (1, 14)


def test_ric_cnn_detector_with_mock_model_and_proposal() -> None:
    # Candidate 1: class 10 (Red-Cannon) với confidence cao (~0.99)
    high_conf_logits = [-5.0] * 14
    high_conf_logits[10] = 5.0
    # Candidate 2: phân bố đều (~1/14 = 0.071 < 0.5) -> bị lọc bởi conf_threshold
    low_conf_logits = [0.0] * 14

    fake_net = _FixedLogitsNet([high_conf_logits, low_conf_logits])

    class _StubProposal:
        @property
        def name(self) -> str:
            return "stub"

        def __call__(self, img_gray: np.ndarray, board_polygon=None):
            return [{"x": 100, "y": 120, "r": 22}, {"x": 200, "y": 200, "r": 22}]

    detector = RicCnnPieceDetector(
        model=fake_net,
        proposal_strategy=_StubProposal(),
        conf_threshold=0.5,
        crop_box_size=56,
        device="cpu",
    )
    assert isinstance(detector, PieceDetector)
    assert detector.name == "RIC-CNN"

    frame = np.full((300, 300, 3), 200, dtype=np.uint8)
    dets = detector.detect(frame)

    assert len(dets) == 1
    det = dets[0]
    assert det.cls_name == RIC_LABEL_TO_STANDARD[10] == "Red-Cannon"
    assert (det.x1, det.y1, det.x2, det.y2) == (72.0, 92.0, 128.0, 148.0)
    assert det.conf > 0.9


def test_runner_headless_mode_no_gui_image_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_board_red_bottom: BoardMatrix,
    identity_corners: list[list[float]],
    clone_and_move,
) -> None:
    # Chặn hoàn toàn mọi hàm GUI OpenCV để đảm bảo --no-gui không bao giờ gọi chúng
    def _forbid_gui(*args, **kwargs):
        raise AssertionError("Không được gọi hàm OpenCV GUI ở chế độ --no-gui!")

    monkeypatch.setattr(cv2, "imshow", _forbid_gui)
    monkeypatch.setattr(cv2, "waitKey", _forbid_gui)
    monkeypatch.setattr(cv2, "destroyAllWindows", _forbid_gui)

    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    blank = np.zeros((900, 800, 3), dtype=np.uint8)
    for i in range(3):
        cv2.imwrite(str(img_dir / f"frame_{i:02d}.jpg"), blank)

    corners_path = tmp_path / "corners.json"
    save_corners(identity_corners, corners_path, image_size=(800, 900))
    log_path = tmp_path / "out" / "headless_log.txt"

    b0 = initial_board_red_bottom
    b1 = clone_and_move(b0, [((7, 7), (7, 4))])  # P2.5 (h2e2)
    b2 = clone_and_move(b1, [((0, 7), (2, 6))])  # M8+7 (h9g7)
    fake_detector = _SequenceDetector([b0, b1, b2])

    cfg = AppConfig(
        backend="yolo",
        source=str(img_dir),
        corners_file=str(corners_path),
        log_file=str(log_path),
        board=BoardConfig(orientation="0", red_at_bottom=True),
    )

    recorder = run_recording_pipeline(cfg, detector=fake_detector, no_gui=True)

    assert len(recorder.moves_history) == 2
    assert log_path.exists()
    assert log_file_to_uci(log_path, show_corrections=False) == "h2e2 h9g7"


def test_cli_record_parser_and_config_overrides(tmp_path: Path) -> None:
    parser = build_record_parser()
    args = parser.parse_args(
        [
            "--backend",
            "ric-cnn-ellipse",
            "--source",
            str(tmp_path / "imgs"),
            "--corners",
            str(tmp_path / "c.json"),
            "--log",
            str(tmp_path / "out.txt"),
            "--model",
            "models/ric_cnn/custom.pth",
            "--orientation",
            "0",
            "--red-at-bottom",
            "--anchor-x",
            "0.5",
            "--anchor-y",
            "0.6",
            "--conf",
            "0.65",
            "--no-gui",
        ]
    )
    cfg = resolve_record_config(args)

    assert args.no_gui is True
    assert cfg.backend == "ric_cnn_ellipse"
    assert cfg.source == str(tmp_path / "imgs")
    assert cfg.corners_file == str(tmp_path / "c.json")
    assert cfg.log_file == str(tmp_path / "out.txt")
    assert cfg.ric_cnn.model_path == "models/ric_cnn/custom.pth"
    assert cfg.ric_cnn.conf_threshold == pytest.approx(0.65)
    assert cfg.board.orientation == "0"
    assert cfg.board.red_at_bottom is True
    assert cfg.board.anchor_y == pytest.approx(0.6)
