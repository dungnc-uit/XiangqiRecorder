"""Unit tests cho pipeline Auto-Calibration bằng Sliding Window + 4 quân Xe."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from xiangqi_recorder import cli
from xiangqi_recorder.board.geometry import get_board_matrix, get_homography_matrix
from xiangqi_recorder.board.notation import log_file_to_uci
from xiangqi_recorder.board.rules import BoardMatrix, get_standard_initial_board
from xiangqi_recorder.config import AppConfig, BoardConfig
from xiangqi_recorder.constants import BLACK_CHARIOT_CLASS, RED_CHARIOT_CLASS
from xiangqi_recorder.pipeline.auto_init import (
    LETTERBOX_PAD_COLOR,
    AutoInitConfig,
    apply_roi_transform,
    compute_board_roi,
    deduplicate_detections,
    detect_with_sliding_window,
    generate_sliding_windows,
    is_live_stream_source,
    run_auto_calibration_loop,
    validate_and_extract_board,
)
from xiangqi_recorder.pipeline.runner import run_auto_recording_pipeline
from xiangqi_recorder.recognition.base import Detection


def _box_at(
    cls_name: str,
    cx: float,
    cy: float,
    half: float = 22.0,
    conf: float = 0.92,
) -> Detection:
    return Detection(cls_name, cx - half, cy - half, cx + half, cy + half, conf)


class _GlobalGroundTruthTileDetector:
    """Detector giả lập: trả về mọi quân cờ trong danh sách toàn cục rơi vào tile hiện tại.

    Nhờ mã hóa góc trên-trái (wx1, wy1) vào pixel của khung hình gốc, detector biết chính xác
    tile được cắt từ vị trí nào và tự sinh cả trường hợp quân cờ bị cắt mép ở biên tile.
    """

    def __init__(self, frame_dets_by_id: dict[int, list[Detection]]) -> None:
        self._by_id = frame_dets_by_id

    @property
    def name(self) -> str:
        return "YOLO"

    def detect(self, tile: np.ndarray) -> list[Detection]:
        # Kênh 0 = frame_id, Kênh 1 = x // 10, Kênh 2 = y // 10
        frame_id = int(tile[0, 0, 0])
        wx1 = int(tile[0, 0, 1]) * 10
        wy1 = int(tile[0, 0, 2]) * 10
        tile_h, tile_w = tile.shape[:2]
        wx2, wy2 = wx1 + tile_w, wy1 + tile_h

        results: list[Detection] = []
        for det in self._by_id.get(frame_id, []):
            ix1 = max(det.x1, wx1)
            iy1 = max(det.y1, wy1)
            ix2 = min(det.x2, wx2)
            iy2 = min(det.y2, wy2)
            # Chỉ phát hiện nếu phần cắt trong tile đủ lớn (> 12 px)
            if (ix2 - ix1) >= 12.0 and (iy2 - iy1) >= 12.0:
                # Quân bị cắt mép có độ tin cậy thấp hơn một chút
                clipped = ix1 > det.x1 or iy1 > det.y1 or ix2 < det.x2 or iy2 < det.y2
                conf = det.conf - (0.04 if clipped else 0.0)
                results.append(
                    Detection(
                        det.cls_name,
                        ix1 - wx1,
                        iy1 - wy1,
                        ix2 - wx1,
                        iy2 - wy1,
                        conf,
                    )
                )
        return results


def _make_encoded_frame(frame_id: int, width: int, height: int) -> np.ndarray:
    """Tạo khung hình có mã hóa tọa độ (x//10, y//10) để detector tile biết vị trí cắt."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = frame_id
    xs = (np.arange(width) // 10).astype(np.uint8)
    ys = (np.arange(height) // 10).astype(np.uint8)
    frame[:, :, 1] = xs[None, :]
    frame[:, :, 2] = ys[:, None]
    return frame


class _FakeVideoCapture:
    """VideoCapture giả lập hỗ trợ read(), grab(), release() cho unit test."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0
        self.grab_calls = 0
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        if not self._frames:
            return 0.0
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._frames[0].shape[1])
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._frames[0].shape[0])
        return 0.0

    def grab(self) -> bool:
        self.grab_calls += 1
        if self._idx < len(self._frames):
            self._idx += 1
            return True
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True


def test_chariot_constants_match_classes_txt(project_root: Path) -> None:
    classes_path = project_root / "configs" / "classes.txt"
    classes = {
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert RED_CHARIOT_CLASS in classes
    assert BLACK_CHARIOT_CLASS in classes


def test_is_live_stream_source_detection() -> None:
    assert is_live_stream_source("rtsp://192.168.1.10:554/stream") is True
    assert is_live_stream_source("http://127.0.0.1:5000/video_feed") is True
    assert is_live_stream_source("0") is True
    assert is_live_stream_source(0) is True
    assert is_live_stream_source("data/raw_videos/90_60.mkv") is False
    assert is_live_stream_source("C:/videos/match.mp4") is False


def test_generate_sliding_windows_coverage() -> None:
    # Khung nhỏ hơn hoặc bằng 640x640 -> đúng 1 cửa sổ
    small = generate_sliding_windows(640, 480, window_size=640, overlap=0.25)
    assert small == [(0, 0, 640, 480)]

    # Khung Full HD 1920x1080 với window 640, overlap 0.25 (step=480)
    wins = generate_sliding_windows(1920, 1080, window_size=640, overlap=0.25)
    assert len(wins) >= 6
    assert min(w[0] for w in wins) == 0
    assert min(w[1] for w in wins) == 0
    assert max(w[2] for w in wins) == 1920
    assert max(w[3] for w in wins) == 1080
    for x1, y1, x2, y2 in wins:
        assert (x2 - x1) == 640
        assert (y2 - y1) == 640


def test_sliding_window_deduplicates_overlapping_chariots() -> None:
    # Đặt 4 quân Xe đúng vào các dải chồng lấn (x=500, x=1000, y=500) trên ảnh 1920x1080
    gt_chariots = [
        _box_at(BLACK_CHARIOT_CLASS, 500.0, 200.0, half=24.0, conf=0.95),
        _box_at(BLACK_CHARIOT_CLASS, 1000.0, 200.0, half=24.0, conf=0.94),
        _box_at(RED_CHARIOT_CLASS, 1000.0, 760.0, half=24.0, conf=0.96),
        _box_at(RED_CHARIOT_CLASS, 500.0, 760.0, half=24.0, conf=0.93),
    ]
    frame = _make_encoded_frame(frame_id=1, width=1920, height=1080)
    detector = _GlobalGroundTruthTileDetector({1: gt_chariots})
    cfg = AutoInitConfig(window_size=640, overlap=0.25)

    dets = detect_with_sliding_window(frame, detector, cfg)
    assert len(dets) == 4

    validation, result = validate_and_extract_board(dets, frame.shape, cfg)
    assert validation.is_valid is True
    assert result is not None
    assert result.orientation == "0"
    assert result.red_at_bottom is True

    # Kiểm tra trực tiếp cơ chế gộp tâm gần nhau ngay cả khi IoU thấp (box mép bị cắt)
    partial_edge = Detection(RED_CHARIOT_CLASS, 490.0, 740.0, 510.0, 775.0, 0.94)
    full_box = Detection(RED_CHARIOT_CLASS, 476.0, 736.0, 524.0, 784.0, 0.91)
    merged = deduplicate_detections(
        [partial_edge, full_box],
        iou_threshold=0.80,  # cố tình đặt IoU cao để kiểm tra nhánh gộp theo khoảng cách tâm
        merge_dist_ratio=0.50,
        border_flags=[True, False],
    )
    assert len(merged) == 1
    assert merged[0] == full_box  # ưu tiên box nguyên vẹn không chạm biên tile


@pytest.mark.parametrize(
    ("case_name", "red_pts", "black_pts", "expected_orientation", "expected_red_at_bottom"),
    [
        (
            "red_at_bottom_0",
            [(300.0, 820.0), (900.0, 820.0)],
            [(300.0, 140.0), (900.0, 140.0)],
            "0",
            True,
        ),
        (
            "red_at_top_0",
            [(300.0, 140.0), (900.0, 140.0)],
            [(300.0, 820.0), (900.0, 820.0)],
            "0",
            False,
        ),
        (
            "red_on_right_90cw",
            [(1020.0, 200.0), (1020.0, 760.0)],
            [(340.0, 200.0), (340.0, 760.0)],
            "90_cw",
            True,
        ),
        (
            "red_on_left_90ccw",
            [(340.0, 200.0), (340.0, 760.0)],
            [(1020.0, 200.0), (1020.0, 760.0)],
            "90_ccw",
            True,
        ),
    ],
)
def test_validate_and_infer_all_four_orientations_with_homography(
    case_name: str,
    red_pts: list[tuple[float, float]],
    black_pts: list[tuple[float, float]],
    expected_orientation: str,
    expected_red_at_bottom: bool,
) -> None:
    detections = [
        _box_at(RED_CHARIOT_CLASS, *red_pts[0]),
        _box_at(RED_CHARIOT_CLASS, *red_pts[1]),
        _box_at(BLACK_CHARIOT_CLASS, *black_pts[0]),
        _box_at(BLACK_CHARIOT_CLASS, *black_pts[1]),
        # Quân cờ khác không ảnh hưởng lọc 4 quân Xe
        _box_at("Red-Cannon", 600.0, 500.0),
    ]
    cfg = AutoInitConfig(roi_padding_ratio=0.10, roi_min_padding_px=30)
    validation, result = validate_and_extract_board(detections, (1080, 1920, 3), cfg)

    assert validation.is_valid is True, case_name
    assert result is not None
    assert result.orientation == expected_orientation
    assert result.red_at_bottom is expected_red_at_bottom

    rx1, ry1, rx2, ry2 = result.roi
    pad_top, pad_bottom, pad_left, pad_right = result.roi_padding
    assert result.roi_mode == "square-crop"
    assert result.roi_padding == (0, 0, 0, 0)
    assert result.roi_size[0] == result.roi_size[1]
    assert 0 <= rx1 < rx2 <= 1920
    assert 0 <= ry1 < ry2 <= 1080
    for fc, rc in zip(result.frame_corners, result.roi_corners):
        assert rc[0] == pytest.approx(fc[0] - rx1 + pad_left)
        assert rc[1] == pytest.approx(fc[1] - ry1 + pad_top)

    # Kiểm chứng ngược bằng Homography thật: các quân Xe phải rơi đúng 4 góc lưới (0,0), (0,8), (9,0), (9,8)
    H, _ = get_homography_matrix(result.roi_corners, result.orientation)
    roi_dets = [
        (
            d.cls_name,
            d.x1 - rx1 + pad_left,
            d.y1 - ry1 + pad_top,
            d.x2 - rx1 + pad_left,
            d.y2 - ry1 + pad_top,
            d.conf,
        )
        for d in result.chariots
    ]
    board = get_board_matrix(roi_dets, H)
    red_row = 9 if result.red_at_bottom else 0
    black_row = 0 if result.red_at_bottom else 9
    assert board[red_row][0] == RED_CHARIOT_CLASS
    assert board[red_row][8] == RED_CHARIOT_CLASS
    assert board[black_row][0] == BLACK_CHARIOT_CLASS
    assert board[black_row][8] == BLACK_CHARIOT_CLASS


def test_validate_rejects_invalid_chariot_counts_and_geometry() -> None:
    cfg = AutoInitConfig(min_area_px=10000.0)
    shape = (1080, 1920, 3)

    # 1. Thiếu 1 Xe đỏ
    missing_red = [
        _box_at(RED_CHARIOT_CLASS, 300, 800),
        _box_at(BLACK_CHARIOT_CLASS, 300, 200),
        _box_at(BLACK_CHARIOT_CLASS, 900, 200),
    ]
    v, r = validate_and_extract_board(missing_red, shape, cfg)
    assert v.is_valid is False and r is None
    assert "Chưa đủ" in v.reason

    # 2. Dư 1 Xe đen (3 Đen + 2 Đỏ)
    extra_black = [
        _box_at(RED_CHARIOT_CLASS, 300, 800),
        _box_at(RED_CHARIOT_CLASS, 900, 800),
        _box_at(BLACK_CHARIOT_CLASS, 300, 200),
        _box_at(BLACK_CHARIOT_CLASS, 600, 200),
        _box_at(BLACK_CHARIOT_CLASS, 900, 200),
    ]
    v, r = validate_and_extract_board(extra_black, shape, cfg)
    assert v.is_valid is False and r is None
    assert "dư quân Xe" in v.reason

    # 3. 4 quân Xe thẳng hàng (suy biến / không tạo tứ giác lồi)
    collinear = [
        _box_at(RED_CHARIOT_CLASS, 200, 400),
        _box_at(RED_CHARIOT_CLASS, 400, 400),
        _box_at(BLACK_CHARIOT_CLASS, 600, 400),
        _box_at(BLACK_CHARIOT_CLASS, 800, 400),
    ]
    v, r = validate_and_extract_board(collinear, shape, cfg)
    assert v.is_valid is False and r is None

    # 4. Diện tích nhỏ hơn min_area_px (50x50 = 2500 < 10000)
    too_small = [
        _box_at(RED_CHARIOT_CLASS, 400, 450, half=8),
        _box_at(RED_CHARIOT_CLASS, 450, 450, half=8),
        _box_at(BLACK_CHARIOT_CLASS, 400, 400, half=8),
        _box_at(BLACK_CHARIOT_CLASS, 450, 400, half=8),
    ]
    v, r = validate_and_extract_board(too_small, shape, cfg)
    assert v.is_valid is False and r is None
    assert "Diện tích" in v.reason

    # 5. 2 Xe cùng màu nằm chéo nhau (TL & BR là Đỏ, TR & BL là Đen)
    diagonal = [
        _box_at(RED_CHARIOT_CLASS, 300, 200),
        _box_at(RED_CHARIOT_CLASS, 900, 800),
        _box_at(BLACK_CHARIOT_CLASS, 900, 200),
        _box_at(BLACK_CHARIOT_CLASS, 300, 800),
    ]
    v, r = validate_and_extract_board(diagonal, shape, cfg)
    assert v.is_valid is False and r is None
    assert "chéo góc" in v.reason


def test_auto_calibration_loop_retry_live_drain_and_limits() -> None:
    valid_dets = [
        _box_at(BLACK_CHARIOT_CLASS, 300, 150),
        _box_at(BLACK_CHARIOT_CLASS, 900, 150),
        _box_at(RED_CHARIOT_CLASS, 900, 750),
        _box_at(RED_CHARIOT_CLASS, 300, 750),
    ]
    # Frame 1 thiếu Xe, Frame 2..4 bị xả buffer khi live, Frame 5 hợp lệ
    frames = [_make_encoded_frame(i, 1280, 960) for i in range(1, 7)]
    dets_by_id = {
        1: valid_dets[:3],  # thiếu 1 Xe đỏ
        2: valid_dets[:2],
        3: valid_dets[:2],
        4: valid_dets,
        5: valid_dets,
        6: valid_dets,
    }
    cap_live = _FakeVideoCapture(frames)
    detector = _GlobalGroundTruthTileDetector(dets_by_id)
    cfg = AutoInitConfig(
        max_attempts=5,
        retry_interval=0.0,
        drain_buffer_frames=2,
    )

    result, valid_frame = run_auto_calibration_loop(
        cap_live,
        detector,
        cfg,
        is_live_stream=True,
        no_gui=True,
    )
    assert result.attempts == 2
    assert cap_live.grab_calls == 2  # đã xả 2 frame cũ trong buffer sau lần thử #1
    assert valid_frame.shape == (960, 1280, 3)

    # Kiểm tra chạm max_attempts -> RuntimeError
    bad_frames = [_make_encoded_frame(1, 1280, 960) for _ in range(5)]
    cap_fail = _FakeVideoCapture(bad_frames)
    with pytest.raises(RuntimeError, match="sau 3 lần thử"):
        run_auto_calibration_loop(
            cap_fail,
            detector,
            AutoInitConfig(max_attempts=3, retry_interval=0.0),
            is_live_stream=False,
            no_gui=True,
        )

    # Kiểm tra chạm timeout_seconds -> TimeoutError
    class _SlowDetector:
        @property
        def name(self) -> str:
            return "YOLO"

        def detect(self, tile: np.ndarray) -> list[Detection]:
            time.sleep(0.03)
            return []

    cap_timeout = _FakeVideoCapture([np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(10)])
    with pytest.raises(TimeoutError, match="quá thời gian"):
        run_auto_calibration_loop(
            cap_timeout,
            _SlowDetector(),
            AutoInitConfig(timeout_seconds=0.05, retry_interval=0.0),
            is_live_stream=False,
            no_gui=True,
        )


def _board_to_global_detections(
    board: BoardMatrix,
    frame_corners: list[list[float]],
    orientation: str,
) -> list[Detection]:
    """Chiếu ngược bàn cờ 10x9 về tọa độ ảnh gốc 1920x1080 theo corners & orientation."""
    H, _ = get_homography_matrix(frame_corners, orientation)
    H_inv = np.linalg.inv(H)
    dets: list[Detection] = []
    for r in range(10):
        for c in range(9):
            piece = board[r][c]
            if piece is None:
                continue
            pt = np.array([[[c * 100.0, r * 100.0]]], dtype=np.float32)
            xy = cv2.perspectiveTransform(pt, H_inv)[0][0]
            dets.append(_box_at(piece, float(xy[0]), float(xy[1]), half=20.0, conf=0.95))
    return dets


def test_end_to_end_auto_recording_pipeline_headless_90cw_with_roi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clone_and_move,
) -> None:
    # Chặn mọi hàm GUI để chắc chắn --no-gui chạy hoàn toàn headless
    def _forbid_gui(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Không được gọi hàm OpenCV GUI ở chế độ --no-gui!")

    monkeypatch.setattr(cv2, "imshow", _forbid_gui)
    monkeypatch.setattr(cv2, "waitKey", _forbid_gui)
    monkeypatch.setattr(cv2, "destroyAllWindows", _forbid_gui)
    monkeypatch.setattr(cv2, "destroyWindow", _forbid_gui)

    # Bàn cờ đặt nằm ngang trong vùng giữa ảnh 1920x1080 (Đỏ bên phải -> suy ra 90_cw + red_at_bottom=True)
    # Lưu ý: với 90_cw, TR & BR là hàng 9 (Đỏ), TL & BL là hàng 0 (Đen)
    frame_corners = [[440.0, 200.0], [1160.0, 200.0], [1160.0, 840.0], [440.0, 840.0]]
    b0 = get_standard_initial_board(red_at_bottom=True)
    b1 = clone_and_move(b0, [((7, 7), (7, 4))])  # P2.5 (h2e2)
    b2 = clone_and_move(b1, [((0, 7), (2, 6))])  # M8+7 (h9g7)

    dets_b0 = _board_to_global_detections(b0, frame_corners, "90_cw")
    dets_b1 = _board_to_global_detections(b1, frame_corners, "90_cw")
    dets_b2 = _board_to_global_detections(b2, frame_corners, "90_cw")
    # Frame 1 bị che mất 1 Xe đỏ -> auto-init phải từ chối và chuyển sang frame 2
    dets_incomplete = [d for d in dets_b0 if d.cls_name != RED_CHARIOT_CLASS][:] + [
        d for d in dets_b0 if d.cls_name == RED_CHARIOT_CLASS
    ][:1]

    frames = [
        _make_encoded_frame(1, 1920, 1080),  # Frame 1: thiếu Xe -> bị từ chối
        _make_encoded_frame(2, 1920, 1080),  # Frame 2: đủ 4 Xe -> khóa ROI + khởi tạo bàn cờ
        _make_encoded_frame(3, 1920, 1080),  # Frame 3: Đỏ đi h2e2
        _make_encoded_frame(4, 1920, 1080),  # Frame 4: Đen đi h9g7
    ]
    detector = _GlobalGroundTruthTileDetector(
        {
            1: dets_incomplete,
            2: dets_b0,
            3: dets_b1,
            4: dets_b2,
        }
    )
    cap = _FakeVideoCapture(frames)

    log_path = tmp_path / "logs" / "auto_live.txt"
    saved_corners_path = tmp_path / "corners" / "auto_roi_corners.json"
    cfg = AppConfig(
        backend="yolo",
        source="dummy_stream.mp4",
        log_file=str(log_path),
        board=BoardConfig(stable_frames_required=1),
    )

    init_result, recorder = run_auto_recording_pipeline(
        cfg,
        auto_init_config=AutoInitConfig(window_size=640, overlap=0.25, max_attempts=5),
        detector=detector,
        no_gui=True,
        save_corners_path=saved_corners_path,
        cap=cap,
        is_live_stream=False,
    )

    assert init_result.attempts == 2
    assert init_result.orientation == "90_cw"
    assert init_result.red_at_bottom is True
    assert init_result.roi_mode == "square-crop"
    assert init_result.roi_size[0] == init_result.roi_size[1]
    assert saved_corners_path.exists()
    saved_json = json.loads(saved_corners_path.read_text(encoding="utf-8"))
    assert saved_json["image_size"] == list(init_result.roi_size)

    assert len(recorder.moves_history) == 2
    assert log_file_to_uci(log_path, show_corrections=False) == "h2e2 h9g7"


def test_roi_modes_square_crop_letterbox_tight_and_fallback() -> None:
    # Bàn cờ nằm ngang tỉ lệ ~2:1 (900x420) ở giữa khung Full HD 1920x1080
    chariots = [
        _box_at(BLACK_CHARIOT_CLASS, 500.0, 320.0, half=20.0),
        _box_at(BLACK_CHARIOT_CLASS, 500.0, 740.0, half=20.0),
        _box_at(RED_CHARIOT_CLASS, 1400.0, 320.0, half=20.0),
        _box_at(RED_CHARIOT_CLASS, 1400.0, 740.0, half=20.0),
    ]
    frame = np.full((1080, 1920, 3), 42, dtype=np.uint8)

    # 1. square-crop (trong biên 1080 -> không cần đệm viền, đầu ra đúng 1:1)
    v_sq, res_sq = validate_and_extract_board(
        chariots,
        frame.shape,
        AutoInitConfig(roi_mode="square-crop", roi_padding_ratio=0.05, roi_min_padding_px=20),
    )
    assert v_sq.is_valid and res_sq is not None
    assert res_sq.roi_mode == "square-crop"
    assert res_sq.roi_padding == (0, 0, 0, 0)
    assert res_sq.roi_size[0] == res_sq.roi_size[1]
    out_sq = apply_roi_transform(frame, res_sq.roi, res_sq.roi_padding)
    assert (out_sq.shape[1], out_sq.shape[0]) == res_sq.roi_size
    assert np.all(out_sq == 42)  # toàn bộ là pixel thật từ khung hình gốc

    # 2. letterbox (cắt sát rồi đệm viền xám (114, 114, 114) trên/dưới thành 1:1)
    v_lb, res_lb = validate_and_extract_board(
        chariots,
        frame.shape,
        AutoInitConfig(roi_mode="letterbox", roi_padding_ratio=0.05, roi_min_padding_px=20),
    )
    assert v_lb.is_valid and res_lb is not None
    assert res_lb.roi_mode == "letterbox"
    pad_top, pad_bottom, pad_left, pad_right = res_lb.roi_padding
    assert pad_top > 0 and pad_bottom > 0
    assert pad_left == 0 and pad_right == 0
    assert res_lb.roi_size[0] == res_lb.roi_size[1]
    out_lb = apply_roi_transform(frame, res_lb.roi, res_lb.roi_padding)
    assert (out_lb.shape[1], out_lb.shape[0]) == res_lb.roi_size
    assert tuple(int(c) for c in out_lb[0, 0]) == LETTERBOX_PAD_COLOR
    assert tuple(int(c) for c in out_lb[-1, -1]) == LETTERBOX_PAD_COLOR
    assert tuple(int(c) for c in out_lb[pad_top + 10, 10]) == (42, 42, 42)

    # Kiểm chứng Homography trên hệ tọa độ đã dịch bởi letterbox padding
    H_lb, _ = get_homography_matrix(res_lb.roi_corners, res_lb.orientation)
    rx1, ry1, _, _ = res_lb.roi
    lb_dets = [
        (
            d.cls_name,
            d.x1 - rx1 + pad_left,
            d.y1 - ry1 + pad_top,
            d.x2 - rx1 + pad_left,
            d.y2 - ry1 + pad_top,
            d.conf,
        )
        for d in res_lb.chariots
    ]
    board_lb = get_board_matrix(lb_dets, H_lb)
    assert board_lb[9][0] == RED_CHARIOT_CLASS
    assert board_lb[9][8] == RED_CHARIOT_CLASS
    assert board_lb[0][0] == BLACK_CHARIOT_CLASS
    assert board_lb[0][8] == BLACK_CHARIOT_CLASS

    # 3. tight (cắt sát chữ nhật, không đệm)
    v_tg, res_tg = validate_and_extract_board(
        chariots,
        frame.shape,
        AutoInitConfig(roi_mode="tight", roi_padding_ratio=0.05, roi_min_padding_px=20),
    )
    assert v_tg.is_valid and res_tg is not None
    assert res_tg.roi_mode == "tight"
    assert res_tg.roi_padding == (0, 0, 0, 0)
    assert res_tg.roi_size[0] > res_tg.roi_size[1]

    # 4. square-crop fallback khi chiều rộng bàn cờ vượt quá chiều cao khung hình gốc (1080)
    wide_chariots = [
        _box_at(BLACK_CHARIOT_CLASS, 300.0, 320.0, half=20.0),
        _box_at(BLACK_CHARIOT_CLASS, 300.0, 740.0, half=20.0),
        _box_at(RED_CHARIOT_CLASS, 1500.0, 320.0, half=20.0),
        _box_at(RED_CHARIOT_CLASS, 1500.0, 740.0, half=20.0),
    ]
    v_fb, res_fb = validate_and_extract_board(
        wide_chariots,
        frame.shape,
        AutoInitConfig(roi_mode="square-crop", roi_padding_ratio=0.07, roi_min_padding_px=40),
    )
    assert v_fb.is_valid and res_fb is not None
    _, fby1, _, fby2 = res_fb.roi
    fb_pt, fb_pb, fb_pl, fb_pr = res_fb.roi_padding
    assert fby1 == 0 and fby2 == 1080  # lấy trọn toàn bộ chiều cao ảnh gốc trước khi đệm phần dư
    assert fb_pt > 0 and fb_pb > 0 and fb_pl == 0 and fb_pr == 0
    assert res_fb.roi_size[0] == res_fb.roi_size[1]
    out_fb = apply_roi_transform(frame, res_fb.roi, res_fb.roi_padding)
    assert (out_fb.shape[1], out_fb.shape[0]) == res_fb.roi_size

    # 5. roi_mode không hợp lệ phải báo ValueError
    with pytest.raises(ValueError, match="roi_mode"):
        AutoInitConfig(roi_mode="stretch")
    with pytest.raises(ValueError, match="roi_mode"):
        compute_board_roi(chariots, 1920, 1080, roi_mode="stretch")


def test_end_to_end_auto_recording_pipeline_letterbox_mode(
    tmp_path: Path,
    clone_and_move,
) -> None:
    """Đảm bảo chế độ letterbox truyền roi_padding xuyên suốt từ auto-init tới MoveRecorder."""
    # Bàn cờ nằm ngang tỉ lệ ~2:1 (900x440) để chắc chắn sinh viền đệm trên/dưới
    frame_corners = [[460.0, 320.0], [1360.0, 320.0], [1360.0, 760.0], [460.0, 760.0]]
    b0 = get_standard_initial_board(red_at_bottom=True)
    b1 = clone_and_move(b0, [((7, 7), (7, 4))])  # h2e2
    b2 = clone_and_move(b1, [((0, 7), (2, 6))])  # h9g7

    dets_by_id = {
        1: _board_to_global_detections(b0, frame_corners, "90_cw"),
        2: _board_to_global_detections(b1, frame_corners, "90_cw"),
        3: _board_to_global_detections(b2, frame_corners, "90_cw"),
    }

    class _LetterboxAwareTileDetector:
        """Nhận biết cả tile sliding-window bình thường lẫn ảnh ROI đã có viền đệm letterbox."""

        def __init__(self) -> None:
            self.seen_shapes: list[tuple[int, int]] = []

        @property
        def name(self) -> str:
            return "YOLO"

        def detect(self, tile: np.ndarray) -> list[Detection]:
            h, w = tile.shape[:2]
            self.seen_shapes.append((w, h))
            # Tìm pixel thật đầu tiên không phải màu đệm LETTERBOX_PAD_COLOR
            non_pad = np.any(tile != np.array(LETTERBOX_PAD_COLOR, dtype=np.uint8), axis=2)
            ys, xs = np.where(non_pad)
            pad_top = int(ys.min())
            pad_left = int(xs.min())
            frame_id = int(tile[pad_top, pad_left, 0])
            # Tọa độ gốc lưu chính xác trong kênh 1 (x // 10) và kênh 2 (y // 10)
            wx1 = int(tile[pad_top, pad_left, 1]) * 10
            wy1 = int(tile[pad_top, pad_left, 2]) * 10
            inner_w = int(xs.max()) - pad_left + 1
            inner_h = int(ys.max()) - pad_top + 1
            wx2, wy2 = wx1 + inner_w, wy1 + inner_h

            results: list[Detection] = []
            for det in dets_by_id.get(frame_id, []):
                ix1 = max(det.x1, wx1)
                iy1 = max(det.y1, wy1)
                ix2 = min(det.x2, wx2)
                iy2 = min(det.y2, wy2)
                if (ix2 - ix1) >= 12.0 and (iy2 - iy1) >= 12.0:
                    results.append(
                        Detection(
                            det.cls_name,
                            ix1 - wx1 + pad_left,
                            iy1 - wy1 + pad_top,
                            ix2 - wx1 + pad_left,
                            iy2 - wy1 + pad_top,
                            det.conf,
                        )
                    )
            return results

    frames = [_make_encoded_frame(i, 1920, 1080) for i in (1, 2, 3)]
    detector = _LetterboxAwareTileDetector()
    cap = _FakeVideoCapture(frames)
    log_path = tmp_path / "logs" / "auto_letterbox.txt"

    init_result, recorder = run_auto_recording_pipeline(
        AppConfig(
            backend="yolo",
            source="dummy_lb.mp4",
            log_file=str(log_path),
            board=BoardConfig(stable_frames_required=1),
        ),
        auto_init_config=AutoInitConfig(
            window_size=640,
            overlap=0.25,
            roi_mode="letterbox",
            roi_padding_ratio=0.05,
            roi_min_padding_px=20,
        ),
        detector=detector,
        no_gui=True,
        cap=cap,
        is_live_stream=False,
    )

    assert init_result.roi_mode == "letterbox"
    assert any(init_result.roi_padding)
    assert init_result.roi_size[0] == init_result.roi_size[1]
    # 3 frame ở pha ghi biên bản phải nhận đúng ảnh vuông 1:1 kích thước roi_size
    assert detector.seen_shapes[-3:] == [init_result.roi_size] * 3
    assert len(recorder.moves_history) == 2
    assert log_file_to_uci(log_path, show_corrections=False) == "h2e2 h9g7"


def test_cli_auto_init_parser_and_auto_record_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = cli.build_record_parser("xiangqi-auto-record")
    help_text = parser.format_help()
    assert "--auto-init" in help_text
    assert "--window-size" in help_text
    assert "--overlap" in help_text
    assert "--roi-mode" in help_text
    assert "--motion-gate" in help_text
    assert "--no-motion-gate" in help_text
    assert "--max-init-attempts" in help_text
    assert "--init-timeout" in help_text
    assert "--retry-interval" in help_text

    captured: dict[str, Any] = {}

    def _fake_auto_pipeline(
        config: AppConfig,
        auto_init_config: AutoInitConfig | None = None,
        *,
        no_gui: bool = False,
        max_frames: int | None = None,
        save_corners_path: str | Path | None = None,
        **kwargs: Any,
    ):
        captured["config"] = config
        captured["auto_cfg"] = auto_init_config
        captured["no_gui"] = no_gui
        captured["max_frames"] = max_frames
        captured["save_corners_path"] = save_corners_path
        captured.update(kwargs)
        return None, None

    monkeypatch.setattr(cli, "run_auto_recording_pipeline", _fake_auto_pipeline)

    # Kiểm tra mặc định roi-mode=square-crop và roi-padding=0.07
    rc_default = cli.auto_record_cmd(
        [
            "--source",
            "http://127.0.0.1:5000/video_feed",
            "--log",
            str(tmp_path / "live_default.txt"),
            "--no-gui",
        ]
    )
    assert rc_default == 0
    assert captured["auto_cfg"].roi_mode == "square-crop"
    assert captured["auto_cfg"].roi_padding_ratio == pytest.approx(0.07)

    # Kiểm tra truyền đầy đủ cờ bao gồm --roi-mode letterbox
    rc = cli.auto_record_cmd(
        [
            "--source",
            "http://127.0.0.1:5000/video_feed",
            "--log",
            str(tmp_path / "live.txt"),
            "--window-size",
            "640",
            "--overlap",
            "0.30",
            "--roi-mode",
            "letterbox",
            "--max-init-attempts",
            "20",
            "--init-timeout",
            "15.5",
            "--retry-interval",
            "0.2",
            "--save-corners",
            str(tmp_path / "roi.json"),
            "--no-gui",
        ]
    )
    assert rc == 0
    assert captured["config"].source == "http://127.0.0.1:5000/video_feed"
    assert captured["auto_cfg"].window_size == 640
    assert captured["auto_cfg"].overlap == pytest.approx(0.30)
    assert captured["auto_cfg"].roi_mode == "letterbox"
    assert captured["auto_cfg"].max_attempts == 20
    assert captured["auto_cfg"].timeout_seconds == pytest.approx(15.5)
    assert captured["auto_cfg"].retry_interval == pytest.approx(0.2)
    assert captured["no_gui"] is True
    assert captured["save_corners_path"] == str(tmp_path / "roi.json")
