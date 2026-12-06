"""Unit tests cho tiến trình thử nghiệm độc lập xiangqi-live-test (stream.py + live_runner.py)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from xiangqi_recorder import cli
from xiangqi_recorder.board.geometry import get_homography_matrix
from xiangqi_recorder.board.notation import log_file_to_uci
from xiangqi_recorder.board.rules import BoardMatrix, get_standard_initial_board
from xiangqi_recorder.config import AppConfig, BoardConfig
from xiangqi_recorder.pipeline import live_runner
from xiangqi_recorder.pipeline.live_runner import (
    build_live_test_parser,
    run_live_test_pipeline,
)
from xiangqi_recorder.pipeline.runner import run_recording_pipeline
from xiangqi_recorder.pipeline.stream import (
    BoardMotionGate,
    LatestFrameGrabber,
    MotionGateConfig,
)
from xiangqi_recorder.recognition.base import Detection


class _PacedFakeCapture:
    """VideoCapture giả lập phát khung hình theo nhịp cố định để test LatestFrameGrabber."""

    def __init__(self, count: int, interval_sec: float = 0.005) -> None:
        self._count = count
        self._interval = interval_sec
        self._idx = 0
        self.released = False

    def isOpened(self) -> bool:
        return not self.released

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= self._count or self.released:
            return False, None
        frame_id = self._idx
        self._idx += 1
        frame = np.full((64, 64, 3), frame_id % 255, dtype=np.uint8)
        time.sleep(self._interval)
        return True, frame

    def release(self) -> None:
        self.released = True


def test_latest_frame_grabber_drops_stale_frames_and_returns_freshest() -> None:
    cap = _PacedFakeCapture(count=35, interval_sec=0.004)
    with LatestFrameGrabber(
        cap,
        auto_start=True,
        read_retry_sleep=0.001,
        max_consecutive_failures=2,
    ) as grabber:
        # Chờ luồng nền đọc nhiều khung hơn tốc độ consumer giả lập
        time.sleep(0.08)
        ok, frame, seq, _ = grabber.read_latest(last_seq=0, timeout=0.5)
        assert ok is True
        assert frame is not None
        assert seq >= 5
        assert grabber.dropped_frames >= 1

        # Consumer ngủ lâu (như đang chạy YOLO CPU), lần đọc kế tiếp phải nhảy thẳng tới khung mới nhất
        time.sleep(0.06)
        ok2, frame2, seq2, _ = grabber.read_latest(last_seq=seq, timeout=0.5)
        assert ok2 is True
        assert frame2 is not None
        assert seq2 > seq
        assert grabber.grab() in (True, False)

    assert cap.released is True


def _draw_synthetic_square_board_frame(
    *,
    outer_noise_seed: int = 0,
    inner_hand_pos: tuple[int, int] | None = None,
    moved_piece: bool = False,
) -> tuple[np.ndarray, list[list[float]]]:
    """Tạo ảnh square-crop 1000x1000 với bàn cờ nằm ngang ở dải giữa y=[300..700]."""
    frame = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    # Vùng ngoài bàn cờ (trên y < 200 và dưới y > 800): thay đổi mạnh khi outer_noise_seed đổi
    rng = np.random.default_rng(outer_noise_seed)
    if outer_noise_seed > 0:
        frame[0:190, :, :] = rng.integers(0, 255, size=(190, 1000, 3), dtype=np.uint8)
        frame[810:1000, :, :] = rng.integers(0, 255, size=(190, 1000, 3), dtype=np.uint8)

    # Vẽ mặt bàn cờ gỗ ở dải giữa [120..880] x [310..690]
    cv2.rectangle(frame, (100, 290), (900, 710), (140, 185, 220), -1)
    # Vẽ 1 quân cờ cố định bên trong bàn
    if not moved_piece:
        cv2.circle(frame, (300, 420), 26, (20, 20, 220), -1)
    else:
        cv2.circle(frame, (520, 560), 26, (20, 20, 220), -1)

    # Bàn tay di chuyển bên trong bàn cờ (nếu có)
    if inner_hand_pos is not None:
        hx, hy = inner_hand_pos
        cv2.rectangle(frame, (hx - 55, hy - 45), (hx + 55, hy + 45), (90, 125, 195), -1)

    corners = [[120.0, 310.0], [880.0, 310.0], [880.0, 690.0], [120.0, 690.0]]
    return frame, corners


def test_board_motion_gate_ignores_outer_motion_and_triggers_after_inner_settle() -> None:
    base_frame, corners = _draw_synthetic_square_board_frame(outer_noise_seed=1)
    H, _ = get_homography_matrix(corners, orientation="90_cw")
    gate = BoardMotionGate(
        H,
        MotionGateConfig(
            static_duration_sec=0.50,
            motion_area_percent=0.40,
            change_vs_eval_percent=0.25,
            confirm_detections=2,
            heartbeat_interval_sec=3.0,
            sample_interval_sec=0.0,
        ),
    )

    # 1. Khung đầu tiên -> INIT, kích hoạt YOLO ngay + còn 1 lượt confirm
    d0 = gate.evaluate(base_frame, now=0.0)
    assert d0.state == "INIT" and d0.should_detect is True
    d1 = gate.evaluate(base_frame, now=0.1)
    assert d1.state == "DETECT" and d1.reason == "confirm_pass" and d1.should_detect is True

    # 2. Chuyển động cực mạnh BÊN NGOÀI bàn cờ (tay gõ nhịp, người đi lại) -> phải IDLE, diff ~ 0%
    for step in range(1, 5):
        noisy_outer, _ = _draw_synthetic_square_board_frame(outer_noise_seed=100 + step)
        dec = gate.evaluate(noisy_outer, now=0.2 + step * 0.1)
        assert dec.state == "IDLE", f"Vùng ngoài không được kích hoạt MOVING: {dec}"
        assert dec.should_detect is False
        assert dec.diff_prev_pct == pytest.approx(0.0, abs=0.05)

    # 3. Tay di chuyển BÊN TRONG bàn cờ -> MOVING, KHÔNG chạy YOLO
    hand1, _ = _draw_synthetic_square_board_frame(outer_noise_seed=10, inner_hand_pos=(360, 460))
    hand2, _ = _draw_synthetic_square_board_frame(outer_noise_seed=11, inner_hand_pos=(460, 510))
    dm1 = gate.evaluate(hand1, now=1.0)
    dm2 = gate.evaluate(hand2, now=1.1)
    assert dm1.state == "MOVING" and dm1.should_detect is False
    assert dm2.state == "MOVING" and dm2.should_detect is False

    # 4. Rút tay ra sau khi đi quân -> đứng yên chưa đủ 0.50s -> SETTLING
    after_move, _ = _draw_synthetic_square_board_frame(outer_noise_seed=20, moved_piece=True)
    # Khung chuyển từ có tay sang hết tay vẫn tính là 1 nhịp đổi (MOVING)
    d_clear = gate.evaluate(after_move, now=1.2)
    assert d_clear.state == "MOVING" and d_clear.should_detect is False

    d_settle_1 = gate.evaluate(after_move, now=1.3)
    d_settle_2 = gate.evaluate(after_move, now=1.6)
    assert d_settle_1.state == "SETTLING" and d_settle_1.should_detect is False
    assert d_settle_2.state == "SETTLING" and d_settle_2.should_detect is False

    # 5. Đứng yên đủ >= 0.50s (từ 1.3 -> 1.85) -> kích hoạt YOLO + lượt confirm #2
    d_trig = gate.evaluate(after_move, now=1.85)
    assert d_trig.state == "DETECT"
    assert d_trig.reason == "settled_after_motion"
    assert d_trig.should_detect is True

    d_conf = gate.evaluate(after_move, now=2.00)
    assert d_conf.state == "DETECT"
    assert d_conf.reason == "confirm_pass"
    assert d_conf.should_detect is True

    # 6. Sau khi xác nhận xong -> trở về IDLE (bỏ qua YOLO) cho tới nhịp heartbeat (+3.0s)
    d_idle = gate.evaluate(after_move, now=2.50)
    assert d_idle.state == "IDLE" and d_idle.should_detect is False

    d_hb = gate.evaluate(after_move, now=5.10)
    assert d_hb.state == "DETECT"
    assert d_hb.reason == "heartbeat"
    assert d_hb.should_detect is True


def test_board_motion_gate_skips_yolo_when_hand_leaves_without_moving_piece() -> None:
    base_frame, corners = _draw_synthetic_square_board_frame(outer_noise_seed=1)
    H, _ = get_homography_matrix(corners, orientation="90_cw")
    gate = BoardMotionGate(
        H,
        MotionGateConfig(
            static_duration_sec=0.40,
            confirm_detections=1,
            heartbeat_interval_sec=0.0,
            sample_interval_sec=0.0,
        ),
    )

    assert gate.evaluate(base_frame, now=0.0).should_detect is True
    hand, _ = _draw_synthetic_square_board_frame(inner_hand_pos=(450, 500))
    assert gate.evaluate(hand, now=0.1).state == "MOVING"
    assert gate.evaluate(base_frame, now=0.2).state == "MOVING"
    assert gate.evaluate(base_frame, now=0.3).state == "SETTLING"
    # Đứng yên đủ 0.40s nhưng thế cờ giống hệt trước lúc có tay -> không tốn lượt YOLO
    d_same = gate.evaluate(base_frame, now=0.8)
    assert d_same.state == "IDLE"
    assert d_same.reason == "motion_without_board_change"
    assert d_same.should_detect is False


def _board_to_detections(
    board: BoardMatrix,
    corners: list[list[float]],
    orientation: str,
) -> list[Detection]:
    H, _ = get_homography_matrix(corners, orientation)
    H_inv = np.linalg.inv(H)
    dets: list[Detection] = []
    for r in range(10):
        for c in range(9):
            piece = board[r][c]
            if piece is None:
                continue
            pt = np.array([[[c * 100.0, r * 100.0]]], dtype=np.float32)
            xy = cv2.perspectiveTransform(pt, H_inv)[0][0]
            x, y = float(xy[0]), float(xy[1])
            dets.append(Detection(piece, x - 18.0, y - 18.0, x + 18.0, y + 18.0, 0.95))
    return dets


def test_live_test_pipeline_headless_records_moves_with_minimal_yolo_calls(
    tmp_path: Path,
    clone_and_move,
) -> None:
    """Chạy thử end-to-end headless: 60 khung hình (30 FPS) nhưng chỉ gọi YOLO lúc cần."""
    corners = [[120.0, 310.0], [880.0, 310.0], [880.0, 690.0], [120.0, 690.0]]
    corners_path = tmp_path / "corners.json"
    corners_path.write_text(
        '{"image_size": [1000, 1000], "corners": ' + str(corners) + "}",
        encoding="utf-8",
    )

    b0 = get_standard_initial_board(red_at_bottom=True)
    b1 = clone_and_move(b0, [((7, 7), (7, 4))])  # h2e2
    b2 = clone_and_move(b1, [((0, 7), (2, 6))])  # h9g7

    def _frame_with_tag(
        tag: int,
        *,
        outer_seed: int,
        hand_pos: tuple[int, int] | None = None,
        piece_pos: tuple[int, int] = (300, 420),
    ) -> np.ndarray:
        img, _ = _draw_synthetic_square_board_frame(
            outer_noise_seed=outer_seed,
            inner_hand_pos=hand_pos,
        )
        # Vẽ quân đánh dấu đổi pixel rõ rệt bên trong bàn cờ theo trạng thái
        cv2.circle(img, piece_pos, 26, (30, 220, 30), -1)
        # Lưu tag trạng thái vào 1 pixel ở góc (0, 0) ngoài bàn cờ để detector giả lập đọc
        img[0, 0, 0] = tag
        return img

    # Xây chuỗi 75 khung ở 30 FPS (2.5 giây):
    # - 0..14 (0.0 -> 0.5s): bàn đầu b0 + nhiễu ngoài bàn cờ liên tục
    # - 15..20: tay di chuyển đi nước 1
    # - 21..44 (0.7 -> 1.5s): đứng yên thế b1 + nhiễu ngoài bàn cờ
    # - 45..50: tay di chuyển đi nước 2
    # - 51..74 (1.7 -> 2.5s): đứng yên thế b2 + nhiễu ngoài bàn cờ
    frames: list[np.ndarray] = []
    for i in range(15):
        frames.append(_frame_with_tag(0, outer_seed=i + 1, piece_pos=(300, 420)))
    for i in range(6):
        frames.append(
            _frame_with_tag(
                0,
                outer_seed=20 + i,
                hand_pos=(320 + i * 30, 460),
                piece_pos=(300, 420),
            )
        )
    for i in range(24):
        frames.append(_frame_with_tag(1, outer_seed=40 + i, piece_pos=(500, 420)))
    for i in range(6):
        frames.append(
            _frame_with_tag(
                1,
                outer_seed=80 + i,
                hand_pos=(600 - i * 30, 520),
                piece_pos=(500, 420),
            )
        )
    for i in range(24):
        frames.append(_frame_with_tag(2, outer_seed=100 + i, piece_pos=(680, 560)))

    dets_by_tag = {
        0: _board_to_detections(b0, corners, "90_cw"),
        1: _board_to_detections(b1, corners, "90_cw"),
        2: _board_to_detections(b2, corners, "90_cw"),
    }

    class _TaggedDetector:
        @property
        def name(self) -> str:
            return "YOLO"

        def detect(self, frame: np.ndarray) -> list[Detection]:
            tag = int(frame[0, 0, 0])
            return dets_by_tag[tag]

    class _SeqCap:
        def __init__(self, seq: list[np.ndarray]) -> None:
            self._seq = seq
            self._idx = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx >= len(self._seq):
                return False, None
            f = self._seq[self._idx]
            self._idx += 1
            return True, f

        def release(self) -> None:
            pass

    log_path = tmp_path / "live_test_log.txt"
    cfg = AppConfig(
        backend="yolo",
        source="dummy.mkv",
        corners_file=str(corners_path),
        log_file=str(log_path),
        board=BoardConfig(orientation="90_cw", red_at_bottom=True),
    )

    _, recorder, stats = run_live_test_pipeline(
        cfg,
        auto_init=False,
        motion_gate_config=MotionGateConfig(
            static_duration_sec=0.30,
            confirm_detections=2,
            heartbeat_interval_sec=0.0,
            sample_interval_sec=0.0,
        ),
        detector=_TaggedDetector(),
        cap=_SeqCap(frames),
        use_grabber=False,
        no_gui=True,
    )

    assert stats.frames_processed == len(frames)
    # 75 khung hình nhưng chỉ gọi YOLO đúng ~6 lần (2 init + 2 nước 1 + 2 nước 2)
    assert stats.yolo_calls <= 8
    assert len(recorder.moves_history) == 2
    assert log_file_to_uci(log_path, show_corrections=False) == "h2e2 h9g7"


def test_live_test_cli_parser_and_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = build_live_test_parser()
    help_text = parser.format_help()
    assert "--static-duration" in help_text
    assert "--motion-threshold" in help_text
    assert "--confirm-detections" in help_text
    assert "--roi-mode" in help_text
    assert "--hide-mask-preview" in help_text

    captured: dict[str, Any] = {}

    def _fake_run(config: AppConfig, **kwargs: Any):
        captured["config"] = config
        captured.update(kwargs)
        return None, None, None

    monkeypatch.setattr(live_runner, "run_live_test_pipeline", _fake_run)

    rc = live_runner.main(
        [
            "--source",
            "http://127.0.0.1:5000/video_feed",
            "--log",
            str(tmp_path / "live.txt"),
            "--static-duration",
            "0.45",
            "--motion-threshold",
            "0.35",
            "--confirm-detections",
            "1",
            "--roi-mode",
            "square-crop",
            "--no-gui",
        ]
    )
    assert rc == 0
    assert captured["auto_init"] is True
    assert captured["motion_gate_config"].static_duration_sec == pytest.approx(0.45)
    assert captured["motion_gate_config"].motion_area_percent == pytest.approx(0.35)
    assert captured["motion_gate_config"].confirm_detections == 1
    assert captured["auto_init_config"].roi_mode == "square-crop"
    assert captured["no_gui"] is True


def test_main_runner_motion_gate_on_vs_off_side_by_side(
    tmp_path: Path,
    clone_and_move,
) -> None:
    """So sánh trực tiếp run_recording_pipeline ở chế độ motion_gate=True vs False trên cùng dữ liệu."""
    corners = [[120.0, 310.0], [880.0, 310.0], [880.0, 690.0], [120.0, 690.0]]
    corners_path = tmp_path / "corners.json"
    corners_path.write_text(
        '{"image_size": [1000, 1000], "corners": ' + str(corners) + "}",
        encoding="utf-8",
    )

    b0 = get_standard_initial_board(red_at_bottom=True)
    b1 = clone_and_move(b0, [((7, 7), (7, 4))])  # h2e2
    b2 = clone_and_move(b1, [((0, 7), (2, 6))])  # h9g7

    def _frame(
        tag: int,
        *,
        outer_seed: int,
        hand_pos: tuple[int, int] | None = None,
        piece_pos: tuple[int, int] = (300, 420),
    ) -> np.ndarray:
        img, _ = _draw_synthetic_square_board_frame(
            outer_noise_seed=outer_seed,
            inner_hand_pos=hand_pos,
        )
        cv2.circle(img, piece_pos, 26, (30, 220, 30), -1)
        img[0, 0, 0] = tag
        return img

    frames: list[np.ndarray] = []
    for i in range(15):
        frames.append(_frame(0, outer_seed=i + 1, piece_pos=(300, 420)))
    for i in range(6):
        frames.append(_frame(0, outer_seed=20 + i, hand_pos=(320 + i * 30, 460), piece_pos=(300, 420)))
    for i in range(24):
        frames.append(_frame(1, outer_seed=40 + i, piece_pos=(500, 420)))
    for i in range(6):
        frames.append(_frame(1, outer_seed=80 + i, hand_pos=(600 - i * 30, 520), piece_pos=(500, 420)))
    for i in range(24):
        frames.append(_frame(2, outer_seed=100 + i, piece_pos=(680, 560)))

    dets_by_tag = {
        0: _board_to_detections(b0, corners, "90_cw"),
        1: _board_to_detections(b1, corners, "90_cw"),
        2: _board_to_detections(b2, corners, "90_cw"),
    }

    class _CountingDetector:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self) -> str:
            return "YOLO"

        def detect(self, frame: np.ndarray) -> list[Detection]:
            self.calls += 1
            return dets_by_tag[int(frame[0, 0, 0])]

    class _SeqCap:
        def __init__(self, seq: list[np.ndarray]) -> None:
            self._seq = seq
            self._idx = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return 30.0
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                return 1000.0
            if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                return 1000.0
            return 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx >= len(self._seq):
                return False, None
            f = self._seq[self._idx]
            self._idx += 1
            return True, f

        def release(self) -> None:
            pass

    # 1. Chế độ mới: motion_gate=True trên pipeline chính run_recording_pipeline
    log_new = tmp_path / "main_motion_gate.txt"
    det_new = _CountingDetector()
    rec_new = run_recording_pipeline(
        AppConfig(
            backend="yolo",
            source="dummy.mkv",
            corners_file=str(corners_path),
            log_file=str(log_new),
            board=BoardConfig(orientation="90_cw", red_at_bottom=True, stable_frames_required=12),
        ),
        detector=det_new,
        no_gui=True,
        existing_cap=_SeqCap(frames),
        motion_gate=True,
        motion_gate_config=MotionGateConfig(
            static_duration_sec=0.30,
            confirm_detections=2,
            heartbeat_interval_sec=0.0,
            sample_interval_sec=0.0,
        ),
        use_grabber=False,
    )

    # 2. Chế độ cũ: motion_gate=False (continuous) trên cùng nguồn dữ liệu để đối chiếu song song
    log_old = tmp_path / "main_continuous.txt"
    det_old = _CountingDetector()
    rec_old = run_recording_pipeline(
        AppConfig(
            backend="yolo",
            source="dummy.mkv",
            corners_file=str(corners_path),
            log_file=str(log_old),
            board=BoardConfig(orientation="90_cw", red_at_bottom=True, stable_frames_required=5),
        ),
        detector=det_old,
        no_gui=True,
        existing_cap=_SeqCap(frames),
        motion_gate=False,
        use_grabber=False,
    )

    assert log_file_to_uci(log_new, show_corrections=False) == "h2e2 h9g7"
    assert log_file_to_uci(log_old, show_corrections=False) == "h2e2 h9g7"
    assert len(rec_new.moves_history) == len(rec_old.moves_history) == 2
    assert det_old.calls == len(frames)  # chế độ cũ gọi AI trên 100% khung hình (75 lần)
    assert det_new.calls <= 8  # chế độ mới chỉ gọi AI lúc bàn cờ đứng yên (~6 lần)


def test_main_cli_motion_gate_and_grabber_toggles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_auto(config: AppConfig, **kwargs: Any):
        captured.clear()
        captured["target"] = "auto"
        captured["config"] = config
        captured.update(kwargs)
        return None, None

    def _fake_record(config: AppConfig, **kwargs: Any):
        captured.clear()
        captured["target"] = "record"
        captured["config"] = config
        captured.update(kwargs)
        return None

    monkeypatch.setattr(cli, "run_auto_recording_pipeline", _fake_auto)
    monkeypatch.setattr(cli, "run_recording_pipeline", _fake_record)

    # 1. Mặc định không truyền cờ -> motion_gate=None, use_grabber=None (tự bật cho live stream)
    assert (
        cli.auto_record_cmd(
            [
                "--source",
                "http://127.0.0.1:5000/video_feed",
                "--log",
                str(tmp_path / "a.txt"),
                "--no-gui",
            ]
        )
        == 0
    )
    assert captured["target"] == "auto"
    assert captured["motion_gate"] is None
    assert captured["use_grabber"] is None
    assert captured["show_mask_preview"] is True

    # 2. Tắt MotionGate & Grabber bằng --no-motion-gate --no-grabber để chạy đối chiếu cách cũ
    assert (
        cli.auto_record_cmd(
            [
                "--source",
                "http://127.0.0.1:5000/video_feed",
                "--log",
                str(tmp_path / "b.txt"),
                "--no-motion-gate",
                "--no-grabber",
                "--no-gui",
            ]
        )
        == 0
    )
    assert captured["motion_gate"] is False
    assert captured["use_grabber"] is False

    # 3. Ép bật MotionGate trên xiangqi-record với thông số tinh chỉnh
    assert (
        cli.record_cmd(
            [
                "--source",
                "data/raw_videos/90_60.mkv",
                "--log",
                str(tmp_path / "c.txt"),
                "--motion-gate",
                "--use-grabber",
                "--static-duration",
                "0.40",
                "--motion-threshold",
                "0.35",
                "--confirm-detections",
                "1",
                "--hide-mask-preview",
                "--no-gui",
            ]
        )
        == 0
    )
    assert captured["target"] == "record"
    assert captured["motion_gate"] is True
    assert captured["use_grabber"] is True
    assert captured["motion_gate_config"].static_duration_sec == pytest.approx(0.40)
    assert captured["motion_gate_config"].motion_area_percent == pytest.approx(0.35)
    assert captured["motion_gate_config"].confirm_detections == 1
    assert captured["show_mask_preview"] is False

