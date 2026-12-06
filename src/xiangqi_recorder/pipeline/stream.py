"""Tiện ích luồng trực tiếp (Latest-Frame Grabber) và bộ lọc tĩnh theo vùng trong bàn cờ.

Module độc lập phục vụ thử nghiệm pipeline IP Camera độ trễ thấp:
- ``LatestFrameGrabber``: đọc khung hình trên luồng nền và luôn giữ 1 khung hình mới nhất
  để loại bỏ hoàn toàn hiện tượng tích tụ buffer TCP/FFmpeg (slow-motion -> nhảy cóc).
- ``BoardMotionGate``: chỉ theo dõi chuyển động bên trong tứ giác bàn cờ (qua phép chiếu
  Homography thu nhỏ + đặc trưng LAB kháng bóng đổ) để bỏ qua 100% chuyển động bên ngoài
  bàn cờ trên ảnh ``square-crop`` và chỉ kích hoạt YOLO khi bàn cờ vừa dừng chuyển động.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from xiangqi_recorder.constants import (
    GRID_CELL_SIZE,
    WARPED_BOARD_HEIGHT,
    WARPED_BOARD_WIDTH,
)
from xiangqi_recorder.preprocessing.static_scenes import (
    compute_changed_percent,
    extract_shadow_invariant_map,
)


class LatestFrameGrabber:
    """Bọc VideoCapture bằng luồng nền luôn đọc hết buffer và chỉ giữ khung hình mới nhất.

    Tương thích giao diện ``read()``, ``grab()``, ``get()``, ``isOpened()``, ``release()``
    nên có thể truyền trực tiếp vào ``run_auto_calibration_loop`` hoặc dùng ``read_latest()``.
    """

    def __init__(
        self,
        cap: Any,
        *,
        auto_start: bool = True,
        read_retry_sleep: float = 0.005,
        max_consecutive_failures: int = 30,
    ) -> None:
        self._cap = cap
        self._read_retry_sleep = read_retry_sleep
        self._max_consecutive_failures = max(1, max_consecutive_failures)

        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._latest_seq: int = 0
        self._latest_ts: float = 0.0
        self._last_consumed_seq: int = 0
        self._dropped_frames: int = 0
        self._total_frames_read: int = 0

        self._stop_event = threading.Event()
        self._ended = False
        self._released = False
        self._thread: threading.Thread | None = None

        if auto_start:
            self.start()

    @property
    def dropped_frames(self) -> int:
        """Số khung hình cũ bị ghi đè trước khi vòng xử lý chính kịp đọc."""
        with self._cond:
            return self._dropped_frames

    @property
    def total_frames_read(self) -> int:
        """Tổng số khung hình luồng nền đã đọc được từ camera."""
        with self._cond:
            return self._total_frames_read

    @property
    def ended(self) -> bool:
        with self._cond:
            return self._ended

    def start(self) -> LatestFrameGrabber:
        """Khởi động luồng đọc nền nếu chưa chạy."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="XiangqiLatestFrameGrabber",
            daemon=True,
        )
        self._thread.start()
        return self

    def _reader_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= self._max_consecutive_failures:
                    with self._cond:
                        self._ended = True
                        self._cond.notify_all()
                    break
                time.sleep(self._read_retry_sleep)
                continue

            consecutive_failures = 0
            now = time.perf_counter()
            with self._cond:
                if self._latest_seq > self._last_consumed_seq:
                    self._dropped_frames += 1
                self._latest_frame = frame
                self._latest_seq += 1
                self._latest_ts = now
                self._total_frames_read += 1
                self._cond.notify_all()

    def read_latest(
        self,
        last_seq: int = 0,
        timeout: float = 1.0,
    ) -> tuple[bool, np.ndarray | None, int, float]:
        """Chờ và trả về khung hình mới nhất có số thứ tự lớn hơn ``last_seq``."""
        deadline = time.perf_counter() + max(0.0, timeout)
        with self._cond:
            while (
                self._latest_seq <= last_seq
                and not self._ended
                and not self._stop_event.is_set()
            ):
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)

            if self._latest_frame is None or self._latest_seq <= last_seq:
                return False, None, self._latest_seq, self._latest_ts

            self._last_consumed_seq = self._latest_seq
            return True, self._latest_frame, self._latest_seq, self._latest_ts

    def read(self, timeout: float = 2.0) -> tuple[bool, np.ndarray | None]:
        """Giao diện tương thích cv2.VideoCapture.read(), luôn lấy khung mới nhất."""
        ok, frame, _, _ = self.read_latest(
            last_seq=self._last_consumed_seq,
            timeout=timeout,
        )
        return ok, frame

    def grab(self) -> bool:
        """No-op vì luồng nền đã liên tục xả buffer camera."""
        return not self.ended and not self._stop_event.is_set()

    def get(self, prop_id: int) -> float:
        if hasattr(self._cap, "get"):
            return float(self._cap.get(prop_id))
        return 0.0

    def isOpened(self) -> bool:
        return not self._released and bool(self._cap.isOpened())

    def stop(self) -> None:
        """Dừng luồng đọc nền (chưa giải phóng VideoCapture gốc)."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def release(self) -> None:
        """Dừng luồng đọc nền và giải phóng VideoCapture gốc."""
        self.stop()
        if not self._released:
            self._released = True
            self._cap.release()

    def __enter__(self) -> LatestFrameGrabber:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


@dataclass
class MotionGateConfig:
    """Tham số cấu hình cho bộ phát hiện trạng thái tĩnh trong vùng bàn cờ."""

    thumb_width: int = 180
    thumb_height: int = 200
    margin_cells: float = 0.55
    diff_threshold: int = 12
    motion_area_percent: float = 0.40
    change_vs_eval_percent: float = 0.25
    static_duration_sec: float = 0.50
    confirm_detections: int = 2
    max_extra_confirms: int = 2
    heartbeat_interval_sec: float = 3.0
    sample_interval_sec: float = 0.05

    def __post_init__(self) -> None:
        if self.thumb_width <= 0 or self.thumb_height <= 0:
            raise ValueError("thumb_width và thumb_height phải > 0.")
        if self.margin_cells < 0.0:
            raise ValueError("margin_cells phải >= 0.")
        if self.diff_threshold <= 0:
            raise ValueError("diff_threshold phải > 0.")
        if self.motion_area_percent < 0.0:
            raise ValueError("motion_area_percent phải >= 0.")
        if self.change_vs_eval_percent < 0.0:
            raise ValueError("change_vs_eval_percent phải >= 0.")
        if self.static_duration_sec < 0.0:
            raise ValueError("static_duration_sec phải >= 0.")
        if self.confirm_detections <= 0:
            raise ValueError("confirm_detections phải >= 1.")
        if self.max_extra_confirms < 0:
            raise ValueError("max_extra_confirms phải >= 0.")
        if self.heartbeat_interval_sec < 0.0:
            raise ValueError("heartbeat_interval_sec phải >= 0.")
        if self.sample_interval_sec < 0.0:
            raise ValueError("sample_interval_sec phải >= 0.")


@dataclass
class MotionGateDecision:
    """Kết quả đánh giá trạng thái bàn cờ tại một khung hình."""

    state: str  # "INIT" | "MOVING" | "SETTLING" | "DETECT" | "IDLE"
    should_detect: bool
    reason: str
    diff_prev_pct: float = 0.0
    diff_eval_pct: float = 0.0
    stable_elapsed: float = 0.0
    board_thumb: np.ndarray | None = None


def build_board_thumb_homography(
    H: np.ndarray,
    *,
    thumb_width: int = 180,
    thumb_height: int = 200,
    margin_cells: float = 0.55,
) -> np.ndarray:
    """Tạo ma trận Homography thu nhỏ ánh xạ CHỈ vùng bên trong bàn cờ (+ lề nhỏ) về ảnh nhỏ.

    Mọi vật thể nằm ngoài lưới 9x10 (+ ``margin_cells`` ô mỗi chiều) sẽ bị loại bỏ hoàn toàn
    khỏi vùng kiểm tra chuyển động.
    """
    margin_px = float(margin_cells) * float(GRID_CELL_SIZE)
    expanded_w = float(WARPED_BOARD_WIDTH) + 2.0 * margin_px
    expanded_h = float(WARPED_BOARD_HEIGHT) + 2.0 * margin_px
    sx = float(thumb_width) / expanded_w
    sy = float(thumb_height) / expanded_h

    scale_translate = np.array(
        [
            [sx, 0.0, margin_px * sx],
            [0.0, sy, margin_px * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return scale_translate @ np.asarray(H, dtype=np.float64)


class BoardMotionGate:
    """Bộ lọc chuyển động chỉ theo dõi bên trong tứ giác bàn cờ để kích hoạt YOLO khi tĩnh."""

    def __init__(
        self,
        H: np.ndarray,
        config: MotionGateConfig | None = None,
    ) -> None:
        self.config = config if config is not None else MotionGateConfig()
        self._H_thumb = build_board_thumb_homography(
            H,
            thumb_width=self.config.thumb_width,
            thumb_height=self.config.thumb_height,
            margin_cells=self.config.margin_cells,
        )

        self._prev_feat: np.ndarray | None = None
        self._last_eval_feat: np.ndarray | None = None
        self._last_sample_ts: float | None = None
        self._last_eval_ts: float | None = None
        self._stable_since: float | None = None
        self._has_motion: bool = False
        self._confirm_remaining: int = 0
        self._extra_confirms_used: int = 0
        self._last_thumb: np.ndarray | None = None
        self._last_decision = MotionGateDecision(
            state="INIT",
            should_detect=False,
            reason="chua_khoi_tao",
        )

    def update_homography(self, H: np.ndarray) -> None:
        """Cập nhật ma trận chiếu khi người dùng đổi hướng camera (phím 'o')."""
        self._H_thumb = build_board_thumb_homography(
            H,
            thumb_width=self.config.thumb_width,
            thumb_height=self.config.thumb_height,
            margin_cells=self.config.margin_cells,
        )
        self.reset()

    def reset(self) -> None:
        """Đặt lại trạng thái để buộc nhận diện lại ở khung hình kế tiếp."""
        self._prev_feat = None
        self._last_eval_feat = None
        self._last_sample_ts = None
        self._last_eval_ts = None
        self._stable_since = None
        self._has_motion = False
        self._confirm_remaining = 0
        self._extra_confirms_used = 0

    def request_force_detect(self) -> None:
        """Yêu cầu chạy YOLO xác nhận ngay ở chu kỳ kế tiếp (ví dụ phím 'd' hoặc còn candidate)."""
        if self._confirm_remaining <= 0:
            self._confirm_remaining = 1

    def request_extra_confirm_if_needed(self) -> bool:
        """Xin thêm 1 lượt YOLO xác nhận nếu lần nhận diện trước bị lệch nhẹ 1 quân."""
        if (
            self._confirm_remaining == 0
            and not self._has_motion
            and self._extra_confirms_used < self.config.max_extra_confirms
        ):
            self._extra_confirms_used += 1
            self._confirm_remaining = 1
            return True
        return False

    def extract_board_thumb(self, roi_frame: np.ndarray) -> np.ndarray:
        """Warp nhanh chỉ vùng bên trong bàn cờ về kích thước thumbnail."""
        return cv2.warpPerspective(
            roi_frame,
            self._H_thumb,
            (self.config.thumb_width, self.config.thumb_height),
        )

    def evaluate(
        self,
        roi_frame: np.ndarray,
        now: float | None = None,
    ) -> MotionGateDecision:
        """Đánh giá khung hình ROI hiện tại và quyết định có gọi YOLO hay không."""
        ts = time.perf_counter() if now is None else float(now)
        cfg = self.config

        # Bỏ qua bước tính LAB nếu gọi quá dày so với sample_interval_sec (trừ lần đầu tiên)
        if (
            self._prev_feat is not None
            and self._last_sample_ts is not None
            and cfg.sample_interval_sec > 0.0
            and (ts - self._last_sample_ts) < cfg.sample_interval_sec
        ):
            return MotionGateDecision(
                state=self._last_decision.state,
                should_detect=False,
                reason="throttled",
                diff_prev_pct=self._last_decision.diff_prev_pct,
                diff_eval_pct=self._last_decision.diff_eval_pct,
                stable_elapsed=(
                    ts - self._stable_since if self._stable_since is not None else 0.0
                ),
                board_thumb=self._last_thumb,
            )

        self._last_sample_ts = ts
        thumb = self.extract_board_thumb(roi_frame)
        self._last_thumb = thumb
        curr_feat = extract_shadow_invariant_map(thumb)

        # Khung hình đầu tiên: kích hoạt nhận diện ngay để khóa bàn cờ ban đầu
        if self._prev_feat is None:
            self._prev_feat = curr_feat
            self._last_eval_feat = curr_feat
            self._last_eval_ts = ts
            self._stable_since = ts
            self._has_motion = False
            self._confirm_remaining = max(0, cfg.confirm_detections - 1)
            self._extra_confirms_used = 0
            decision = MotionGateDecision(
                state="INIT",
                should_detect=True,
                reason="initial_frame",
                diff_prev_pct=0.0,
                diff_eval_pct=0.0,
                stable_elapsed=0.0,
                board_thumb=thumb,
            )
            self._last_decision = decision
            return decision

        diff_prev = compute_changed_percent(
            self._prev_feat,
            curr_feat,
            cfg.diff_threshold,
        )
        self._prev_feat = curr_feat

        diff_eval = (
            compute_changed_percent(self._last_eval_feat, curr_feat, cfg.diff_threshold)
            if self._last_eval_feat is not None
            else 100.0
        )

        # 1. Đang có chuyển động bên trong bàn cờ -> KHÔNG chạy YOLO
        if diff_prev > cfg.motion_area_percent:
            self._has_motion = True
            self._stable_since = None
            self._confirm_remaining = 0
            self._extra_confirms_used = 0
            decision = MotionGateDecision(
                state="MOVING",
                should_detect=False,
                reason="inner_board_motion",
                diff_prev_pct=diff_prev,
                diff_eval_pct=diff_eval,
                stable_elapsed=0.0,
                board_thumb=thumb,
            )
            self._last_decision = decision
            return decision

        # 2. Bên trong bàn cờ đang đứng yên
        if self._stable_since is None:
            self._stable_since = ts
        stable_elapsed = max(0.0, ts - self._stable_since)

        # 2a. Vừa có chuyển động trước đó -> chờ đủ static_duration_sec
        if self._has_motion:
            if stable_elapsed < cfg.static_duration_sec:
                decision = MotionGateDecision(
                    state="SETTLING",
                    should_detect=False,
                    reason="waiting_static_duration",
                    diff_prev_pct=diff_prev,
                    diff_eval_pct=diff_eval,
                    stable_elapsed=stable_elapsed,
                    board_thumb=thumb,
                )
                self._last_decision = decision
                return decision

            self._has_motion = False
            self._extra_confirms_used = 0
            if diff_eval >= cfg.change_vs_eval_percent:
                self._last_eval_feat = curr_feat
                self._last_eval_ts = ts
                self._confirm_remaining = max(0, cfg.confirm_detections - 1)
                decision = MotionGateDecision(
                    state="DETECT",
                    should_detect=True,
                    reason="settled_after_motion",
                    diff_prev_pct=diff_prev,
                    diff_eval_pct=diff_eval,
                    stable_elapsed=stable_elapsed,
                    board_thumb=thumb,
                )
                self._last_decision = decision
                return decision

            # Tay lướt qua bàn cờ rồi rút ra nhưng không có quân nào thay đổi vị trí
            self._last_eval_ts = ts
            decision = MotionGateDecision(
                state="IDLE",
                should_detect=False,
                reason="motion_without_board_change",
                diff_prev_pct=diff_prev,
                diff_eval_pct=diff_eval,
                stable_elapsed=stable_elapsed,
                board_thumb=thumb,
            )
            self._last_decision = decision
            return decision

        # 2b. Lượt YOLO xác nhận tiếp theo (confirm_detections >= 2)
        if self._confirm_remaining > 0:
            self._confirm_remaining -= 1
            self._last_eval_feat = curr_feat
            self._last_eval_ts = ts
            decision = MotionGateDecision(
                state="DETECT",
                should_detect=True,
                reason="confirm_pass",
                diff_prev_pct=diff_prev,
                diff_eval_pct=diff_eval,
                stable_elapsed=stable_elapsed,
                board_thumb=thumb,
            )
            self._last_decision = decision
            return decision

        # 2c. Nhịp kiểm tra an toàn định kỳ (heartbeat) khi đứng yên lâu
        if (
            cfg.heartbeat_interval_sec > 0.0
            and self._last_eval_ts is not None
            and (ts - self._last_eval_ts) >= cfg.heartbeat_interval_sec
        ):
            self._last_eval_feat = curr_feat
            self._last_eval_ts = ts
            decision = MotionGateDecision(
                state="DETECT",
                should_detect=True,
                reason="heartbeat",
                diff_prev_pct=diff_prev,
                diff_eval_pct=diff_eval,
                stable_elapsed=stable_elapsed,
                board_thumb=thumb,
            )
            self._last_decision = decision
            return decision

        # 2d. Đang tĩnh, không cần gọi YOLO -> giữ giao diện mượt ở FPS camera
        decision = MotionGateDecision(
            state="IDLE",
            should_detect=False,
            reason="static_idle",
            diff_prev_pct=diff_prev,
            diff_eval_pct=diff_eval,
            stable_elapsed=stable_elapsed,
            board_thumb=thumb,
        )
        self._last_decision = decision
        return decision
