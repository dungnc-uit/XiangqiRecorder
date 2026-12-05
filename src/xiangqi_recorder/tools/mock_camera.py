"""Máy chủ Flask giả lập IP Camera (MJPEG + Crop trực quan) dùng app factory create_app."""

from __future__ import annotations

import argparse
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

DEFAULT_VIDEO_PATH = "data/raw_videos/90_60.mkv"

CONTROL_PANEL_HTML = """
    <!DOCTYPE html>
    <html lang="vi">
    <head>
        <meta charset="UTF-8">
        <title>Virtual IP Camera + Crop</title>
        <style>
            body { font-family: sans-serif; background: #1a1a1a; color: #eee; margin: 20px; text-align: center; }
            .controls { margin-bottom: 15px; display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; align-items: center; }
            button, select, input { padding: 7px 12px; font-size: 14px; border-radius: 4px; border: 1px solid #444; background: #2c2c2c; color: #fff; }
            button { cursor: pointer; background: #3a6ea5; border: none; }
            button:hover { background: #4a82bd; }
            button.secondary { background: #555; }
            input[type="number"] { width: 70px; }
            .viewer-container { display: flex; justify-content: center; gap: 20px; flex-wrap: wrap; margin-top: 15px; }
            .panel { background: #252525; padding: 12px; border-radius: 8px; }
            .crop-wrapper { position: relative; display: inline-block; user-select: none; cursor: crosshair; }
            .crop-wrapper img { display: block; max-width: 640px; max-height: 480px; pointer-events: none; }
            #crop-box {
                position: absolute; border: 2px dashed #00ff88;
                background: rgba(0, 255, 136, 0.15); pointer-events: none; box-sizing: border-box;
            }
            .output-img { max-width: 480px; max-height: 480px; border: 2px solid #00ff88; }
        </style>
    </head>
    <body>
        <h2>Virtual IP Camera Control</h2>

        <div class="controls">
            <button onclick="sendCmd('play')">▶ Play</button>
            <button onclick="sendCmd('pause')">⏸ Pause</button>
            <button class="secondary" onclick="sendCmd('reset')">⏮ Reset Video</button>
            <span id="status" style="margin-left: 10px; color: #00ff88;">Trạng thái: WAITING</span>
        </div>

        <div class="controls">
            <label>Tỉ lệ:
                <select id="aspect-ratio" onchange="applyAspectRatioToInputs()">
                    <option value="free">Tự do</option>
                    <option value="1">1:1 (Vuông)</option>
                    <option value="1.3333">4:3</option>
                    <option value="1.7778">16:9</option>
                    <option value="0.75">3:4 (Dọc)</option>
                    <option value="0.5625">9:16 (Dọc)</option>
                </select>
            </label>
            <label>X: <input type="number" id="in-x" value="0" min="0" onchange="syncFromInputs()"></label>
            <label>Y: <input type="number" id="in-y" value="0" min="0" onchange="syncFromInputs()"></label>
            <label>Rộng (W): <input type="number" id="in-w" value="640" min="10" onchange="syncFromInputs('w')"></label>
            <label>Cao (H): <input type="number" id="in-h" value="480" min="10" onchange="syncFromInputs('h')"></label>
            <button onclick="applyCrop()">✂ Áp dụng Crop</button>
            <button class="secondary" onclick="resetCrop()">↺ Full màn hình</button>
        </div>

        <div class="viewer-container">
            <div class="panel">
                <h4>Khung hình gốc (Kéo chuột để chọn vùng)</h4>
                <div class="crop-wrapper" id="crop-wrapper">
                    <img id="raw-img" src="/raw_feed" />
                    <div id="crop-box"></div>
                </div>
            </div>
            <div class="panel">
                <h4>Luồng IP Camera đầu ra (/video_feed)</h4>
                <img class="output-img" src="/video_feed" />
            </div>
        </div>

        <script>
            let origW = 1920, origH = 1080;
            let crop = { x: 0, y: 0, w: 1920, h: 1080 };
            let isDragging = false, startX = 0, startY = 0;

            const wrapper = document.getElementById('crop-wrapper');
            const rawImg = document.getElementById('raw-img');
            const cropBox = document.getElementById('crop-box');

            async function init() {
                const res = await fetch('/api/info');
                const data = await res.json();
                origW = data.orig_w;
                origH = data.orig_h;
                crop = data.crop;
                document.getElementById('status').innerText = 'Trạng thái: ' + data.state;
                updateInputs();
                rawImg.onload = drawBox;
                setTimeout(drawBox, 300);
            }

            function getScale() {
                return {
                    sx: origW / (rawImg.clientWidth || 1),
                    sy: origH / (rawImg.clientHeight || 1)
                };
            }

            function updateInputs() {
                document.getElementById('in-x').value = Math.round(crop.x);
                document.getElementById('in-y').value = Math.round(crop.y);
                document.getElementById('in-w').value = Math.round(crop.w);
                document.getElementById('in-h').value = Math.round(crop.h);
            }

            function drawBox() {
                const { sx, sy } = getScale();
                cropBox.style.left = (crop.x / sx) + 'px';
                cropBox.style.top = (crop.y / sy) + 'px';
                cropBox.style.width = (crop.w / sx) + 'px';
                cropBox.style.height = (crop.h / sy) + 'px';
            }

            function getRatio() {
                const val = document.getElementById('aspect-ratio').value;
                return val === 'free' ? null : parseFloat(val);
            }

            function applyAspectRatioToInputs() {
                const ratio = getRatio();
                if (!ratio) return;
                crop.h = Math.min(origH - crop.y, Math.round(crop.w / ratio));
                crop.w = Math.round(crop.h * ratio);
                updateInputs();
                drawBox();
            }

            function syncFromInputs(changedField) {
                crop.x = parseInt(document.getElementById('in-x').value) || 0;
                crop.y = parseInt(document.getElementById('in-y').value) || 0;
                crop.w = parseInt(document.getElementById('in-w').value) || 10;
                crop.h = parseInt(document.getElementById('in-h').value) || 10;

                const ratio = getRatio();
                if (ratio) {
                    if (changedField === 'h') crop.w = Math.round(crop.h * ratio);
                    else crop.h = Math.round(crop.w / ratio);
                }
                updateInputs();
                drawBox();
            }

            wrapper.addEventListener('mousedown', (e) => {
                const rect = rawImg.getBoundingClientRect();
                const { sx, sy } = getScale();
                startX = (e.clientX - rect.left) * sx;
                startY = (e.clientY - rect.top) * sy;
                isDragging = true;
            });

            window.addEventListener('mousemove', (e) => {
                if (!isDragging) return;
                const rect = rawImg.getBoundingClientRect();
                const { sx, sy } = getScale();
                let currX = Math.max(0, Math.min(origW, (e.clientX - rect.left) * sx));
                let currY = Math.max(0, Math.min(origH, (e.clientY - rect.top) * sy));

                let w = Math.abs(currX - startX);
                let h = Math.abs(currY - startY);
                const ratio = getRatio();
                if (ratio) {
                    h = w / ratio;
                }

                let x = currX < startX ? startX - w : startX;
                let y = currY < startY ? startY - h : startY;

                crop = {
                    x: Math.max(0, Math.min(x, origW - 10)),
                    y: Math.max(0, Math.min(y, origH - 10)),
                    w: Math.max(10, Math.min(w, origW - Math.max(0, x))),
                    h: Math.max(10, Math.min(h, origH - Math.max(0, y)))
                };
                updateInputs();
                drawBox();
            });

            window.addEventListener('mouseup', () => {
                if (isDragging) {
                    isDragging = false;
                    applyCrop();
                }
            });

            async function applyCrop() {
                const res = await fetch('/api/crop', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(crop)
                });
                const data = await res.json();
                crop = data.crop;
                updateInputs();
                drawBox();
            }

            async function resetCrop() {
                const res = await fetch('/api/crop', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ reset: true })
                });
                const data = await res.json();
                crop = data.crop;
                updateInputs();
                drawBox();
            }

            async function sendCmd(cmd) {
                const res = await fetch('/control/' + cmd, { method: 'POST' });
                const data = await res.json();
                document.getElementById('status').innerText = 'Trạng thái: ' + data.state;
            }

            init();
        </script>
    </body>
    </html>
"""


class VirtualIPCamera:
    """Bộ phát video giả lập luồng IP Camera hỗ trợ Play/Pause/Reset và Crop trực tiếp."""

    def __init__(
        self,
        video_path: str | Path,
        *,
        start_thread: bool = True,
    ) -> None:
        self.video_path = str(video_path)
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Không thể mở video: {self.video_path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        if not self.fps or self.fps <= 0 or self.fps > 120:
            self.fps = 30.0
        self.frame_interval = 1.0 / self.fps

        self.lock = threading.Lock()
        self.state = "WAITING"  # WAITING | PLAYING | PAUSED | FINISHED

        ret, frame = self.cap.read()
        if not ret:
            self.cap.release()
            raise ValueError("Video rỗng, không đọc được khung hình đầu tiên.")

        self.orig_h, self.orig_w = frame.shape[:2]
        self.raw_frame = frame
        self.crop = {"x": 0, "y": 0, "w": self.orig_w, "h": self.orig_h}

        self.raw_jpeg = self._encode_jpeg(frame)
        self.cropped_jpeg = self.raw_jpeg

        self.running = start_thread
        self.thread: threading.Thread | None = None
        if start_thread:
            self.thread = threading.Thread(target=self._update_loop, daemon=True)
            self.thread.start()

    def _encode_jpeg(self, frame: np.ndarray) -> bytes | None:
        ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return buffer.tobytes() if ret else None

    def _apply_crop_and_encode(self, frame: np.ndarray) -> bytes | None:
        x = self.crop["x"]
        y = self.crop["y"]
        w = self.crop["w"]
        h = self.crop["h"]
        cropped = frame[y : y + h, x : x + w]
        return self._encode_jpeg(cropped)

    def _update_loop(self) -> None:
        while self.running:
            start_time = time.time()

            with self.lock:
                current_state = self.state

            if current_state == "PLAYING":
                ret, frame = self.cap.read()
                if ret:
                    raw_jpg = self._encode_jpeg(frame)
                    with self.lock:
                        self.raw_frame = frame
                        self.raw_jpeg = raw_jpg
                        self.cropped_jpeg = self._apply_crop_and_encode(frame)
                else:
                    with self.lock:
                        self.state = "FINISHED"
                    print(">>> Đã phát hết video. Camera giữ nguyên khung hình cuối.")

            elapsed = time.time() - start_time
            sleep_time = max(0.0, self.frame_interval - elapsed)
            time.sleep(sleep_time)

    def stop(self) -> None:
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()

    def get_cropped_frame(self) -> bytes | None:
        with self.lock:
            return self.cropped_jpeg

    def get_raw_frame(self) -> bytes | None:
        with self.lock:
            return self.raw_jpeg

    def set_crop(self, x: int, y: int, w: int, h: int) -> dict[str, int]:
        with self.lock:
            x = max(0, min(int(x), self.orig_w - 10))
            y = max(0, min(int(y), self.orig_h - 10))
            w = max(10, min(int(w), self.orig_w - x))
            h = max(10, min(int(h), self.orig_h - y))

            self.crop = {"x": x, "y": y, "w": w, "h": h}
            self.cropped_jpeg = self._apply_crop_and_encode(self.raw_frame)
            return dict(self.crop)

    def reset_crop(self) -> dict[str, int]:
        return self.set_crop(0, 0, self.orig_w, self.orig_h)

    def play(self) -> str:
        with self.lock:
            if self.state in ("WAITING", "PAUSED"):
                self.state = "PLAYING"
            return self.state

    def pause(self) -> str:
        with self.lock:
            if self.state == "PLAYING":
                self.state = "PAUSED"
            return self.state

    def reset(self) -> str:
        with self.lock:
            self.state = "WAITING"
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if ret:
                self.raw_frame = frame
                self.raw_jpeg = self._encode_jpeg(frame)
                self.cropped_jpeg = self._apply_crop_and_encode(frame)
            return self.state


def create_app(
    video_path: str | Path | None = None,
    *,
    camera: Any | None = None,
) -> Flask:
    """App factory tạo ứng dụng Flask cho Virtual IP Camera (an toàn khi import/test)."""
    app = Flask(__name__)

    if camera is None:
        if video_path is None:
            raise ValueError("Cần truyền 'video_path' hoặc đối tượng 'camera'.")
        camera = VirtualIPCamera(video_path)

    app.config["CAMERA"] = camera

    def generate_mjpeg(use_raw: bool = False) -> Iterator[bytes]:
        while True:
            frame_bytes = (
                camera.get_raw_frame() if use_raw else camera.get_cropped_frame()
            )
            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            time.sleep(camera.frame_interval)

    @app.route("/video_feed")
    def video_feed() -> Response:
        return Response(
            generate_mjpeg(use_raw=False),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/raw_feed")
    def raw_feed() -> Response:
        return Response(
            generate_mjpeg(use_raw=True),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/api/info")
    def api_info() -> Response:
        return jsonify(
            {
                "orig_w": camera.orig_w,
                "orig_h": camera.orig_h,
                "state": camera.state,
                "crop": camera.crop,
            }
        )

    @app.route("/api/crop", methods=["POST"])
    def api_crop() -> Response:
        data = request.get_json() or {}
        if data.get("reset"):
            crop = camera.reset_crop()
        else:
            crop = camera.set_crop(data["x"], data["y"], data["w"], data["h"])
        return jsonify({"crop": crop})

    @app.route("/control/<action>", methods=["POST"])
    def control(action: str):
        if action == "play":
            state = camera.play()
        elif action == "pause":
            state = camera.pause()
        elif action == "reset":
            state = camera.reset()
        else:
            return jsonify({"error": "Invalid action"}), 400
        return jsonify({"state": state})

    @app.route("/")
    def index() -> str:
        return CONTROL_PANEL_HTML

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xiangqi-mock-cam",
        description="Khởi chạy máy chủ giả lập IP Camera MJPEG từ file video.",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=DEFAULT_VIDEO_PATH,
        help=f"Đường dẫn file video phát giả lập (mặc định: {DEFAULT_VIDEO_PATH}).",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = create_app(video_path=args.video)
    print(f"Bảng điều khiển: http://127.0.0.1:{args.port}/")
    print(f"URL Camera IP:   http://127.0.0.1:{args.port}/video_feed")
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        cam = app.config.get("CAMERA")
        if hasattr(cam, "stop"):
            cam.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
