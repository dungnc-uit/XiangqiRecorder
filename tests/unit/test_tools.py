"""Unit tests cho nhóm công cụ phụ trợ xiangqi_recorder.tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xiangqi_recorder.board.notation import save_uci_to_log_file
from xiangqi_recorder.tools.calibrate_board import build_parser as build_calibrate_parser
from xiangqi_recorder.tools.evaluate_log import main as evaluate_main
from xiangqi_recorder.tools.label_crop_adjust import (
    convert_yolo_label_lines,
    convert_yolo_labels,
)
from xiangqi_recorder.tools.label_sync import copy_and_fix_json
from xiangqi_recorder.tools.mock_camera import create_app


class _FakeCamera:
    """Đối tượng camera giả lập phục vụ kiểm thử Flask app không cần mở file video."""

    def __init__(self, orig_w: int = 1920, orig_h: int = 1080) -> None:
        self.orig_w = orig_w
        self.orig_h = orig_h
        self.state = "WAITING"
        self.crop = {"x": 0, "y": 0, "w": orig_w, "h": orig_h}
        self.frame_interval = 0.01

    def get_raw_frame(self) -> bytes:
        return b"raw-jpeg-bytes"

    def get_cropped_frame(self) -> bytes:
        return b"cropped-jpeg-bytes"

    def set_crop(self, x: int, y: int, w: int, h: int) -> dict[str, int]:
        self.crop = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        return dict(self.crop)

    def reset_crop(self) -> dict[str, int]:
        self.crop = {"x": 0, "y": 0, "w": self.orig_w, "h": self.orig_h}
        return dict(self.crop)

    def play(self) -> str:
        self.state = "PLAYING"
        return self.state

    def pause(self) -> str:
        self.state = "PAUSED"
        return self.state

    def reset(self) -> str:
        self.state = "WAITING"
        return self.state


def test_copy_and_fix_json_updates_path_and_strips_image_data(tmp_path: Path) -> None:
    src = tmp_path / "frame_001.json"
    dst = tmp_path / "frame_002.json"
    src.write_text(
        json.dumps(
            {
                "imagePath": "frame_001.jpg",
                "imageData": "BASE64_HUGE_PAYLOAD",
                "shapes": [{"label": "Red-Cannon", "points": [[10, 20]]}],
            }
        ),
        encoding="utf-8",
    )

    assert copy_and_fix_json(src, dst, "frame_002.jpg") is True
    out = json.loads(dst.read_text(encoding="utf-8"))
    assert out["imagePath"] == "frame_002.jpg"
    assert out["imageData"] is None
    assert out["shapes"][0]["label"] == "Red-Cannon"


def test_convert_yolo_labels_center_square_crop(tmp_path: Path) -> None:
    # Ảnh 1920x1080 cắt tâm 1080x1080 -> offset_x = 420
    # Box ở giữa ảnh (x=0.5, w=0.1) -> new_x = 0.5, new_w = 192/1080 = 0.177778
    # Box ngoài lề trái (x=0.05) -> bị loại bỏ
    lines = [
        "8 0.500000 0.500000 0.100000 0.100000",
        "1 0.050000 0.500000 0.050000 0.050000",
    ]
    converted = convert_yolo_label_lines(lines, orig_w=1920, orig_h=1080)
    assert len(converted) == 1
    parts = converted[0].split()
    assert parts[0] == "8"
    assert float(parts[1]) == pytest.approx(0.5, abs=1e-5)
    assert float(parts[3]) == pytest.approx(192.0 / 1080.0, abs=1e-5)

    in_dir = tmp_path / "lbl_in"
    out_dir = tmp_path / "lbl_out"
    in_dir.mkdir()
    (in_dir / "classes.txt").write_text("Black-Cannon\n", encoding="utf-8")
    (in_dir / "f1.txt").write_text("\n".join(lines), encoding="utf-8")

    written = convert_yolo_labels(in_dir, out_dir)
    assert [p.name for p in written] == ["f1.txt"]


def test_evaluate_log_cli_exact_and_strict_mismatch(tmp_path: Path) -> None:
    uci_path = tmp_path / "baseline.txt"
    uci_path.write_text("h2e2 h9g7 h0g2\n", encoding="utf-8")

    good_log = tmp_path / "good.txt"
    save_uci_to_log_file("h2e2 h9g7 h0g2", good_log)
    assert evaluate_main(["--uci", str(uci_path), "--log", str(good_log), "--strict"]) == 0

    bad_log = tmp_path / "bad.txt"
    save_uci_to_log_file("h2e2 b9c7 h0g2", bad_log)
    assert evaluate_main(["--uci", str(uci_path), "--log", str(bad_log), "--strict"]) == 1


def test_mock_camera_flask_app_factory_endpoints() -> None:
    cam = _FakeCamera(orig_w=1280, orig_h=720)
    app = create_app(camera=cam)
    client = app.test_client()

    resp_idx = client.get("/")
    assert resp_idx.status_code == 200
    assert "Virtual IP Camera Control" in resp_idx.get_data(as_text=True)

    info = client.get("/api/info").get_json()
    assert info == {
        "orig_w": 1280,
        "orig_h": 720,
        "state": "WAITING",
        "crop": {"x": 0, "y": 0, "w": 1280, "h": 720},
    }

    crop_res = client.post(
        "/api/crop", json={"x": 100, "y": 50, "w": 640, "h": 640}
    ).get_json()
    assert crop_res["crop"] == {"x": 100, "y": 50, "w": 640, "h": 640}

    reset_crop = client.post("/api/crop", json={"reset": True}).get_json()
    assert reset_crop["crop"] == {"x": 0, "y": 0, "w": 1280, "h": 720}

    assert client.post("/control/play").get_json()["state"] == "PLAYING"
    assert client.post("/control/pause").get_json()["state"] == "PAUSED"
    assert client.post("/control/reset").get_json()["state"] == "WAITING"
    assert client.post("/control/unknown").status_code == 400


def test_calibrate_board_cli_parser() -> None:
    args = build_calibrate_parser().parse_args(
        [
            "--model",
            "models/yolo/best.pt",
            "--source",
            "data/dataset/images",
            "--corners",
            "configs/corners/board_corners.json",
            "--orientation",
            "90_cw",
            "--reselect",
        ]
    )
    assert args.model == "models/yolo/best.pt"
    assert args.orientation == "90_cw"
    assert args.reselect is True
