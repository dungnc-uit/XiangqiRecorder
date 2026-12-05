"""Unit tests cho module cấu hình xiangqi_recorder.config."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from xiangqi_recorder.config import (
    AppConfig,
    AutoFixConfig,
    BoardConfig,
    load_config,
    load_corners,
    save_corners,
)


def test_load_default_config_without_file() -> None:
    cfg = load_config(None)
    assert isinstance(cfg, AppConfig)
    assert cfg.backend == "yolo"
    assert cfg.board.orientation == "90_cw"
    assert cfg.auto_fix.fix_init_board is True
    assert cfg.yolo.imgsz == 640
    assert cfg.ric_cnn.crop_box_size == 56


def test_load_project_default_yaml(project_root: Path) -> None:
    cfg_path = project_root / "configs" / "default.yaml"
    cfg = load_config(cfg_path)
    assert cfg.backend == "yolo"
    assert cfg.board.orientation == "90_cw"
    assert cfg.board.red_at_bottom is False
    assert cfg.board.stable_frames_required == 12
    assert cfg.yolo.model_path == "models/yolo/yolo_best_v3.pt"
    assert cfg.ric_cnn.hough.min_radius == 18
    assert cfg.ric_cnn.ellipse.max_aspect_ratio == 1.8


def test_load_config_custom_yaml(tmp_path: Path) -> None:
    yaml_file = tmp_path / "custom.yaml"
    yaml_file.write_text(
        """
backend: ric_cnn_ellipse
board:
  orientation: "0"
  red_at_bottom: true
  anchor_y: 0.6
auto_fix:
  fix_init_board: false
  fix_missing_pieces: true
""",
        encoding="utf-8",
    )
    cfg = load_config(yaml_file)
    assert cfg.backend == "ric_cnn_ellipse"
    assert cfg.board.orientation == "0"
    assert cfg.board.red_at_bottom is True
    assert cfg.board.anchor_y == pytest.approx(0.6)
    assert cfg.auto_fix.fix_init_board is False
    assert cfg.auto_fix.fix_missing_pieces is True
    assert cfg.auto_fix.fix_wrong_label_move is True


def test_load_config_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "list.yaml"
    bad_yaml.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_yaml)


def test_invalid_board_orientation_raises() -> None:
    with pytest.raises(ValueError):
        BoardConfig(orientation="180")


def test_auto_fix_config_dict_roundtrip() -> None:
    orig = AutoFixConfig(
        fix_init_board=False,
        fix_missing_pieces=True,
        fix_wrong_label_move=False,
        fix_multi_move_recovery=True,
    )
    d = orig.to_dict()
    assert AutoFixConfig.from_dict(d) == orig


def test_save_and_load_corners_roundtrip(tmp_path: Path) -> None:
    corners_path = tmp_path / "nested" / "corners.json"
    pts = [[10, 20], [500, 20], [500, 600], [10, 600]]
    save_corners(pts, corners_path)
    raw = json.loads(corners_path.read_text(encoding="utf-8"))
    assert raw == pts
    loaded = load_corners(corners_path)
    assert loaded == [[10.0, 20.0], [500.0, 20.0], [500.0, 600.0], [10.0, 600.0]]


def test_save_and_load_corners_with_image_size_same_resolution(tmp_path: Path) -> None:
    corners_path = tmp_path / "corners_with_size.json"
    pts = [[100, 120], [980, 120], [980, 960], [100, 960]]
    save_corners(pts, corners_path, image_size=(1080, 1080))

    raw = json.loads(corners_path.read_text(encoding="utf-8"))
    assert raw == {"corners": pts, "image_size": [1080, 1080]}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_corners(corners_path, target_image_size=(1080, 1080))

    assert caught == []
    assert loaded == [[100.0, 120.0], [980.0, 120.0], [980.0, 960.0], [100.0, 960.0]]


def test_load_corners_auto_scales_when_resolution_differs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corners_path = tmp_path / "corners_1080.json"
    pts = [[108, 216], [972, 216], [972, 864], [108, 864]]
    save_corners(pts, corners_path, image_size=(1080, 1080))

    # Scale từ 1080x1080 -> 640x640 (tỷ lệ 640/1080)
    scaled_square = load_corners(corners_path, target_image_size=(640, 640))
    ratio = 640.0 / 1080.0
    for orig_pt, scaled_pt in zip(pts, scaled_square):
        assert scaled_pt[0] == pytest.approx(orig_pt[0] * ratio)
        assert scaled_pt[1] == pytest.approx(orig_pt[1] * ratio)

    out = capsys.readouterr().out
    assert "1080x1080" in out
    assert "640x640" in out

    # Scale không vuông: 1080x1080 -> 1280x720
    scaled_rect = load_corners(corners_path, target_image_size=(1280, 720))
    for orig_pt, scaled_pt in zip(pts, scaled_rect):
        assert scaled_pt[0] == pytest.approx(orig_pt[0] * (1280.0 / 1080.0))
        assert scaled_pt[1] == pytest.approx(orig_pt[1] * (720.0 / 1080.0))


def test_load_legacy_corners_within_bounds_no_warning(tmp_path: Path) -> None:
    corners_path = tmp_path / "legacy_ok.json"
    pts = [[50, 40], [590, 40], [590, 600], [50, 600]]
    save_corners(pts, corners_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = load_corners(corners_path, target_image_size=(640, 640))

    assert caught == []
    assert loaded == [[50.0, 40.0], [590.0, 40.0], [590.0, 600.0], [50.0, 600.0]]


def test_load_legacy_corners_out_of_bounds_emits_warning(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corners_path = tmp_path / "legacy_1080.json"
    pts = [[100, 100], [980, 100], [980, 980], [100, 980]]
    save_corners(pts, corners_path)

    with pytest.warns(UserWarning, match="640x640"):
        loaded = load_corners(corners_path, target_image_size=(640, 640))

    # Vẫn trả nguyên tọa độ để không làm vỡ luồng chạy hiện có
    assert loaded == [[100.0, 100.0], [980.0, 100.0], [980.0, 980.0], [100.0, 980.0]]
    out = capsys.readouterr().out
    assert "[CẢNH BÁO]" in out
    assert "image_size" in out

    # Kiểm tra cả tọa độ âm ở file cũ
    neg_path = tmp_path / "legacy_neg.json"
    save_corners([[-5, 10], [500, 10], [500, 500], [10, 500]], neg_path)
    with pytest.warns(UserWarning, match="640x640"):
        load_corners(neg_path, target_image_size=(640, 640))


def test_corners_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_corners([[0, 0], [1, 1]], tmp_path / "bad.json")

    with pytest.raises(ValueError):
        save_corners(
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            tmp_path / "bad_size.json",
            image_size=(0, 640),
        )

    with pytest.raises(ValueError):
        save_corners(
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            tmp_path / "bad_neg_size.json",
            image_size=(-640, 640),
        )

    with pytest.raises(FileNotFoundError):
        load_corners(tmp_path / "nonexistent.json")

    bad_file = tmp_path / "bad_corners.json"
    bad_file.write_text("[[0, 0], [1, 1]]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_corners(bad_file)

    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text(
        json.dumps(
            {
                "corners": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "image_size": [640, -10],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_corners(bad_meta)

    valid_file = tmp_path / "valid.json"
    save_corners([[0, 0], [100, 0], [100, 100], [0, 100]], valid_file, image_size=(200, 200))
    with pytest.raises(ValueError):
        load_corners(valid_file, target_image_size=(0, 200))
