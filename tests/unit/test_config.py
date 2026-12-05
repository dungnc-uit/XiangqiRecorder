"""Unit tests cho module cấu hình xiangqi_recorder.config."""

from __future__ import annotations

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
    loaded = load_corners(corners_path)
    assert loaded == [[10.0, 20.0], [500.0, 20.0], [500.0, 600.0], [10.0, 600.0]]


def test_corners_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_corners([[0, 0], [1, 1]], tmp_path / "bad.json")

    with pytest.raises(FileNotFoundError):
        load_corners(tmp_path / "nonexistent.json")

    bad_file = tmp_path / "bad_corners.json"
    bad_file.write_text("[[0, 0], [1, 1]]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_corners(bad_file)
