"""Unit tests cho công cụ chạy kịch bản benchmark tự động (run_scenarios.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xiangqi_recorder.board.notation import save_uci_to_log_file
from xiangqi_recorder.config import AppConfig
from xiangqi_recorder.tools import run_scenarios as rs
from xiangqi_recorder.tools.run_scenarios import (
    ScenarioSpec,
    build_scenario_config,
    export_json_report,
    export_markdown_report,
    format_summary_table,
    load_scenarios,
    run_single_scenario,
)


def test_load_scenarios_from_example_yaml(project_root: Path) -> None:
    example_path = project_root / "configs" / "scenarios.example.yaml"
    scenarios = load_scenarios(example_path)
    assert len(scenarios) == 3
    assert scenarios[0].name == "demo_yolo_90cw_static"
    assert scenarios[0].backend == "yolo"
    assert scenarios[0].uci_log == "data/raw_videos/base_line_log/90_60_uci_log.txt"
    assert scenarios[1].backend == "ric_cnn_ellipse"
    assert scenarios[2].backend == "ric_cnn_hough"
    assert scenarios[2].uci_log == "data/raw_videos/base_line_log/0_45_uci_log.txt"


def test_load_scenarios_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_scenarios(tmp_path / "missing.yaml")

    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("scenarios: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="không chứa kịch bản"):
        load_scenarios(empty_file)

    missing_field = tmp_path / "missing_field.yaml"
    missing_field.write_text(
        """
scenarios:
  - name: "bad"
    backend: "yolo"
    source: "data/imgs"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="uci_log"):
        load_scenarios(missing_field)

    dup_name = tmp_path / "dup.yaml"
    dup_name.write_text(
        """
scenarios:
  - name: "same"
    backend: "yolo"
    source: "a"
    corners: "c.json"
    uci_log: "base.txt"
  - name: "same"
    backend: "yolo"
    source: "b"
    corners: "c.json"
    uci_log: "base.txt"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Trùng tên kịch bản"):
        load_scenarios(dup_name)

    with pytest.raises(ValueError, match="uci_log"):
        ScenarioSpec(
            name="missing_baseline",
            backend="yolo",
            source="src",
            corners="c.json",
        )

    with pytest.raises(ValueError, match="orientation"):
        ScenarioSpec(
            name="bad_orient",
            backend="yolo",
            source="src",
            corners="c.json",
            uci_log="base.txt",
            orientation="180",
        )

    with pytest.raises(ValueError, match="min_accuracy"):
        ScenarioSpec(
            name="bad_acc",
            backend="yolo",
            source="src",
            corners="c.json",
            uci_log="base.txt",
            min_accuracy=150.0,
        )


def test_build_scenario_config_does_not_mutate_base(tmp_path: Path) -> None:
    base = AppConfig()
    spec = ScenarioSpec(
        name="cnn_case",
        backend="ric-cnn-ellipse",
        source=str(tmp_path / "imgs"),
        corners=str(tmp_path / "corners.json"),
        uci_log=str(tmp_path / "base_uci.txt"),
        orientation="0",
        red_at_bottom=True,
        model="models/ric_cnn/custom.pth",
        conf=0.72,
        anchor_x=0.48,
        anchor_y=0.56,
        stable_frames=8,
    )
    cfg = build_scenario_config(spec, base_config=base)

    assert cfg.backend == "ric_cnn_ellipse"
    assert cfg.board.orientation == "0"
    assert cfg.board.red_at_bottom is True
    assert cfg.board.anchor_x == pytest.approx(0.48)
    assert cfg.board.anchor_y == pytest.approx(0.56)
    assert cfg.board.stable_frames_required == 8
    assert cfg.ric_cnn.model_path == "models/ric_cnn/custom.pth"
    assert cfg.ric_cnn.conf_threshold == pytest.approx(0.72)
    assert cfg.log_file.endswith("cnn_case.txt")

    # Cấu hình gốc phải giữ nguyên
    assert base.backend == "yolo"
    assert base.board.orientation == "90_cw"
    assert base.board.red_at_bottom is False


def test_run_single_scenario_pass_fail_file_baseline_and_error(tmp_path: Path) -> None:
    expected = "h2e2 h9g7 h0g2 i9h9"
    uci_file = tmp_path / "0_45_uci_log.txt"
    uci_file.write_text(expected, encoding="utf-8")
    called_flags: list[bool] = []

    def _mock_pipeline_exact(config: AppConfig, *, no_gui: bool = False, max_frames=None):
        called_flags.append(no_gui)
        save_uci_to_log_file(
            expected,
            config.log_file,
            red_at_bottom=config.board.red_at_bottom,
        )

    pass_spec = ScenarioSpec(
        name="exact_match",
        backend="yolo",
        source=str(tmp_path / "imgs"),
        corners=str(tmp_path / "corners.json"),
        uci_log=str(uci_file),
        log=str(tmp_path / "logs" / "exact.txt"),
    )
    res_pass = run_single_scenario(pass_spec, pipeline_fn=_mock_pipeline_exact)
    assert called_flags == [True]
    assert res_pass.status == "PASS"
    assert res_pass.uci_log == str(uci_file)
    assert res_pass.accuracy == pytest.approx(100.0)
    assert res_pass.matched_moves == 4
    assert res_pass.total_moves == 4
    assert res_pass.errors == []

    # Kiểm tra ngưỡng accuracy (2/4 = 50%) và thẻ sửa lỗi
    def _mock_pipeline_partial(config: AppConfig, *, no_gui: bool = False, max_frames=None):
        assert no_gui is True
        save_uci_to_log_file(
            "h2e2 h9g7",
            config.log_file,
            red_at_bottom=config.board.red_at_bottom,
        )
        p = Path(config.log_file)
        text = p.read_text(encoding="utf-8").replace("P2.5", "P2.5 [SỬA NHÃN: Red-Soldier -> Red-Cannon]")
        p.write_text(text, encoding="utf-8")

    partial_spec = ScenarioSpec(
        name="partial_match",
        backend="ric-cnn-hough",
        source=str(tmp_path / "imgs"),
        corners=str(tmp_path / "corners.json"),
        uci_log=str(uci_file),
        log=str(tmp_path / "logs" / "partial.txt"),
    )
    res_fail = run_single_scenario(
        partial_spec,
        default_min_accuracy=80.0,
        pipeline_fn=_mock_pipeline_partial,
    )
    assert res_fail.status == "FAIL"
    assert res_fail.matched_moves == 2
    assert res_fail.total_moves == 4
    assert res_fail.accuracy == pytest.approx(50.0)
    assert len(res_fail.errors) == 2
    assert len(res_fail.correction_notes) == 1

    res_relaxed = run_single_scenario(
        partial_spec,
        default_min_accuracy=50.0,
        pipeline_fn=_mock_pipeline_partial,
    )
    assert res_relaxed.status == "PASS"

    # Kiểm tra tương thích ngược với trường baseline_uci cũ dạng chuỗi inline
    legacy_spec = ScenarioSpec(
        name="legacy_inline",
        backend="yolo",
        source=str(tmp_path / "imgs"),
        corners=str(tmp_path / "corners.json"),
        baseline_uci=expected,
        log=str(tmp_path / "logs" / "legacy.txt"),
    )
    res_legacy = run_single_scenario(legacy_spec, pipeline_fn=_mock_pipeline_exact)
    assert res_legacy.status == "PASS"

    # Kiểm tra uci_log trỏ tới file không tồn tại -> ERROR với FileNotFoundError
    missing_uci_spec = ScenarioSpec(
        name="missing_uci",
        backend="yolo",
        source=str(tmp_path / "imgs"),
        corners=str(tmp_path / "corners.json"),
        uci_log=str(tmp_path / "khong_ton_tai_uci.txt"),
        log=str(tmp_path / "logs" / "missing.txt"),
    )
    res_missing = run_single_scenario(missing_uci_spec, pipeline_fn=_mock_pipeline_exact)
    assert res_missing.status == "ERROR"
    assert res_missing.error_message is not None
    assert "FileNotFoundError" in res_missing.error_message

    # Kiểm tra lỗi ngoại lệ từ pipeline không làm sập toàn bộ batch
    def _mock_pipeline_boom(config: AppConfig, *, no_gui: bool = False, max_frames=None):
        raise RuntimeError("Không tìm thấy file trọng số giả lập")

    err_spec = ScenarioSpec(
        name="broken_case",
        backend="yolo",
        source=str(tmp_path / "missing"),
        corners=str(tmp_path / "corners.json"),
        uci_log=str(uci_file),
        log=str(tmp_path / "logs" / "broken.txt"),
    )
    res_err = run_single_scenario(err_spec, pipeline_fn=_mock_pipeline_boom)
    assert res_err.status == "ERROR"
    assert res_err.accuracy == 0.0
    assert res_err.error_message is not None
    assert "RuntimeError" in res_err.error_message


def test_cli_main_summary_table_and_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected_uci = "h2e2 h9g7 h0g2 i9h9"
    uci_file = tmp_path / "baseline_uci_log.txt"
    uci_file.write_text(expected_uci, encoding="utf-8")

    log_ok = tmp_path / "logs" / "ok.txt"
    log_bad = tmp_path / "logs" / "bad.txt"
    scenarios_yaml = tmp_path / "scenarios.yaml"
    scenarios_yaml.write_text(
        f"""
scenarios:
  - name: "case_pass"
    backend: "yolo"
    source: "{(tmp_path / 'imgs1').as_posix()}"
    corners: "{(tmp_path / 'c1.json').as_posix()}"
    uci_log: "{uci_file.as_posix()}"
    orientation: "90_cw"
    red_at_bottom: false
    log: "{log_ok.as_posix()}"

  - name: "case_fail"
    backend: "ric-cnn-ellipse"
    source: "{(tmp_path / 'imgs2').as_posix()}"
    corners: "{(tmp_path / 'c2.json').as_posix()}"
    uci_log: "{uci_file.as_posix()}"
    orientation: "0"
    red_at_bottom: true
    log: "{log_bad.as_posix()}"
""",
        encoding="utf-8",
    )

    seen_calls: list[tuple[str, bool]] = []

    def _fake_runner(config: AppConfig, *, no_gui: bool = False, max_frames=None):
        seen_calls.append((config.backend, no_gui))
        uci = expected_uci if Path(config.log_file).name == "ok.txt" else "h2e2 b9c7"
        save_uci_to_log_file(
            uci,
            config.log_file,
            red_at_bottom=config.board.red_at_bottom,
        )

    monkeypatch.setattr(rs, "run_recording_pipeline", _fake_runner)

    report_dir = tmp_path / "reports"
    exit_code = rs.main(
        [
            "--scenarios",
            str(scenarios_yaml),
            "--min-accuracy",
            "80",
            "--report-format",
            "both",
            "--report-dir",
            str(report_dir),
        ]
    )

    assert exit_code == 1
    assert seen_calls == [("yolo", True), ("ric_cnn_ellipse", True)]

    out = capsys.readouterr().out
    assert "Tên kịch bản" in out
    assert "case_pass" in out
    assert "case_fail" in out
    assert "PASS" in out
    assert "FAIL" in out

    md_files = list(report_dir.glob("benchmark_*.md"))
    json_files = list(report_dir.glob("benchmark_*.json"))
    assert len(md_files) == 1
    assert len(json_files) == 1

    md_content = md_files[0].read_text(encoding="utf-8")
    assert "# Báo cáo Kiểm thử Tự động" in md_content
    assert "case_pass" in md_content
    assert "case_fail" in md_content
    assert "baseline_uci_log.txt" in md_content
    assert "Chi tiết sai lệch" in md_content

    json_data = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert json_data["summary"]["total"] == 2
    assert json_data["summary"]["passed"] == 1
    assert json_data["summary"]["failed"] == 1
    assert json_data["summary"]["errored"] == 0
    assert len(json_data["results"]) == 2
    assert json_data["results"][0]["status"] == "PASS"
    assert json_data["results"][0]["uci_log"] == uci_file.as_posix()
    assert json_data["results"][1]["status"] == "FAIL"

    # Chạy lại chỉ với kịch bản PASS và xuất ra file chỉ định bằng --report-out
    custom_json = tmp_path / "custom_report.json"
    exit_code_ok = rs.main(
        [
            "--scenarios",
            str(scenarios_yaml),
            "--only",
            "case_pass",
            "--report-format",
            "json",
            "--report-out",
            str(custom_json),
        ]
    )
    assert exit_code_ok == 0
    assert custom_json.exists()


def test_format_summary_table_and_direct_exporters(tmp_path: Path) -> None:
    uci_file = tmp_path / "u.txt"
    uci_file.write_text("h2e2", encoding="utf-8")
    spec = ScenarioSpec(
        name="direct_case",
        backend="yolo",
        source="src",
        corners="c.json",
        uci_log=str(uci_file),
        log=str(tmp_path / "d.txt"),
    )

    def _ok_runner(config: AppConfig, *, no_gui: bool = False, max_frames=None):
        save_uci_to_log_file("h2e2", config.log_file, red_at_bottom=config.board.red_at_bottom)

    result = run_single_scenario(spec, pipeline_fn=_ok_runner)
    table = format_summary_table([result])
    assert "direct_case" in table
    assert "100.00%" in table
    assert "1/1" in table
    assert "PASS" in table

    md_path = export_markdown_report([result], tmp_path / "out" / "r.md")
    json_path = export_json_report([result], tmp_path / "out" / "r.json")
    assert md_path.exists()
    assert json_path.exists()

    help_text = rs.build_parser().format_help()
    assert "--scenarios" in help_text
    assert "--min-accuracy" in help_text
    assert "--report-format" in help_text
