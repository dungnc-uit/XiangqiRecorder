"""Công cụ chạy kịch bản kiểm thử tự động hàng loạt (benchmark) từ file YAML."""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from xiangqi_recorder.board.notation import (
    compare_uci_moves,
    diff_uci_moves,
    load_uci_file,
    log_file_to_uci,
    log_to_uci,
)
from xiangqi_recorder.config import AppConfig, load_config
from xiangqi_recorder.constants import ORIENTATION_CYCLE
from xiangqi_recorder.pipeline.runner import run_recording_pipeline
from xiangqi_recorder.recognition import is_yolo_backend, normalize_backend_name

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
DEFAULT_SCENARIOS_PATH = Path("configs/scenarios.yaml")
DEFAULT_REPORT_DIR = Path("outputs/reports")
DEFAULT_BENCHMARK_LOG_DIR = Path("outputs/logs/benchmark")


@dataclass
class ScenarioSpec:
    """Mô tả cấu hình cho một kịch bản kiểm thử tự động."""

    name: str
    backend: str
    source: str
    corners: str
    uci_log: str | None = None
    baseline_uci: str | None = None
    orientation: str = "90_cw"
    red_at_bottom: bool = False
    log: str | None = None
    model: str | None = None
    anchor_x: float | None = None
    anchor_y: float | None = None
    conf: float | None = None
    stable_frames: int | None = None
    black_first: bool = False
    min_accuracy: float | None = None
    max_frames: int | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Tên kịch bản ('name') không được để trống.")
        has_uci_log = bool(self.uci_log and self.uci_log.strip())
        has_baseline = bool(self.baseline_uci and self.baseline_uci.strip())
        if not has_uci_log and not has_baseline:
            raise ValueError(
                f"Kịch bản '{self.name}': cần khai báo 'uci_log' (đường dẫn file UCI chuẩn)."
            )
        self.backend = normalize_backend_name(self.backend)
        if self.orientation not in ORIENTATION_CYCLE:
            raise ValueError(
                f"Kịch bản '{self.name}': orientation không hợp lệ '{self.orientation}'. "
                f"Chỉ hỗ trợ {ORIENTATION_CYCLE}."
            )
        if self.min_accuracy is not None and not (0.0 <= self.min_accuracy <= 100.0):
            raise ValueError(
                f"Kịch bản '{self.name}': min_accuracy phải nằm trong [0, 100], "
                f"nhận được {self.min_accuracy}."
            )


@dataclass
class ScenarioResult:
    """Kết quả đánh giá của một kịch bản sau khi chạy pipeline headless."""

    name: str
    backend: str
    source: str
    corners: str
    log_file: str
    orientation: str
    red_at_bottom: bool
    expected_uci: str
    actual_uci: str
    matched_moves: int
    total_moves: int
    actual_moves: int
    accuracy: float
    min_accuracy: float
    duration_seconds: float
    status: str  # "PASS" | "FAIL" | "ERROR"
    uci_log: str | None = None
    errors: list[str] = field(default_factory=list)
    correction_notes: list[str] = field(default_factory=list)
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Chuyển kết quả kịch bản sang dictionary phục vụ xuất JSON."""
        return {
            "name": self.name,
            "backend": self.backend,
            "source": self.source,
            "corners": self.corners,
            "uci_log": self.uci_log,
            "log_file": self.log_file,
            "orientation": self.orientation,
            "red_at_bottom": self.red_at_bottom,
            "expected_uci": self.expected_uci,
            "actual_uci": self.actual_uci,
            "matched_moves": self.matched_moves,
            "total_moves": self.total_moves,
            "actual_moves": self.actual_moves,
            "accuracy": round(self.accuracy, 2),
            "min_accuracy": round(self.min_accuracy, 2),
            "duration_seconds": round(self.duration_seconds, 4),
            "status": self.status,
            "errors": list(self.errors),
            "correction_notes": list(self.correction_notes),
            "error_message": self.error_message,
        }


def _sanitize_filename(name: str) -> str:
    """Chuyển tên kịch bản thành tên file an toàn trên mọi hệ điều hành."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("_") or "scenario"


def load_scenarios(scenarios_path: str | Path) -> list[ScenarioSpec]:
    """Đọc danh sách kịch bản kiểm thử từ file YAML."""
    path = Path(scenarios_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file kịch bản: '{path}'")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if isinstance(raw, Mapping):
        raw_list = raw.get("scenarios")
    elif isinstance(raw, list):
        raw_list = raw
    else:
        raise ValueError(
            f"File kịch bản '{path}' không hợp lệ (cần mapping chứa 'scenarios' hoặc list)."
        )

    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"File kịch bản '{path}' không chứa kịch bản nào.")

    required_fields = ("name", "backend", "source", "corners")
    scenarios: list[ScenarioSpec] = []
    seen_names: set[str] = set()

    for idx, entry in enumerate(raw_list, start=1):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Kịch bản #{idx} trong '{path}' phải là dạng mapping (dict).")

        missing = [k for k in required_fields if entry.get(k) in (None, "")]
        has_uci_log = entry.get("uci_log") not in (None, "")
        has_legacy_baseline = entry.get("baseline_uci") not in (None, "")
        if not has_uci_log and not has_legacy_baseline:
            missing.append("uci_log")

        if missing:
            raise ValueError(
                f"Kịch bản #{idx} trong '{path}' thiếu trường bắt buộc: {', '.join(missing)}."
            )

        name = str(entry["name"]).strip()
        if name in seen_names:
            raise ValueError(f"Trùng tên kịch bản '{name}' trong '{path}'.")
        seen_names.add(name)

        scenarios.append(
            ScenarioSpec(
                name=name,
                backend=str(entry["backend"]),
                source=str(entry["source"]),
                corners=str(entry["corners"]),
                uci_log=str(entry["uci_log"]) if has_uci_log else None,
                baseline_uci=str(entry["baseline_uci"]) if has_legacy_baseline else None,
                orientation=str(entry.get("orientation", "90_cw")),
                red_at_bottom=bool(entry.get("red_at_bottom", False)),
                log=str(entry["log"]) if entry.get("log") is not None else None,
                model=str(entry["model"]) if entry.get("model") is not None else None,
                anchor_x=(
                    float(entry["anchor_x"]) if entry.get("anchor_x") is not None else None
                ),
                anchor_y=(
                    float(entry["anchor_y"]) if entry.get("anchor_y") is not None else None
                ),
                conf=float(entry["conf"]) if entry.get("conf") is not None else None,
                stable_frames=(
                    int(entry["stable_frames"])
                    if entry.get("stable_frames") is not None
                    else None
                ),
                black_first=bool(entry.get("black_first", False)),
                min_accuracy=(
                    float(entry["min_accuracy"])
                    if entry.get("min_accuracy") is not None
                    else None
                ),
                max_frames=(
                    int(entry["max_frames"]) if entry.get("max_frames") is not None else None
                ),
            )
        )

    return scenarios


def resolve_baseline_uci(
    uci_log: str | None = None,
    baseline_uci: str | None = None,
) -> str:
    """Nạp chuỗi UCI chuẩn từ file ``uci_log`` (ưu tiên) hoặc fallback ``baseline_uci``."""
    if uci_log is not None and uci_log.strip():
        return load_uci_file(uci_log.strip())

    if baseline_uci is not None and baseline_uci.strip():
        stripped = baseline_uci.strip()
        candidate = Path(stripped)
        if (
            candidate.is_file()
            or stripped.lower().endswith(".txt")
            or "/" in stripped
            or "\\" in stripped
        ):
            return load_uci_file(candidate)
        return " ".join(stripped.split())

    raise ValueError("Cần cung cấp đường dẫn file 'uci_log' hoặc chuỗi 'baseline_uci'.")


def build_scenario_config(
    scenario: ScenarioSpec,
    base_config: AppConfig | None = None,
) -> AppConfig:
    """Tạo bản sao AppConfig đã áp dụng đầy đủ tham số của kịch bản."""
    cfg = copy.deepcopy(base_config) if base_config is not None else AppConfig()
    cfg.backend = normalize_backend_name(scenario.backend)
    cfg.source = scenario.source
    cfg.corners_file = scenario.corners
    cfg.log_file = (
        scenario.log
        if scenario.log is not None
        else str(DEFAULT_BENCHMARK_LOG_DIR / f"{_sanitize_filename(scenario.name)}.txt")
    )
    cfg.board.orientation = scenario.orientation
    cfg.board.red_at_bottom = scenario.red_at_bottom

    if scenario.anchor_x is not None:
        cfg.board.anchor_x = scenario.anchor_x
    if scenario.anchor_y is not None:
        cfg.board.anchor_y = scenario.anchor_y
    if scenario.stable_frames is not None:
        cfg.board.stable_frames_required = scenario.stable_frames

    if scenario.model is not None:
        if is_yolo_backend(cfg.backend):
            cfg.yolo.model_path = scenario.model
        else:
            cfg.ric_cnn.model_path = scenario.model

    if scenario.conf is not None:
        if is_yolo_backend(cfg.backend):
            cfg.yolo.conf_threshold = scenario.conf
        else:
            cfg.ric_cnn.conf_threshold = scenario.conf

    return cfg


def run_single_scenario(
    scenario: ScenarioSpec,
    *,
    base_config: AppConfig | None = None,
    default_min_accuracy: float = 100.0,
    pipeline_fn: Callable[..., Any] | None = None,
    verbose_diff: bool = False,
) -> ScenarioResult:
    """Chạy 1 kịch bản ở chế độ headless (--no-gui) và đối chiếu UCI với baseline."""
    app_config = build_scenario_config(scenario, base_config=base_config)
    threshold = (
        scenario.min_accuracy if scenario.min_accuracy is not None else default_min_accuracy
    )
    runner = pipeline_fn if pipeline_fn is not None else run_recording_pipeline

    expected_uci = ""
    total_expected = 0
    start_time = time.perf_counter()

    try:
        expected_uci = resolve_baseline_uci(
            uci_log=scenario.uci_log,
            baseline_uci=scenario.baseline_uci,
        )
        total_expected = len(expected_uci.split())

        runner(app_config, no_gui=True, max_frames=scenario.max_frames)

        actual_uci = log_file_to_uci(
            app_config.log_file,
            show_corrections=False,
            black_first=scenario.black_first,
        )
        log_text = Path(app_config.log_file).read_text(encoding="utf-8")
        _, correction_notes = log_to_uci(
            log_text,
            return_stats=True,
            black_first=scenario.black_first,
        )

        errors = compare_uci_moves(
            expected_uci,
            actual_uci,
            black_first=scenario.black_first,
            verbose=verbose_diff,
        )
        stats = diff_uci_moves(
            expected_uci,
            actual_uci,
            black_first=scenario.black_first,
        )
        duration = time.perf_counter() - start_time
        accuracy = float(stats["accuracy"])
        status = "PASS" if accuracy >= threshold else "FAIL"

        return ScenarioResult(
            name=scenario.name,
            backend=app_config.backend,
            source=app_config.source,
            corners=app_config.corners_file,
            log_file=app_config.log_file,
            orientation=app_config.board.orientation,
            red_at_bottom=app_config.board.red_at_bottom,
            expected_uci=expected_uci,
            actual_uci=actual_uci,
            matched_moves=int(stats["matched_count"]),
            total_moves=int(stats["total"]),
            actual_moves=int(stats["actual_count"]),
            accuracy=accuracy,
            min_accuracy=threshold,
            duration_seconds=duration,
            status=status,
            uci_log=scenario.uci_log,
            errors=errors,
            correction_notes=correction_notes,
        )
    except Exception as exc:
        duration = time.perf_counter() - start_time
        return ScenarioResult(
            name=scenario.name,
            backend=app_config.backend,
            source=app_config.source,
            corners=app_config.corners_file,
            log_file=app_config.log_file,
            orientation=app_config.board.orientation,
            red_at_bottom=app_config.board.red_at_bottom,
            expected_uci=expected_uci,
            actual_uci="",
            matched_moves=0,
            total_moves=total_expected,
            actual_moves=0,
            accuracy=0.0,
            min_accuracy=threshold,
            duration_seconds=duration,
            status="ERROR",
            uci_log=scenario.uci_log,
            errors=[],
            error_message=f"{type(exc).__name__}: {exc}",
        )


def run_scenarios(
    scenarios: Sequence[ScenarioSpec],
    *,
    base_config: AppConfig | None = None,
    min_accuracy: float = 100.0,
    pipeline_fn: Callable[..., Any] | None = None,
    verbose_diff: bool = False,
) -> list[ScenarioResult]:
    """Chạy tuần tự danh sách kịch bản và thu thập kết quả."""
    results: list[ScenarioResult] = []
    total = len(scenarios)
    for idx, scenario in enumerate(scenarios, start=1):
        print(
            f"\n[{idx}/{total}] Đang chạy kịch bản '{scenario.name}' "
            f"(backend={scenario.backend}, orientation={scenario.orientation})..."
        )
        result = run_single_scenario(
            scenario,
            base_config=base_config,
            default_min_accuracy=min_accuracy,
            pipeline_fn=pipeline_fn,
            verbose_diff=verbose_diff,
        )
        print(
            f"-> [{result.status}] {result.name}: "
            f"{result.matched_moves}/{result.total_moves} ({result.accuracy:.2f}%) "
            f"trong {result.duration_seconds:.2f}s"
        )
        if result.error_message:
            print(f"   Lỗi thực thi: {result.error_message}")
        results.append(result)
    return results


def _compute_overall_summary(results: Sequence[ScenarioResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    errored = sum(1 for r in results if r.status == "ERROR")
    avg_accuracy = (sum(r.accuracy for r in results) / total) if total > 0 else 0.0
    total_duration = sum(r.duration_seconds for r in results)
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "avg_accuracy": round(avg_accuracy, 2),
        "total_duration_seconds": round(total_duration, 4),
    }


def format_summary_table(results: Sequence[ScenarioResult]) -> str:
    """Định dạng bảng tổng hợp kết quả benchmark để in ra terminal."""
    headers = (
        "Tên kịch bản",
        "Backend",
        "Độ chính xác",
        "Đúng/Tổng",
        "Thời gian",
        "Trạng thái",
    )
    rows: list[tuple[str, str, str, str, str, str]] = []
    for r in results:
        rows.append(
            (
                r.name,
                r.backend,
                f"{r.accuracy:.2f}%",
                f"{r.matched_moves}/{r.total_moves}",
                f"{r.duration_seconds:.2f}s",
                r.status,
            )
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _sep(ch: str = "-") -> str:
        return "+" + "+".join(ch * (w + 2) for w in widths) + "+"

    def _fmt_row(cells: Sequence[str]) -> str:
        formatted = []
        for i, cell in enumerate(cells):
            if i in (2, 3, 4):
                formatted.append(f" {cell:>{widths[i]}} ")
            else:
                formatted.append(f" {cell:<{widths[i]}} ")
        return "|" + "|".join(formatted) + "|"

    summary = _compute_overall_summary(results)
    lines = [
        _sep("="),
        _fmt_row(headers),
        _sep("="),
        *(_fmt_row(row) for row in rows),
        _sep("-"),
        (
            f"Tổng kết: {summary['passed']}/{summary['total']} PASS | "
            f"{summary['failed']} FAIL | {summary['errored']} ERROR | "
            f"TB độ chính xác: {summary['avg_accuracy']:.2f}% | "
            f"Tổng thời gian: {summary['total_duration_seconds']:.2f}s"
        ),
    ]
    return "\n".join(lines)


def export_markdown_report(
    results: Sequence[ScenarioResult],
    output_path: str | Path,
    *,
    scenarios_file: str | Path | None = None,
    min_accuracy: float = 100.0,
    generated_at: datetime | None = None,
) -> Path:
    """Xuất báo cáo benchmark chi tiết định dạng Markdown."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    summary = _compute_overall_summary(results)

    lines: list[str] = [
        "# Báo cáo Kiểm thử Tự động (XiangqiRecorder Benchmark)",
        "",
        f"- **Thời gian tạo:** {timestamp}",
        f"- **File kịch bản:** `{scenarios_file}`" if scenarios_file else "- **File kịch bản:** *(tùy chỉnh)*",
        f"- **Ngưỡng PASS mặc định:** `{min_accuracy:.2f}%`",
        (
            f"- **Tổng kết:** `{summary['passed']}/{summary['total']}` PASS | "
            f"`{summary['failed']}` FAIL | `{summary['errored']}` ERROR | "
            f"Trung bình: `{summary['avg_accuracy']:.2f}%` | "
            f"Tổng thời gian: `{summary['total_duration_seconds']:.2f}s`"
        ),
        "",
        "## Bảng tổng hợp",
        "",
        "| Tên kịch bản | Backend | Độ chính xác | Đúng/Tổng | Ngưỡng | Thời gian | Trạng thái |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]

    for r in results:
        lines.append(
            f"| `{r.name}` | `{r.backend}` | {r.accuracy:.2f}% | "
            f"{r.matched_moves}/{r.total_moves} | {r.min_accuracy:.2f}% | "
            f"{r.duration_seconds:.2f}s | **{r.status}** |"
        )

    lines.extend(["", "## Chi tiết từng kịch bản", ""])

    for r in results:
        lines.extend(
            [
                f"### {r.name} ({r.status})",
                "",
                f"- **Backend:** `{r.backend}`",
                f"- **Nguồn dữ liệu:** `{r.source}`",
                f"- **File 4 góc:** `{r.corners}`",
                *(
                    [f"- **File UCI chuẩn:** `{r.uci_log}`"]
                    if r.uci_log is not None
                    else []
                ),
                f"- **File biên bản:** `{r.log_file}`",
                f"- **Hướng camera / Bố cục:** `orientation={r.orientation}`, `red_at_bottom={r.red_at_bottom}`",
                (
                    f"- **Kết quả so khớp:** `{r.matched_moves}/{r.total_moves}` nước "
                    f"(`{r.accuracy:.2f}%`, đọc được `{r.actual_moves}` nước, ngưỡng `{r.min_accuracy:.2f}%`)"
                ),
                f"- **Thời gian chạy:** `{r.duration_seconds:.2f}s`",
            ]
        )

        if r.error_message:
            lines.extend(["", f"> **Lỗi thực thi:** `{r.error_message}`"])
        else:
            lines.extend(
                [
                    "",
                    "**UCI chuẩn:**",
                    f"```text\n{r.expected_uci}\n```",
                    "**UCI thực tế:**",
                    f"```text\n{r.actual_uci}\n```",
                ]
            )
            if r.correction_notes:
                lines.append(f"**Thống kê tự sửa lỗi ({len(r.correction_notes)} nước):**")
                for note in r.correction_notes:
                    lines.append(f"- {note}")
                lines.append("")

            if r.errors:
                lines.append(f"**Chi tiết sai lệch ({len(r.errors)} lỗi):**")
                lines.append("```text")
                lines.extend(r.errors)
                lines.append("```")
            else:
                lines.append("- Khớp 100%, không có sai lệch nào.")

        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def export_json_report(
    results: Sequence[ScenarioResult],
    output_path: str | Path,
    *,
    scenarios_file: str | Path | None = None,
    min_accuracy: float = 100.0,
    generated_at: datetime | None = None,
) -> Path:
    """Xuất báo cáo benchmark chi tiết định dạng JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = (generated_at or datetime.now()).isoformat(timespec="seconds")

    payload = {
        "generated_at": timestamp,
        "scenarios_file": str(scenarios_file) if scenarios_file is not None else None,
        "min_accuracy": round(min_accuracy, 2),
        "summary": _compute_overall_summary(results),
        "results": [r.to_dict() for r in results],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    """Tạo ArgumentParser cho lệnh `xiangqi-benchmark`."""
    parser = argparse.ArgumentParser(
        prog="xiangqi-benchmark",
        description="Chạy kịch bản kiểm thử tự động hàng loạt (--no-gui) và đối chiếu UCI chuẩn.",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default=str(DEFAULT_SCENARIOS_PATH),
        help="Đường dẫn file YAML khai báo danh sách kịch bản (mặc định: configs/scenarios.yaml).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Đường dẫn file cấu hình YAML gốc (mặc định: configs/default.yaml nếu tồn tại).",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=100.0,
        help="Ngưỡng độ chính xác (%%) tối thiểu để đạt PASS (mặc định: 100.0).",
    )
    parser.add_argument(
        "--report-format",
        choices=("md", "json", "both", "none"),
        default="md",
        help="Định dạng báo cáo chi tiết xuất ra: md | json | both | none (mặc định: md).",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default=str(DEFAULT_REPORT_DIR),
        help="Thư mục lưu báo cáo chi tiết (mặc định: outputs/reports).",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default=None,
        help="Đường dẫn file báo cáo cụ thể (ghi đè tên file tự động theo thời gian).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Chỉ chạy các kịch bản có tên nằm trong danh sách này.",
    )
    parser.add_argument(
        "--verbose-diff",
        action="store_true",
        help="In chi tiết từng lỗi so khớp UCI của mỗi kịch bản ngay trên terminal.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint chính của lệnh `xiangqi-benchmark`."""
    args = build_parser().parse_args(argv)
    if not (0.0 <= args.min_accuracy <= 100.0):
        raise ValueError(
            f"--min-accuracy phải nằm trong [0, 100], nhận được: {args.min_accuracy}"
        )

    if args.config is not None:
        base_config = load_config(args.config)
    elif DEFAULT_CONFIG_PATH.exists():
        base_config = load_config(DEFAULT_CONFIG_PATH)
    else:
        base_config = AppConfig()

    scenarios = load_scenarios(args.scenarios)
    if args.only:
        requested = set(args.only)
        scenarios = [s for s in scenarios if s.name in requested]
        if not scenarios:
            raise ValueError(
                f"Không tìm thấy kịch bản nào khớp --only={args.only} trong '{args.scenarios}'."
            )

    results = run_scenarios(
        scenarios,
        base_config=base_config,
        min_accuracy=args.min_accuracy,
        verbose_diff=args.verbose_diff,
    )

    print("\n" + format_summary_table(results))

    now = datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    report_dir = Path(args.report_dir)
    exported_paths: list[Path] = []

    if args.report_format in ("md", "both"):
        md_path = (
            Path(args.report_out)
            if args.report_out and args.report_format == "md"
            else report_dir / f"benchmark_{stamp}.md"
        )
        exported_paths.append(
            export_markdown_report(
                results,
                md_path,
                scenarios_file=args.scenarios,
                min_accuracy=args.min_accuracy,
                generated_at=now,
            )
        )

    if args.report_format in ("json", "both"):
        json_path = (
            Path(args.report_out)
            if args.report_out and args.report_format == "json"
            else report_dir / f"benchmark_{stamp}.json"
        )
        exported_paths.append(
            export_json_report(
                results,
                json_path,
                scenarios_file=args.scenarios,
                min_accuracy=args.min_accuracy,
                generated_at=now,
            )
        )

    for report_path in exported_paths:
        print(f"Đã xuất báo cáo chi tiết tại: {report_path}")

    return 0 if all(r.status == "PASS" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
