"""Integration test đối chiếu khả năng round-trip UCI <-> biên bản trên các file baseline thật."""

from __future__ import annotations

from pathlib import Path

import pytest

from xiangqi_recorder.board.notation import (
    compare_uci_moves,
    load_uci_file,
    log_to_uci,
    uci_to_log,
)


@pytest.mark.integration
def test_uci_baseline_files_roundtrip(project_root: Path) -> None:
    baseline_dir = project_root / "data" / "raw_videos" / "base_line_log"
    if not baseline_dir.exists():
        pytest.skip("Không có thư mục data/raw_videos/base_line_log trong môi trường hiện tại.")

    uci_files = sorted(baseline_dir.glob("*_uci_log.txt"))
    if not uci_files:
        pytest.skip("Không tìm thấy file *_uci_log.txt trong thư mục baseline.")

    for uci_file in uci_files:
        expected_uci = load_uci_file(uci_file)
        assert expected_uci, f"File baseline rỗng: {uci_file.name}"

        # Kiểm thử round-trip cho cả hai bố cục bàn cờ (Đỏ dưới và Đỏ trên)
        for red_at_bottom in (True, False):
            log_text = uci_to_log(expected_uci, red_at_bottom=red_at_bottom)
            recovered_uci = log_to_uci(log_text)
            errors = compare_uci_moves(expected_uci, recovered_uci, verbose=False)
            assert errors == [], (
                f"Round-trip thất bại trên {uci_file.name} (red_at_bottom={red_at_bottom}): {errors}"
            )
