"""Công cụ đối chiếu biên bản .txt của chương trình với chuỗi UCI chuẩn (baseline)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from xiangqi_recorder.board.notation import (
    compare_uci_moves,
    load_uci_file,
    log_file_to_uci,
    save_uci_to_log_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xiangqi-eval",
        description="So sánh biên bản ván cờ .txt với file UCI baseline hoặc chuyển đổi UCI <-> biên bản.",
    )
    parser.add_argument(
        "--uci",
        type=str,
        required=True,
        help="Đường dẫn file UCI chuẩn (VD: data/raw_videos/base_line_log/90_60_uci_log.txt).",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Đường dẫn file biên bản .txt cần đánh giá.",
    )
    parser.add_argument(
        "--export-log",
        type=str,
        default=None,
        help="Xuất chuỗi UCI sang file biên bản .txt tại đường dẫn này.",
    )
    parser.add_argument(
        "--black-first",
        action="store_true",
        help="Bật nếu biên bản ghi quân Đen đi trước (Đen trong log = Đỏ trong UCI).",
    )
    parser.add_argument(
        "--red-at-top",
        action="store_true",
        help="Dùng khi --export-log với bố cục Đỏ trên - Đen dưới.",
    )
    parser.add_argument(
        "--hide-corrections",
        action="store_true",
        help="Ẩn thống kê thẻ [GHI BÙ] / [SỬA NHÃN] trong file biên bản.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Trả về mã thoát khác 0 nếu phát hiện bất kỳ lỗi nào khi so khớp.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    expected_uci = load_uci_file(args.uci)
    print(f"=== ĐÃ TẢI UCI CHUẨN TỪ: {args.uci} ({len(expected_uci.split())} nước) ===")

    if args.export_log is not None:
        save_uci_to_log_file(
            expected_uci,
            args.export_log,
            red_at_bottom=not args.red_at_top,
            black_first=args.black_first,
        )

    if args.log is not None:
        print(f"=== ĐỌC BIÊN BẢN TỪ: {args.log} (black_first={args.black_first}) ===")
        actual_uci = log_file_to_uci(
            args.log,
            show_corrections=not args.hide_corrections,
            black_first=args.black_first,
        )
        errors = compare_uci_moves(
            expected_uci, actual_uci, black_first=args.black_first, verbose=True
        )
        if args.strict and errors:
            return 1
    elif args.export_log is None:
        print("Không truyền --log hoặc --export-log; chỉ in thông tin UCI chuẩn.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
