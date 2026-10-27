#!/usr/bin/env python3
"""Run the MoGI main-result reproduction from one entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import load_benchmark
from src.evaluation import (
    MAIN_METHODS,
    assert_main_result,
    evaluate_prefixes,
    format_main_table,
    verify_reported_summary,
)
from src.mogi import rebuild_and_verify_mogi


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="directory containing the three packaged CSV files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "reproduced_summary.csv",
        help="path for the independently reconstructed aggregate summary",
    )
    parser.add_argument(
        "--all-methods",
        action="store_true",
        help="print all score variants in addition to the main comparison",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores, utility, expected = load_benchmark(args.data_dir)
    scores = rebuild_and_verify_mogi(scores)
    reproduced = evaluate_prefixes(scores, utility)
    verify_reported_summary(reproduced, expected)
    assert_main_result(reproduced)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    reproduced.to_csv(args.output, index=False)

    shown = reproduced if args.all_methods else reproduced[
        reproduced["method"].isin(MAIN_METHODS)
    ]
    print(format_main_table(shown))
    print()
    print(f"Saved: {args.output}")
    print("PASS: reported results reproduced exactly")


if __name__ == "__main__":
    main()
