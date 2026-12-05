#!/usr/bin/env python3
"""Replay the reported MoGI scores at the three ranking cutoffs."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import load_benchmark
from src.evaluation import (
    evaluate_prefixes,
    format_main_table,
    verify_reported_summary,
)
from src.mogi import HARD_METHOD, MOGI_METHOD, SOFT_METHOD, rebuild_and_verify_mogi


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="directory containing the packaged benchmark inputs",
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
        help="also print MoGI's saved component readings when they are available",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores, utility, expected = load_benchmark(args.data_dir)
    if {HARD_METHOD, SOFT_METHOD}.issubset(scores["method"].unique()):
        scores = rebuild_and_verify_mogi(scores)
        print("Verified equal-rank consensus from the saved readings.")
    else:
        print("Replaying the camera-ready frozen rankings and held-out utilities.")
    reproduced = evaluate_prefixes(scores, utility)
    verify_reported_summary(reproduced, expected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    reproduced.to_csv(args.output, index=False)

    shown = reproduced if args.all_methods else reproduced[reproduced["method"] == MOGI_METHOD]
    print(format_main_table(shown))
    print()
    print(f"Saved: {args.output}")
    print("PASS: reproduced results match the reported summary")


if __name__ == "__main__":
    main()
