"""Orchestrate all 5 S&P 500 flow forecasting experiments and generate plots."""

from __future__ import annotations

import argparse
import logging
import time

from .exp1_univariate_audit import run_exp1
from .exp2_cross_sectional_ml import run_exp2
from .exp3_sector_rotation import run_exp3
from .exp4_market_timing import run_exp4
from .exp5_deep_dives import run_exp5
from .plots import generate_all_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S&P 500 Flow Research Pipeline")
    parser.add_argument("--no-cache", action="store_true", help="Rebuild data & feature caches from SQLite")
    parser.add_argument("--from-step", type=int, default=1, help="Start from experiment 1..6 (6 = plots only)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    use_cache = not args.no_cache
    t0 = time.time()

    if args.from_step <= 1:
        run_exp1(use_cache=use_cache)
    if args.from_step <= 2:
        run_exp2(use_cache=True)
    if args.from_step <= 3:
        run_exp3(use_cache=True)
    if args.from_step <= 4:
        run_exp4(use_cache=True)
    if args.from_step <= 5:
        run_exp5(use_cache=True)
    if args.from_step <= 6:
        generate_all_plots()

    logging.info("Full research pipeline completed in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
