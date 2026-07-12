#!/usr/bin/env python
"""Summarize a simulation batch and write plots.

Example:
    uv run python scripts/analyze.py --data data --plots data/plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from rummikub.analysis import make_plots, print_summary, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--plots", type=Path, default=None, help="plot output dir")
    args = ap.parse_args()

    games = pd.read_csv(args.data / "games.csv")
    turns = pd.read_csv(args.data / "turns.csv")
    print_summary(summarize(games, turns))
    plot_dir = args.plots if args.plots is not None else args.data / "plots"
    paths = make_plots(games, turns, plot_dir)
    print("\nplots:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
