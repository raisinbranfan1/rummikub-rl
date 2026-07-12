#!/usr/bin/env python
"""Run a batch of self-play games and write games.csv / turns.csv.

Example:
    uv run python scripts/run_sim.py --games 1000 --agents greedy random --seed 42
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rummikub.agents import AGENTS
from rummikub.analysis import print_summary, summarize
from rummikub.simulate import run_games


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument(
        "--agents",
        nargs="+",
        default=["greedy", "random"],
        choices=sorted(AGENTS),
        help="one agent per seat (2-4 seats)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdbacks", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    games, turns = run_games(
        args.games,
        args.agents,
        base_seed=args.seed,
        holdbacks=args.holdbacks,
        workers=args.workers,
        progress=True,
    )
    dt = time.perf_counter() - t0

    args.out.mkdir(parents=True, exist_ok=True)
    games.to_csv(args.out / "games.csv", index=False)
    turns.to_csv(args.out / "turns.csv", index=False)
    print(f"\n{args.games} games in {dt:.1f}s -> {args.out}/games.csv, turns.csv\n")
    print_summary(summarize(games, turns))


if __name__ == "__main__":
    main()
