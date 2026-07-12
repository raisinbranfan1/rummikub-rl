#!/usr/bin/env python
"""Train the policy by PPO self-play; resumes from runs/checkpoints/latest.pt.

Writes runs/status.json continuously so UIs can display live progress.

Example:
    uv run python scripts/train.py --games 500
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rummikub.rl.ppo import Trainer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=200, help="self-play games this run")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = ap.parse_args()

    trainer = Trainer(runs_dir=args.runs_dir)
    if trainer.total_games:
        print(f"resuming from checkpoint: {trainer.total_games} lifetime games")
    else:
        print("no existing checkpoint — starting a brand-new policy")
    status_path = args.runs_dir / "status.json"
    started = time.time()
    last_eval = {}

    def write_status(state: str, done: int, info: dict | None = None) -> None:
        nonlocal last_eval
        if info and info.get("type") == "eval":
            last_eval[info["opponent"]] = info
        elapsed = time.time() - started
        rate = done / elapsed if elapsed > 0 and done else 0.0
        status = {
            "state": state,
            "run_games": args.games,
            "done": done,
            "total_games": trainer.total_games,
            "started": started,
            "elapsed_s": round(elapsed, 1),
            "eta_s": round((args.games - done) / rate, 1) if rate > 0 else None,
            "games_per_hour": round(rate * 3600, 1),
            "last_eval": last_eval,
            "pid": __import__("os").getpid(),
        }
        status_path.write_text(json.dumps(status))

    write_status("running", 0)
    last_write = 0.0

    def progress(done: int, total: int, info: dict | None) -> None:
        nonlocal last_write
        now = time.time()
        if info is not None or now - last_write > 0.5:
            write_status("running", done, info)
            last_write = now

    try:
        trainer.train(args.games, progress_cb=progress)
        write_status("done", args.games)
        print(f"trained {args.games} games (lifetime total: {trainer.total_games})")
        for opp, ev in last_eval.items():
            print(f"  vs {opp}: {ev['win_rate']:.1%} over {ev['games']} games")
    except BaseException as e:
        write_status(f"failed: {type(e).__name__}: {e}", 0)
        raise


if __name__ == "__main__":
    main()
