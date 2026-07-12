#!/usr/bin/env python
"""Compute playstyle metrics + probes for existing checkpoint snapshots.

Useful after upgrading the analysis suite: walks runs/checkpoints/ckpt_*.pt
and appends type=playstyle / type=probes records to history.jsonl for any
snapshot that doesn't have them yet.

    uv run python scripts/backfill_analysis.py [--games 40]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rummikub.rl.playstyle import playstyle_metrics
from rummikub.rl.policy import PolicyNet
from rummikub.rl.ppo import load_checkpoint
from rummikub.rl.probes import run_probes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--games", type=int, default=40)
    args = ap.parse_args()

    history_path = args.runs_dir / "history.jsonl"
    have = set()
    if history_path.exists():
        for line in history_path.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("type") in ("playstyle", "probes"):
                have.add((rec["type"], rec.get("total_games")))

    for path in sorted((args.runs_dir / "checkpoints").glob("ckpt_*.pt")):
        total_games = int(path.stem.split("_")[1])
        ckpt = load_checkpoint(path)
        net = PolicyNet()
        net.load_state_dict(ckpt["model"])
        net.eval()
        with open(history_path, "a") as f:
            if ("playstyle", total_games) not in have:
                style = playstyle_metrics(net, games=args.games)
                style.update(type="playstyle", total_games=total_games)
                f.write(json.dumps(style) + "\n")
                print(f"{path.stem}: playstyle done (hold={style['hold_rate']:.2%})")
            if ("probes", total_games) not in have:
                rec = {
                    "type": "probes",
                    "results": run_probes(net),
                    "total_games": total_games,
                }
                f.write(json.dumps(rec) + "\n")
                print(f"{path.stem}: probes done")


if __name__ == "__main__":
    main()
