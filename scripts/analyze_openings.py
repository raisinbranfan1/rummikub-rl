#!/usr/bin/env python
"""Opening-rack analysis: which starting-hand features predict winning?

Plays N policy-vs-policy (or greedy) games, extracts features of each
player's opening rack, and fits a small logistic regression (pure numpy) of
win ~ features. Prints coefficients and bucketed win rates.

    uv run python scripts/analyze_openings.py --games 400 --model latest
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rummikub.agents import make_agent
from rummikub.game import Game
from rummikub.rl.policy import PolicyAgent, PolicyNet
from rummikub.rl.ppo import load_checkpoint
from rummikub.tiles import JOKER, NUM_COLORS, NUM_NUMBERS, counts_value


def rack_features(rack: np.ndarray) -> dict:
    kinds = np.nonzero(rack[:JOKER])[0]
    numbers = [int(k) % NUM_NUMBERS + 1 for k in kinds for _ in range(int(rack[k]))]
    pairs = int((rack[:JOKER] == 2).sum())
    group_partners = 0
    run_partners = 0
    for k in kinds:
        n, c = int(k) % NUM_NUMBERS + 1, int(k) // NUM_NUMBERS
        for c2 in range(NUM_COLORS):
            if c2 != c and rack[c2 * NUM_NUMBERS + n - 1]:
                group_partners += 1
        if n < NUM_NUMBERS and rack[c * NUM_NUMBERS + n]:
            run_partners += 1
    return {
        "jokers": int(rack[JOKER]),
        "total_value": counts_value(rack, joker_value=0),
        "high_tiles": sum(1 for n in numbers if n >= 10),
        "pairs": pairs,
        "group_partners": group_partners,
        "run_partners": run_partners,
    }


def logistic_fit(X: np.ndarray, y: np.ndarray, steps: int = 3000, lr: float = 0.1):
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-9)
    Xb = np.hstack([np.ones((len(Xn), 1)), Xn])
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xb @ w))
        w += lr * Xb.T @ (y - p) / len(y)
    return w


def build_agent(spec: str, seed: int):
    if spec in ("greedy", "random"):
        return make_agent(spec, seed=seed)
    ckpt = load_checkpoint(Path("runs/checkpoints") / f"{spec}.pt")
    net = PolicyNet()
    net.load_state_dict(ckpt["model"])
    net.eval()
    return PolicyAgent(net, seed=seed, sample=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--model", default="greedy", help="'latest', ckpt name, or 'greedy'")
    ap.add_argument("--out", type=Path, default=Path("data/openings.csv"))
    args = ap.parse_args()

    rows = []
    for i in range(args.games):
        agents = [build_agent(args.model, seed=i), build_agent(args.model, seed=10_000 + i)]
        g = Game(agents, seed=20_000 + i, first_player=i % 2, holdbacks=4)
        opening = [rack_features(r) for r in g.racks]
        result = g.play()
        for p in (0, 1):
            row = dict(opening[p])
            row["went_first"] = int(p == i % 2)
            row["won"] = int(result.winner == p)
            rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.games} games", flush=True)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    features = ["jokers", "total_value", "high_tiles", "pairs",
                "group_partners", "run_partners", "went_first"]
    w = logistic_fit(df[features].to_numpy(float), df["won"].to_numpy(float))
    print(f"\nlogistic coefficients (standardized), {args.games} games of {args.model}:")
    print(f"  {'intercept':>15}: {w[0]:+.3f}")
    for f, coef in zip(features, w[1:]):
        print(f"  {f:>15}: {coef:+.3f}")

    print("\nwin rate by joker count:")
    print(df.groupby("jokers")["won"].agg(["mean", "count"]).to_string())
    print(f"\nrows -> {args.out}")


if __name__ == "__main__":
    main()
