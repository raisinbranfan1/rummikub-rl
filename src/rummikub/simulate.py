"""Batch self-play simulation with per-game and per-turn logging.

Games are embarrassingly parallel: each game gets its own seed and the
starting player rotates with the game index to cancel first-mover advantage.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import pandas as pd

from .agents import make_agent
from .game import Game


def play_one(game_idx: int, agent_names: list[str], base_seed: int, holdbacks: int = 0):
    """Run a single game; returns (game_row, turn_rows)."""
    seed = base_seed + game_idx
    agents = [make_agent(name, seed=seed * 31 + i) for i, name in enumerate(agent_names)]
    first = game_idx % len(agents)
    result = Game(agents, seed=seed, first_player=first, holdbacks=holdbacks).play()
    game_row = {
        "game": game_idx,
        "seed": seed,
        "first_player": first,
        "winner": result.winner,
        "winner_agent": agent_names[result.winner],
        "turns": result.turns,
        "by_exhaustion": result.by_exhaustion,
    }
    for p, name in enumerate(agent_names):
        game_row[f"score_p{p}"] = result.scores[p]
        game_row[f"agent_p{p}"] = name
    turn_rows = []
    for rec in result.turn_records:
        row = asdict(rec)
        row["game"] = game_idx
        row["agent"] = agent_names[rec.player]
        turn_rows.append(row)
    return game_row, turn_rows


def run_games(
    n_games: int,
    agent_names: list[str],
    base_seed: int = 0,
    holdbacks: int = 0,
    workers: int | None = None,
    progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Play ``n_games`` and return (games_df, turns_df)."""
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    game_rows, turn_rows = [], []
    if workers <= 1:
        results = (play_one(i, agent_names, base_seed, holdbacks) for i in range(n_games))
        for i, (g, t) in enumerate(results):
            game_rows.append(g)
            turn_rows.extend(t)
            if progress and (i + 1) % 50 == 0:
                print(f"  {i + 1}/{n_games} games", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(play_one, i, agent_names, base_seed, holdbacks)
                for i in range(n_games)
            ]
            for i, fut in enumerate(futures):
                g, t = fut.result()
                game_rows.append(g)
                turn_rows.extend(t)
                if progress and (i + 1) % 50 == 0:
                    print(f"  {i + 1}/{n_games} games", flush=True)
    return pd.DataFrame(game_rows), pd.DataFrame(turn_rows)
