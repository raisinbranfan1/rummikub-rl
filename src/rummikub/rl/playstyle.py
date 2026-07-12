"""Playstyle metrics: *how* does a policy play, beyond whether it wins?

Plays deterministic (argmax) games vs greedy and distills the turn records
into behavioral rates. Tracked at every eval block, these show strategies
emerging over training — the "psychological" plays becoming policy.
"""

from __future__ import annotations

import numpy as np

from ..agents import make_agent
from ..game import Game
from ..tiles import JOKER
from .policy import PolicyAgent


def playstyle_metrics(net, games: int = 60, holdbacks: int = 4, seed0: int = 40_000) -> dict:
    """Behavioral rates for ``net`` playing vs greedy (argmax)."""
    counts = {
        "meld_turns": 0,
        "hold_plays": 0,  # hold_* / initial_hold_* chosen
        "defensive_plays": 0,
        "hold_joker_plays": 0,
        "could_play_turns": 0,  # >= 1 meld candidate available
        "drew_when_could_play": 0,
        "joker_turns_held": 0,  # turns spent holding >= 1 joker
        "turns": 0,
    }
    first_melds: list[int] = []
    tiles_per_meld: list[int] = []
    game_lengths: list[int] = []
    wins = 0

    for i in range(games):
        agent = PolicyAgent(net, sample=False)
        me = i % 2
        opp = make_agent("greedy", seed=seed0 + i)
        seats = [agent, opp] if me == 0 else [opp, agent]
        g = Game(seats, seed=seed0 + i, first_player=i % 2, holdbacks=holdbacks)
        my_turn_idx = 0
        first_meld = None
        while g.turn < 2000:
            is_me = g.current == me
            if is_me:
                jokers_held = int(g.racks[me][JOKER])
                n_cands = len(g.candidates())
            winner = g.step()
            if is_me:
                rec = g.records[-1]
                my_turn_idx += 1
                counts["turns"] += 1
                counts["joker_turns_held"] += 1 if jokers_held else 0
                if n_cands > 1:  # a meld was available
                    counts["could_play_turns"] += 1
                    if rec.action != "meld":
                        counts["drew_when_could_play"] += 1
                if rec.action == "meld":
                    counts["meld_turns"] += 1
                    tiles_per_meld.append(rec.tiles_played)
                    if first_meld is None:
                        first_meld = my_turn_idx
                    if rec.label.startswith(("hold_", "initial_hold")):
                        counts["hold_plays"] += 1
                    if rec.label == "hold_joker":
                        counts["hold_joker_plays"] += 1
                    if rec.label == "defensive":
                        counts["defensive_plays"] += 1
            if winner is not None or g._all_passed_recently():
                if winner == me:
                    wins += 1
                break
        game_lengths.append(g.turn)
        if first_meld is not None:
            first_melds.append(first_meld)

    meld_turns = max(counts["meld_turns"], 1)
    could = max(counts["could_play_turns"], 1)
    return {
        "games": games,
        "win_rate_vs_greedy": wins / games,
        "hold_rate": counts["hold_plays"] / meld_turns,
        "defensive_rate": counts["defensive_plays"] / meld_turns,
        "hold_joker_rate": counts["hold_joker_plays"] / meld_turns,
        "draw_when_could_play": counts["drew_when_could_play"] / could,
        "mean_first_meld_turn": float(np.mean(first_melds)) if first_melds else 0.0,
        "mean_tiles_per_meld": float(np.mean(tiles_per_meld)) if tiles_per_meld else 0.0,
        "mean_game_length": float(np.mean(game_lengths)),
    }
