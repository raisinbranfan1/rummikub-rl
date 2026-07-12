"""Introspected games: what did the policy see, believe, and consider?

Drives a game manually (like the rollout loop) so that every turn's snapshot
can be enriched with the acting player's decision context:

- ``candidates``: every candidate play with its solver label, description,
  and — when the actor is a policy — the probability the net assigned.
- ``value``: the net's state-value estimate mapped to a win probability
  (rewards live in roughly [-1.25, 1.25], so p ≈ (tanh-free) clamp of
  (v + 1) / 2).
- ``chosen``: which candidate was picked.

This powers the Watch tab's win-probability curve and "AI's view" panel.
"""

from __future__ import annotations

import numpy as np
import torch

from ..game import Game
from ..solver import Play
from ..tiles import kinds_from_counts, tile_name
from .features import featurize_step
from .policy import PolicyAgent


def describe_play(play: Play) -> str:
    if play.action == "draw":
        return "Draw a tile"
    names = " ".join(tile_name(k) for k in kinds_from_counts(play.rack_used))
    what = {
        "initial": "Initial meld",
        "max_tiles": "Play (most tiles)",
        "max_value": "Play (most points)",
        "defensive": "Play (defensive table)",
    }.get(play.label, "Play")
    if play.label == "hold_joker":
        what = "Play but keep the joker"
    elif play.label.startswith("hold_") or play.label.startswith("initial_hold"):
        held = tile_name(int(play.label.rsplit("_", 1)[-1]))
        what = ("Initial meld holding" if play.label.startswith("initial_hold") else "Play but hold") + f" a {held}"
    return f"{what}: {names}  ({play.tiles} tiles, {play.shed_value} pts)"


def value_to_winprob(v: float) -> float:
    """Map a state value (~[-1.25, 1.25] with margin bonus) to [0, 1]."""
    return float(min(max((v + 1.0) / 2.0, 0.0), 1.0))


def decision_context(net, game: Game) -> tuple[list[dict], float, list]:
    """Candidates + win-prob for the player to move, via ``net``."""
    plays = game.candidates()
    obs = game.observation(game.current)
    o, c, m, idx_map = featurize_step(obs, plays)
    with torch.no_grad():
        logits, value = net(
            torch.from_numpy(o).unsqueeze(0),
            torch.from_numpy(c).unsqueeze(0),
            torch.from_numpy(m).unsqueeze(0),
        )
        probs = torch.softmax(logits[0], dim=-1).numpy()
    cands = []
    for slot, idx in enumerate(idx_map):
        p = plays[idx]
        cands.append(
            {
                "label": p.label,
                "desc": describe_play(p),
                "tiles": int(p.tiles),
                "shed_value": int(p.shed_value),
                "prob": round(float(probs[slot]), 4),
            }
        )
    return cands, value_to_winprob(float(value.item())), plays


def introspected_game(agents, seed: int, holdbacks: int = 4, game: Game | None = None) -> Game:
    """Play a full game with playback + per-turn decision context.

    ``agents`` drive the seats as usual; for :class:`PolicyAgent` seats the
    snapshot gains candidate probabilities and a win-prob estimate. Non-
    policy seats still get the candidate list and the chosen index.
    Pass ``game`` to introspect a pre-built position (from_position).
    """
    if game is None:
        game = Game(agents, seed=seed, holdbacks=holdbacks, record_playback=True,
                    first_player=seed % 2)
    else:
        game.record_playback = True
        if not game.snapshots:
            game.snapshots.append(game._snapshot(action="deal", label="deal", player=-1))

    while game.turn < 2000:
        p = game.current
        agent = game.agents[p]
        context: dict = {}
        if isinstance(agent, PolicyAgent):
            cands, winprob, plays = decision_context(agent.net, game)
            choice = agent.choose(game.observation(p), plays)
            context = {"candidates": cands, "win_prob": winprob}
        else:
            plays = game.candidates()
            choice = agent.choose(game.observation(p), plays)
            context = {
                "candidates": [
                    {"label": pl.label, "desc": describe_play(pl), "tiles": int(pl.tiles),
                     "shed_value": int(pl.shed_value), "prob": None}
                    for pl in plays
                ]
            }
        winner = game.step(external_choice=choice)
        context["chosen"] = int(choice)
        game.snapshots[-1].update(context)
        if winner is not None or game._all_passed_recently():
            break
    return game
