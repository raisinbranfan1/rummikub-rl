"""Greedy baseline: always sheds the most tiles (tie-break: most points)."""

from __future__ import annotations

from .base import Agent


class GreedyAgent(Agent):
    name = "greedy"

    def choose(self, obs: dict, plays: list) -> int:
        best = 0
        best_key = (-1, -1)
        for i, play in enumerate(plays):
            key = (play.tiles, play.shed_value)
            if play.action == "meld" and key > best_key:
                best, best_key = i, key
        if best_key == (-1, -1):
            return len(plays) - 1  # no meld possible: draw/pass
        return best
