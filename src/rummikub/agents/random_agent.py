"""Uniform-random baseline: picks any candidate play (including draw)."""

from __future__ import annotations

from .base import Agent


class RandomAgent(Agent):
    name = "random"

    def choose(self, obs: dict, plays: list) -> int:
        return int(self.rng.integers(len(plays)))
