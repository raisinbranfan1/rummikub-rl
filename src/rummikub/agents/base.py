"""Agent interface.

An agent is a policy over solver-enumerated candidate plays: each turn it
receives an observation (see :meth:`rummikub.game.Game.observation`) and the
list of candidate :class:`~rummikub.solver.Play` objects (draw/pass always
last), and returns the index of its choice. This is exactly the action space
a future RL policy will act in.
"""

from __future__ import annotations

import numpy as np


class Agent:
    name = "base"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def choose(self, obs: dict, plays: list) -> int:
        raise NotImplementedError
