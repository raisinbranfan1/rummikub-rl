"""Policy network: scores solver candidates conditioned on the observation.

Architecture (small on purpose — the solver does the heavy lifting):

- observation encoder MLP -> hidden state h
- candidate scorer MLP([h, candidate_features]) -> one logit per candidate
  (masked softmax over available candidates)
- value head Linear(h) -> state value

This handles a variable number of candidates naturally and is exactly the
action space `Game` exposes, so the trained policy plugs into the engine via
:class:`PolicyAgent`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..agents.base import Agent
from .features import CAND_DIM, MAX_CANDS, OBS_DIM, featurize_step

HIDDEN = 128


class PolicyNet(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(OBS_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden + CAND_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.value_head = nn.Linear(hidden, 1)

    def forward(
        self, obs: torch.Tensor, cands: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """obs [B, OBS_DIM], cands [B, C, CAND_DIM], mask [B, C] (bool).

        Returns (masked logits [B, C], values [B]).
        """
        h = self.encoder(obs)
        hc = h.unsqueeze(1).expand(-1, cands.shape[1], -1)
        logits = self.scorer(torch.cat([hc, cands], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~mask, float("-inf"))
        return logits, self.value_head(h).squeeze(-1)


class PolicyAgent(Agent):
    """Drop-in Agent driven by a PolicyNet (greedy or sampling)."""

    name = "policy"

    def __init__(self, net: PolicyNet, seed: int | None = None, sample: bool = False):
        super().__init__(seed=seed)
        self.net = net
        self.sample = sample

    @torch.no_grad()
    def choose(self, obs: dict, plays: list) -> int:
        o, c, m, idx_map = featurize_step(obs, plays)
        logits, _ = self.net(
            torch.from_numpy(o).unsqueeze(0),
            torch.from_numpy(c).unsqueeze(0),
            torch.from_numpy(m).unsqueeze(0),
        )
        logits = logits[0]
        if self.sample:
            probs = torch.softmax(logits, dim=-1).numpy()
            slot = int(self.rng.choice(MAX_CANDS, p=probs / probs.sum()))
        else:
            slot = int(torch.argmax(logits).item())
        return idx_map[slot] if slot < len(idx_map) else idx_map[-1]
