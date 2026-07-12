"""Featurization of observations and candidate plays for the policy net.

The policy acts on solver-enumerated candidates, so a state is featurized in
two parts:

- **Observation** (fixed size): the acting player's rack counts, the table
  counts, and scalar context (rack sizes, pool size, meld flags). All counts
  are divided by 2 (max copies), scalars by natural maxima.
- **Per-candidate features** (fixed size each, variable count): action type,
  tiles/value shed, resulting rack size, and what kind of solver label the
  candidate carries. Candidates are padded to a fixed slot count with a mask.
"""

from __future__ import annotations

import numpy as np

from ..tiles import JOKER, NUM_KINDS, NUM_NUMBERS

OBS_DIM = 2 * NUM_KINDS + 7
CAND_DIM = 10
MAX_CANDS = 12  # 1-2 solver objectives + holdbacks + draw, with headroom

RACK_NORM = 30.0
POOL_NORM = 78.0
TURN_NORM = 100.0


def obs_features(obs: dict) -> np.ndarray:
    """Fixed-size observation vector from Game.observation()."""
    rack = obs["rack"]
    my_size = float(rack.sum())
    opp_size = float(obs["opponent_rack_sizes"][0]) if obs["opponent_rack_sizes"] else 0.0
    x = np.concatenate(
        [
            rack.astype(np.float32) / 2.0,
            obs["table"].astype(np.float32) / 2.0,
            np.array(
                [
                    my_size / RACK_NORM,
                    opp_size / RACK_NORM,
                    (my_size - opp_size) / RACK_NORM,
                    obs["pool_size"] / POOL_NORM,
                    1.0 if obs["has_melded"] else 0.0,
                    float(rack[JOKER]) / 2.0,
                    min(obs.get("turn", 0), TURN_NORM) / TURN_NORM,
                ],
                dtype=np.float32,
            ),
        ]
    )
    assert x.shape == (OBS_DIM,)
    return x


def candidate_features(play, obs: dict) -> np.ndarray:
    """Fixed-size feature vector for one candidate play."""
    rack_size = float(obs["rack"].sum())
    is_meld = play.action == "meld"
    label = play.label
    holds_back = label.startswith("hold_")
    held_value = 0.0
    if holds_back:
        k = int(label.removeprefix("hold_"))
        held_value = (30.0 if k == JOKER else float(k % NUM_NUMBERS + 1)) / 30.0
    x = np.array(
        [
            1.0 if is_meld else 0.0,
            1.0 if play.action == "draw" else 0.0,
            play.tiles / 14.0,
            play.shed_value / 100.0,
            (rack_size - play.tiles) / RACK_NORM,  # rack size if chosen
            1.0 if label == "max_tiles" else 0.0,
            1.0 if label == "max_value" else 0.0,
            1.0 if label == "initial" else 0.0,
            1.0 if holds_back else 0.0,
            held_value,
        ],
        dtype=np.float32,
    )
    assert x.shape == (CAND_DIM,)
    return x


def featurize_step(
    obs: dict, plays: list
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """(obs_vec, padded candidates [MAX_CANDS, CAND_DIM], bool mask, idx_map).

    ``idx_map[slot]`` is the index into the *original* plays list, so a
    chosen slot maps back correctly even if candidates were truncated
    (truncation keeps the first slots plus draw, which is always last).
    """
    idx_map = list(range(len(plays)))
    if len(plays) > MAX_CANDS:
        idx_map = idx_map[: MAX_CANDS - 1] + [len(plays) - 1]
    o = obs_features(obs)
    c = np.zeros((MAX_CANDS, CAND_DIM), dtype=np.float32)
    mask = np.zeros(MAX_CANDS, dtype=bool)
    for slot, i in enumerate(idx_map):
        c[slot] = candidate_features(plays[i], obs)
        mask[slot] = True
    return o, c, mask, idx_map
