"""Featurization of observations and candidate plays for the policy net.

The policy acts on solver-enumerated candidates, so a state is featurized in
two parts:

- **Observation** (fixed size): the acting player's rack counts, the table
  counts, the *unseen* counts (deck − table − own rack: what a tile-counting
  human tracks — split between opponent rack and pool), and scalar context
  (rack sizes, pool, meld flags, opponent behavior signals). Counts are
  divided by 2 (max copies), scalars by natural maxima.
- **Per-candidate features** (fixed size each, variable count): action type,
  tiles/value shed, joker usage/retention, the defensive quality of the
  resulting table, and the solver label. Candidates are padded to a fixed
  slot count with a mask.

FEATURE_VERSION is stamped into checkpoints; loading a checkpoint trained on
different features raises immediately rather than silently misbehaving.
"""

from __future__ import annotations

import numpy as np

from ..solver import extendability
from ..tiles import JOKER, NUM_KINDS, NUM_NUMBERS

FEATURE_VERSION = 2

N_SCALARS = 12
OBS_DIM = 3 * NUM_KINDS + N_SCALARS  # 171
CAND_DIM = 16
MAX_CANDS = 16

RACK_NORM = 30.0
POOL_NORM = 78.0
TURN_NORM = 100.0
EXT_NORM = 14.0


def obs_features(obs: dict) -> np.ndarray:
    """Fixed-size observation vector from Game.observation()."""
    rack = obs["rack"]
    my_size = float(rack.sum())
    opp_size = float(obs["opponent_rack_sizes"][0]) if obs["opponent_rack_sizes"] else 0.0
    opp_melded = obs.get("opponents_have_melded", [False])
    opp_draws = obs.get("opp_recent_draws", [0])
    opp_since_meld = obs.get("opp_turns_since_meld", [0])
    opp_draws_total = obs.get("opp_draws_total", [0])
    x = np.concatenate(
        [
            rack.astype(np.float32) / 2.0,
            obs["table"].astype(np.float32) / 2.0,
            obs["unseen"].astype(np.float32) / 2.0,
            np.array(
                [
                    my_size / RACK_NORM,
                    opp_size / RACK_NORM,
                    (my_size - opp_size) / RACK_NORM,
                    obs["pool_size"] / POOL_NORM,
                    1.0 if obs["has_melded"] else 0.0,
                    1.0 if (opp_melded and opp_melded[0]) else 0.0,
                    float(rack[JOKER]) / 2.0,
                    float(obs.get("table_jokers", 0)) / 2.0,
                    min(obs.get("turn", 0), TURN_NORM) / TURN_NORM,
                    (opp_draws[0] if opp_draws else 0) / 5.0,
                    min(opp_since_meld[0] if opp_since_meld else 0, 25) / 25.0,
                    min(opp_draws_total[0] if opp_draws_total else 0, 40) / 40.0,
                ],
                dtype=np.float32,
            ),
        ]
    )
    assert x.shape == (OBS_DIM,)
    return x


def candidate_features(play, obs: dict) -> np.ndarray:
    """Fixed-size feature vector for one candidate play."""
    rack = obs["rack"]
    rack_size = float(rack.sum())
    label = play.label
    is_meld = play.action == "meld"
    uses_joker = bool(is_meld and play.rack_used is not None and play.rack_used[JOKER])
    keeps_joker = bool(
        rack[JOKER] - (play.rack_used[JOKER] if is_meld and play.rack_used is not None else 0) > 0
    )
    is_hold = label.startswith("hold_") or label.startswith("initial_hold")
    held_value = 0.0
    if is_hold and label.rsplit("_", 1)[-1].isdigit():
        k = int(label.rsplit("_", 1)[-1])
        held_value = (30.0 if k == JOKER else float(k % NUM_NUMBERS + 1)) / 30.0
    # defensive quality of the table this play leaves behind
    if play.action == "draw":
        result_melds = obs.get("table_melds", [])
    elif not obs["has_melded"]:
        result_melds = list(obs.get("table_melds", [])) + list(play.melds)
    else:
        result_melds = play.melds
    ext = extendability(result_melds) / EXT_NORM

    x = np.array(
        [
            1.0 if is_meld else 0.0,
            1.0 if play.action == "draw" else 0.0,
            play.tiles / 14.0,
            play.shed_value / 100.0,
            (rack_size - play.tiles) / RACK_NORM,  # rack size if chosen
            1.0 if uses_joker else 0.0,
            1.0 if keeps_joker else 0.0,
            ext,
            play.tiles / max(rack_size, 1.0),  # fraction of rack shed
            1.0 if label == "max_tiles" else 0.0,
            1.0 if label == "max_value" else 0.0,
            1.0 if label == "defensive" else 0.0,
            1.0 if label == "initial" else 0.0,
            1.0 if label.startswith("initial_hold") else 0.0,
            1.0 if is_hold else 0.0,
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
