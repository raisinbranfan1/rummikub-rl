"""Rollout collection, callable in-process or from worker processes.

Everything here is module-level and picklable so a spawn-context
ProcessPoolExecutor can run it. Workers receive the current policy weights
as bytes each iteration (the net is ~100 kB, so broadcast is cheap), play a
chunk of games, and return numpy trajectory arrays.

Game modes per game:
- opponent "self": mirror self-play — both seats sample from the learner
  net and both trajectories are collected.
- any other opponent spec ("greedy", "random", or a checkpoint path):
  league game — the learner sits in one seat (rotating by seed), the frozen
  opponent in the other; only the learner's decisions are collected.
"""

from __future__ import annotations

import io
import pickle

import numpy as np
import torch

from ..agents import make_agent
from ..game import Game
from ..tiles import counts_value
from .features import featurize_step
from .policy import PolicyAgent, PolicyNet

_frozen_cache: dict[str, PolicyNet] = {}  # per-worker cache of frozen nets
_live_cache: dict[bytes, PolicyNet] = {}  # per-worker cache of the learner net


def _net_from_bytes(blob: bytes) -> PolicyNet:
    """Deserialize the learner net, cached per worker per iteration (tasks
    within one iteration share the same blob; keying on a cheap digest)."""
    import hashlib

    key = hashlib.md5(blob).digest()
    net = _live_cache.get(key)
    if net is None:
        net = PolicyNet()
        net.load_state_dict(
            torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
        )
        net.eval()
        _live_cache.clear()  # only ever one live net per iteration
        _live_cache[key] = net
    return net


def serialize_net(net: PolicyNet) -> bytes:
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return buf.getvalue()


def _build_opponent(spec: str, seed: int):
    if spec in ("greedy", "random"):
        return make_agent(spec, seed=seed)
    net = _frozen_cache.get(spec)
    if net is None:
        from .ppo import load_checkpoint  # deferred: avoids import cycle

        ckpt = load_checkpoint(spec)
        net = PolicyNet()
        net.load_state_dict(ckpt["model"])
        net.eval()
        _frozen_cache[spec] = net
        if len(_frozen_cache) > 12:
            _frozen_cache.pop(next(iter(_frozen_cache)))
    return PolicyAgent(net, seed=seed, sample=False)


def _finish_scores(game: Game) -> tuple[int, list[int]]:
    """Winner + zero-sum scores for a game driven manually to termination."""
    rack_values = [counts_value(r) for r in game.racks]
    empty = [p for p in range(game.n) if int(game.racks[p].sum()) == 0]
    winner = empty[0] if empty else int(np.argmin(rack_values))
    scores = [0] * game.n
    for q in range(game.n):
        if q != winner:
            scores[q] = -(rack_values[q] - rack_values[winner])
    scores[winner] = -sum(scores)
    return winner, scores


def play_games(
    net_blob: bytes,
    seeds: list[int],
    opponents: list[str],
    holdbacks: int,
    gamma: float,
    lam: float,
    margin_coef: float,
) -> bytes:
    """Play games; returns a pickled dict of batch arrays + game stats."""
    torch.set_num_threads(1)
    net = _net_from_bytes(net_blob)

    obs_l, cand_l, mask_l, slot_l, logp_l, val_l = [], [], [], [], [], []
    adv_l, ret_l = [], []
    stats = {"turns": [], "learner_wins": [], "opponent": [], "margins": []}

    for seed, opp_spec in zip(seeds, opponents):
        mirror = opp_spec == "self"
        learner_seats = (0, 1) if mirror else (seed % 2,)
        agents: list = [None, None]
        if not mirror:
            agents[1 - learner_seats[0]] = _build_opponent(opp_spec, seed=seed * 7 + 1)
        game = Game(agents, seed=seed, first_player=seed % 2, holdbacks=holdbacks)

        traj: dict[int, list[int]] = {p: [] for p in learner_seats}
        with torch.no_grad():
            while game.turn < 2000:
                p = game.current
                if p in traj:
                    plays = game.candidates()
                    obs = game.observation(p)
                    o, c, m, idx_map = featurize_step(obs, plays)
                    logits, value = net(
                        torch.from_numpy(o).unsqueeze(0),
                        torch.from_numpy(c).unsqueeze(0),
                        torch.from_numpy(m).unsqueeze(0),
                    )
                    dist = torch.distributions.Categorical(logits=logits[0])
                    slot = int(dist.sample().item())
                    traj[p].append(len(obs_l))
                    obs_l.append(o)
                    cand_l.append(c)
                    mask_l.append(m)
                    slot_l.append(slot)
                    logp_l.append(float(dist.log_prob(torch.tensor(slot)).item()))
                    val_l.append(float(value.item()))
                    adv_l.append(0.0)
                    ret_l.append(0.0)
                    choice = idx_map[slot] if slot < len(idx_map) else idx_map[-1]
                    winner = game.step(external_choice=choice)
                else:
                    winner = game.step()
                if winner is not None or game._all_passed_recently():
                    break

        winner, scores = _finish_scores(game)
        stats["turns"].append(game.turn)
        stats["opponent"].append(opp_spec)
        if not mirror:
            ls = learner_seats[0]
            stats["learner_wins"].append(1 if winner == ls else 0)
            stats["margins"].append(scores[ls])

        # terminal reward (win/loss ± margin bonus) + GAE per learner seat
        for p, idxs in traj.items():
            if not idxs:
                continue
            reward = (1.0 if p == winner else -1.0) + margin_coef * float(
                np.tanh(scores[p] / 30.0)
            )
            vals = [val_l[i] for i in idxs]
            last_gae = 0.0
            for t in reversed(range(len(idxs))):
                v_next = vals[t + 1] if t + 1 < len(idxs) else 0.0
                r_t = reward if t == len(idxs) - 1 else 0.0
                delta = r_t + gamma * v_next - vals[t]
                last_gae = delta + gamma * lam * last_gae
                adv_l[idxs[t]] = float(last_gae)
                ret_l[idxs[t]] = float(last_gae + vals[t])

    from .features import CAND_DIM, MAX_CANDS, OBS_DIM

    if not obs_l:  # degenerate but keep shapes concatenable
        obs_l = np.zeros((0, OBS_DIM), dtype=np.float32)
        cand_l = np.zeros((0, MAX_CANDS, CAND_DIM), dtype=np.float32)
        mask_l = np.zeros((0, MAX_CANDS), dtype=bool)
    out = {
        "obs": np.asarray(obs_l, dtype=np.float32),
        "cands": np.asarray(cand_l, dtype=np.float32),
        "masks": np.asarray(mask_l, dtype=bool),
        "slots": np.asarray(slot_l, dtype=np.int64),
        "logps": np.asarray(logp_l, dtype=np.float32),
        "values": np.asarray(val_l, dtype=np.float32),
        "advantages": np.asarray(adv_l, dtype=np.float32),
        "returns": np.asarray(ret_l, dtype=np.float32),
        "stats": stats,
    }
    return pickle.dumps(out)


def eval_games(
    net_blob: bytes, opponent: str, seeds: list[int], holdbacks: int = 0
) -> tuple[int, list[int]]:
    """Deterministic (argmax) evaluation games. Returns (wins, margins)."""
    torch.set_num_threads(1)
    net = _net_from_bytes(net_blob)
    agent = PolicyAgent(net, sample=False)
    wins = 0
    margins = []
    for i, seed in enumerate(seeds):
        opp = _build_opponent(opponent, seed=seed + 1)
        me = i % 2
        seats = [agent, opp] if me == 0 else [opp, agent]
        result = Game(seats, seed=seed, first_player=i % 2, holdbacks=holdbacks).play()
        wins += result.winner == me
        margins.append(result.scores[me])
    return wins, margins
