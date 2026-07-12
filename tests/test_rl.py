"""RL core tests: featurization, policy net shapes, PolicyAgent in games,
and a tiny end-to-end PPO smoke run."""

import json

import numpy as np
import pytest
import torch

from rummikub.agents import make_agent
from rummikub.game import Game
from rummikub.rl.features import CAND_DIM, MAX_CANDS, OBS_DIM, featurize_step
from rummikub.rl.policy import PolicyAgent, PolicyNet
from rummikub.rl.ppo import TrainConfig, Trainer


def make_obs_and_plays(seed=0):
    g = Game([make_agent("random", seed=1), make_agent("random", seed=2)], seed=seed)
    return g.observation(0), g.candidates()


def test_featurize_shapes():
    obs, plays = make_obs_and_plays()
    o, c, m, idx_map = featurize_step(obs, plays)
    assert o.shape == (OBS_DIM,)
    assert c.shape == (MAX_CANDS, CAND_DIM)
    assert m.shape == (MAX_CANDS,)
    assert m.sum() == len(plays) == len(idx_map)
    assert np.isfinite(o).all() and np.isfinite(c).all()


def test_policy_net_masking():
    net = PolicyNet(hidden=32)
    obs, plays = make_obs_and_plays()
    o, c, m, _ = featurize_step(obs, plays)
    logits, value = net(
        torch.from_numpy(o).unsqueeze(0),
        torch.from_numpy(c).unsqueeze(0),
        torch.from_numpy(m).unsqueeze(0),
    )
    assert logits.shape == (1, MAX_CANDS)
    assert torch.isinf(logits[0][~torch.from_numpy(m)]).all()
    assert torch.isfinite(logits[0][torch.from_numpy(m)]).all()
    assert value.shape == (1,)


def test_policy_agent_plays_full_game():
    net = PolicyNet(hidden=32)
    agent = PolicyAgent(net, seed=0, sample=True)
    result = Game([agent, make_agent("greedy", seed=1)], seed=5).play()
    assert result.winner in (0, 1)
    assert sum(result.scores) == 0


def test_playback_snapshots():
    g = Game(
        [make_agent("greedy", seed=1), make_agent("greedy", seed=2)],
        seed=9,
        record_playback=True,
    )
    g.play()
    snaps = g.snapshots
    assert snaps[0]["action"] == "deal"
    assert len(snaps) == g.turn + 1
    # snapshots are JSON-serializable and internally consistent
    json.dumps(snaps)
    for s in snaps:
        assert len(s["racks"]) == 2
        total = sum(len(r) for r in s["racks"]) + sum(len(m) for m in s["melds"])
        assert total + s["pool_size"] == 106


def test_external_choice_step():
    g = Game([None, make_agent("greedy", seed=1)], seed=3)
    plays = g.candidates()
    with pytest.raises(ValueError):
        g.step()  # seat 0 has no agent
    g.step(external_choice=len(plays) - 1)  # draw
    assert g.racks[0].sum() == 15


def test_ppo_smoke_run(tmp_path):
    cfg = TrainConfig(games_per_iter=2, eval_every=10_000, eval_games=2, minibatch=64)
    t = Trainer(runs_dir=tmp_path, config=cfg)
    t.train(4, log_evals=False)
    assert t.total_games == 4
    assert (tmp_path / "checkpoints" / "latest.pt").exists()
    assert (tmp_path / "history.jsonl").exists()
    lines = [json.loads(l) for l in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert any(r["type"] == "iter" for r in lines)
    # resume: a fresh Trainer picks up the counter
    t2 = Trainer(runs_dir=tmp_path, config=cfg)
    assert t2.total_games == 4


def test_evaluate_runs(tmp_path):
    cfg = TrainConfig(eval_games=2)
    t = Trainer(runs_dir=tmp_path, config=cfg)
    ev = t.evaluate("random", games=2)
    assert 0.0 <= ev["win_rate"] <= 1.0
