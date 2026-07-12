"""RL core tests: featurization, policy net shapes, PolicyAgent in games,
league/elo bookkeeping, and PPO smoke runs (single- and multi-process)."""

import json

import numpy as np
import pytest
import torch

from rummikub.agents import make_agent
from rummikub.game import Game
from rummikub.rl.features import (
    CAND_DIM,
    FEATURE_VERSION,
    MAX_CANDS,
    OBS_DIM,
    featurize_step,
)
from rummikub.rl.policy import PolicyAgent, PolicyNet
from rummikub.rl.ppo import CheckpointVersionError, TrainConfig, Trainer, load_checkpoint
from rummikub.tiles import full_deck_counts


def fast_config(**over) -> TrainConfig:
    base = dict(
        games_per_iter=2,
        workers=1,
        holdbacks=2,
        league_prob=0.0,
        eval_every=10_000,
        eval_games=2,
        minibatch=64,
    )
    base.update(over)
    return TrainConfig(**base)


def make_obs_and_plays(seed=0):
    g = Game([make_agent("random", seed=1), make_agent("random", seed=2)], seed=seed)
    return g.observation(0), g.candidates()


# ------------------------------------------------------------ features


def test_featurize_shapes():
    obs, plays = make_obs_and_plays()
    o, c, m, idx_map = featurize_step(obs, plays)
    assert o.shape == (OBS_DIM,)
    assert c.shape == (MAX_CANDS, CAND_DIM)
    assert m.shape == (MAX_CANDS,)
    assert m.sum() == len(plays) == len(idx_map)
    assert np.isfinite(o).all() and np.isfinite(c).all()


def test_unseen_vector_conserves_deck():
    g = Game([make_agent("greedy", seed=1), make_agent("greedy", seed=2)], seed=4)
    for _ in range(30):
        obs = g.observation(g.current)
        total = obs["rack"] + obs["table"] + obs["unseen"]
        assert (total == full_deck_counts()).all()
        # unseen = opponent rack + pool
        assert obs["unseen"].sum() == obs["opponent_rack_sizes"][0] + obs["pool_size"]
        if g.step() is not None:
            break


def test_opponent_signals_in_obs():
    g = Game([make_agent("random", seed=1), make_agent("random", seed=2)], seed=6)
    for _ in range(12):
        if g.step() is not None:
            break
    obs = g.observation(0)
    assert 0 <= obs["opp_recent_draws"][0] <= 5
    assert obs["opp_turns_since_meld"][0] >= 0
    assert isinstance(obs["opponents_have_melded"][0], bool)


# ------------------------------------------------------------ policy net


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
    result = Game([agent, make_agent("greedy", seed=1)], seed=5, holdbacks=4).play()
    assert result.winner in (0, 1)
    assert sum(result.scores) == 0


# ------------------------------------------------------------ engine hooks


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
    json.dumps(snaps)
    for s in snaps:
        total = sum(len(r) for r in s["racks"]) + sum(len(m) for m in s["melds"])
        assert total + s["pool_size"] == 106


def test_external_choice_step():
    g = Game([None, make_agent("greedy", seed=1)], seed=3)
    plays = g.candidates()
    with pytest.raises(ValueError):
        g.step()  # seat 0 has no agent
    g.step(external_choice=len(plays) - 1)  # draw
    assert g.racks[0].sum() == 15


# ------------------------------------------------------------ trainer


def test_ppo_smoke_run(tmp_path):
    t = Trainer(runs_dir=tmp_path, config=fast_config())
    t.train(4, log_evals=False)
    assert t.total_games == 4
    assert (tmp_path / "checkpoints" / "latest.pt").exists()
    lines = [json.loads(l) for l in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert any(r["type"] == "iter" for r in lines)
    # resume: a fresh Trainer picks up the counter
    t2 = Trainer(runs_dir=tmp_path, config=fast_config())
    assert t2.total_games == 4


def test_training_accumulates_across_runs(tmp_path):
    """Nightly-run guarantee: a new batch resumes weights and counters —
    never from scratch — and history records each run's boundary."""
    t1 = Trainer(runs_dir=tmp_path, config=fast_config())
    t1.train(4, log_evals=False)
    w1 = {k: v.clone() for k, v in t1.net.state_dict().items()}

    # simulate a brand-new process / next night
    t2 = Trainer(runs_dir=tmp_path, config=fast_config())
    assert t2.total_games == 4
    # weights resumed, not re-initialized
    assert all(torch.equal(w1[k], v) for k, v in t2.net.state_dict().items())
    t2.train(4, log_evals=False)
    assert t2.total_games == 8

    lines = [json.loads(l) for l in (tmp_path / "history.jsonl").read_text().splitlines()]
    run_starts = [r for r in lines if r["type"] == "run_start"]
    assert [r["total_games"] for r in run_starts] == [0, 4]
    # third trainer still sees the cumulative counter
    assert Trainer(runs_dir=tmp_path, config=fast_config()).total_games == 8


def test_ppo_multiprocess_smoke(tmp_path):
    t = Trainer(runs_dir=tmp_path, config=fast_config(workers=2, games_per_iter=4))
    t.train(4, log_evals=False)
    assert t.total_games == 4
    assert (tmp_path / "checkpoints" / "latest.pt").exists()


def test_league_games_and_bookkeeping(tmp_path):
    t = Trainer(runs_dir=tmp_path, config=fast_config(league_prob=1.0, games_per_iter=3))
    t.train(3, log_evals=False)
    # league_prob=1 with an empty snapshot pool -> all games vs greedy
    assert t.league.get("greedy", {}).get("games", 0) == 3
    lines = [json.loads(l) for l in (tmp_path / "history.jsonl").read_text().splitlines()]
    it = next(r for r in lines if r["type"] == "iter")
    assert it["league_games"] == 3


def test_opponent_sampling_mixes(tmp_path):
    t = Trainer(runs_dir=tmp_path, config=fast_config(league_prob=0.5))
    picks = {t._sample_opponent() for _ in range(50)}
    assert "self" in picks and "greedy" in picks


def test_checkpoint_version_guard(tmp_path):
    t = Trainer(runs_dir=tmp_path, config=fast_config())
    t.save()
    path = tmp_path / "checkpoints" / "latest.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["feature_version"] == FEATURE_VERSION
    ckpt["feature_version"] = FEATURE_VERSION - 1
    torch.save(ckpt, path)
    with pytest.raises(CheckpointVersionError):
        load_checkpoint(path)


def test_margin_reward_math():
    # reward = ±1 + coef * tanh(margin/30)
    coef = 0.25
    win_big = 1.0 + coef * np.tanh(60 / 30)
    win_small = 1.0 + coef * np.tanh(2 / 30)
    lose = -1.0 + coef * np.tanh(-40 / 30)
    assert win_big > win_small > 1.0
    assert -1.25 < lose < -1.0


def test_evaluate_runs(tmp_path):
    t = Trainer(runs_dir=tmp_path, config=fast_config())
    ev = t.evaluate("random", games=2)
    assert 0.0 <= ev["win_rate"] <= 1.0
    assert ev["games"] == 2


def test_elo_update(tmp_path):
    t = Trainer(runs_dir=tmp_path, config=fast_config())
    rating = t._update_elo({"win_rate": 0.5})
    assert abs(rating - 1500) < 1e-6
    rating = t._update_elo({"win_rate": 0.64})
    assert rating > 1590  # ~+100 elo for 64%
