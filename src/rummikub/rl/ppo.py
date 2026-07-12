"""PPO league self-play trainer for two-player Rummikub.

Each iteration collects a batch of games (in parallel worker processes when
``TrainConfig.workers > 1``):

- **mirror self-play** games: both seats sample from the current policy and
  both trajectories train;
- **league** games (probability ``league_prob``): the learner faces a frozen
  opponent — greedy or a past snapshot — sampled PFSP-style (opponents that
  beat us are picked more often). Only the learner seat trains. This keeps a
  real gradient and prevents self-play drift.

Rewards are terminal: ±1 for win/loss plus ``margin_coef * tanh(margin/30)``
so decisive wins score slightly higher than squeakers. Advantages use GAE
over each player's own decision sequence.

Artifacts live in a runs directory (default ``runs/``):

- ``checkpoints/latest.pt``        rolling checkpoint (atomic writes)
- ``checkpoints/ckpt_<games>.pt``  snapshots (league pool + playback)
- ``history.jsonl``                iteration / evaluation records
- ``league.json``                  per-opponent win-rate bookkeeping
- ``elo.json``                     Elo ratings (greedy anchored at 1500)
"""

from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .features import FEATURE_VERSION
from .policy import PolicyNet
from .rollout import eval_games, play_games, serialize_net

DEFAULT_RUNS_DIR = Path("runs")

ELO_ANCHOR = {"greedy": 1500.0}


class CheckpointVersionError(RuntimeError):
    pass


def load_checkpoint(path: Path | str) -> dict:
    """Load a checkpoint, refusing feature-version mismatches loudly."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    version = ckpt.get("feature_version", 1)
    if version != FEATURE_VERSION:
        raise CheckpointVersionError(
            f"{path} was trained with feature version {version}, current is "
            f"{FEATURE_VERSION}; it cannot be loaded. Delete old runs/ or retrain."
        )
    return ckpt


@dataclass
class TrainConfig:
    # rollouts
    games_per_iter: int = 64
    workers: int = max(1, (os.cpu_count() or 4) - 2)
    holdbacks: int = 4
    # league
    league_prob: float = 0.5
    league_pool_size: int = 8
    # PPO
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 3e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    ent_coef_start: float = 0.02
    ent_coef_end: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    # reward
    margin_coef: float = 0.25
    # evaluation
    eval_every: int = 1000
    eval_games: int = 200


class Trainer:
    def __init__(self, runs_dir: Path | str = DEFAULT_RUNS_DIR, config: TrainConfig | None = None):
        self.runs_dir = Path(runs_dir)
        self.ckpt_dir = self.runs_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.runs_dir / "history.jsonl"
        self.league_path = self.runs_dir / "league.json"
        self.elo_path = self.runs_dir / "elo.json"
        self.config = config or TrainConfig()
        self.net = PolicyNet()
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.config.lr)
        self.total_games = 0
        self.rng = np.random.default_rng(0)
        self.league: dict[str, dict] = self._read_json(self.league_path, {})
        self.elo: dict[str, float] = self._read_json(self.elo_path, dict(ELO_ANCHOR))
        latest = self.ckpt_dir / "latest.pt"
        if latest.exists():
            self.load(latest)

    # ------------------------------------------------------------ persistence

    @staticmethod
    def _read_json(path: Path, default):
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                pass
        return default

    def load(self, path: Path) -> None:
        ckpt = load_checkpoint(path)
        self.net.load_state_dict(ckpt["model"])
        if "optim" in ckpt:
            self.optim.load_state_dict(ckpt["optim"])
        self.total_games = int(ckpt.get("total_games", 0))
        self.rng = np.random.default_rng(self.total_games + 1)

    def save(self, snapshot: bool = False) -> None:
        ckpt = {
            "model": self.net.state_dict(),
            "optim": self.optim.state_dict(),
            "total_games": self.total_games,
            "config": asdict(self.config),
            "feature_version": FEATURE_VERSION,
            "saved_at": time.time(),
        }
        # atomic write: an interrupted overnight run must never corrupt latest.pt
        tmp = self.ckpt_dir / "latest.pt.tmp"
        torch.save(ckpt, tmp)
        tmp.replace(self.ckpt_dir / "latest.pt")
        if snapshot:
            torch.save(ckpt, self.ckpt_dir / f"ckpt_{self.total_games:07d}.pt")
        self.league_path.write_text(json.dumps(self.league, indent=1))
        self.elo_path.write_text(json.dumps(self.elo, indent=1))

    def _log(self, record: dict) -> None:
        record["total_games"] = self.total_games
        record["time"] = time.time()
        with open(self.history_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------ league

    def _pool_specs(self) -> list[str]:
        snaps = sorted(str(p) for p in self.ckpt_dir.glob("ckpt_*.pt"))
        return ["greedy"] + snaps[-self.config.league_pool_size :]

    def _sample_opponent(self) -> str:
        """PFSP-lite: prefer opponents with the lowest learner win rate."""
        if self.rng.random() > self.config.league_prob:
            return "self"
        specs = self._pool_specs()
        weights = []
        for s in specs:
            rec = self.league.get(s, {"games": 0, "wins": 0})
            wr = rec["wins"] / rec["games"] if rec["games"] >= 10 else 0.5
            weights.append((1.0 - wr) + 0.15)
        w = np.array(weights) / sum(weights)
        return str(self.rng.choice(specs, p=w))

    def _record_league(self, stats: dict) -> None:
        for opp, win in zip(
            [o for o in stats["opponent"] if o != "self"], stats["learner_wins"]
        ):
            rec = self.league.setdefault(opp, {"games": 0, "wins": 0})
            rec["games"] += 1
            rec["wins"] += int(win)

    # ------------------------------------------------------------ rollouts

    def _collect(self, pool, n_games: int, progress) -> tuple[dict, dict]:
        cfg = self.config
        net_blob = serialize_net(self.net)
        seeds = [int(self.rng.integers(1, 2**31 - 1)) for _ in range(n_games)]
        opponents = [self._sample_opponent() for _ in range(n_games)]
        args = (cfg.holdbacks, cfg.gamma, cfg.lam, cfg.margin_coef)

        chunks: list[tuple[list[int], list[str]]] = []
        if pool is None:
            chunks = [(seeds, opponents)]
        else:
            # small chunks so one slow game can't straggle a whole iteration
            per = max(1, n_games // (cfg.workers * 6))
            for i in range(0, n_games, per):
                chunks.append((seeds[i : i + per], opponents[i : i + per]))

        results: list[dict] = []
        collected = 0
        if pool is None:
            results.append(pickle.loads(play_games(net_blob, seeds, opponents, *args)))
            collected = n_games
            progress(collected)
        else:
            futs = {
                pool.submit(play_games, net_blob, s, o, *args): len(s) for s, o in chunks
            }
            for fut in as_completed(futs):
                try:
                    results.append(pickle.loads(fut.result()))
                except Exception as e:  # worker crash: log and keep going
                    self._log({"type": "worker_error", "error": repr(e)})
                collected += futs[fut]
                progress(collected)

        batch = {
            k: np.concatenate([r[k] for r in results])
            for k in ("obs", "cands", "masks", "slots", "logps", "values", "advantages", "returns")
        }
        stats: dict = {"turns": [], "learner_wins": [], "opponent": [], "margins": []}
        for r in results:
            for k in stats:
                stats[k].extend(r["stats"][k])
        return batch, stats

    # ------------------------------------------------------------ updates

    def _update(self, batch: dict, ent_coef: float) -> dict:
        cfg = self.config
        obs = torch.from_numpy(batch["obs"])
        cands = torch.from_numpy(batch["cands"])
        masks = torch.from_numpy(batch["masks"])
        slots = torch.from_numpy(batch["slots"])
        old_logp = torch.from_numpy(batch["logps"])
        adv = torch.from_numpy(batch["advantages"])
        rets = torch.from_numpy(batch["returns"])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(slots)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_frac": 0.0}
        updates = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, cfg.minibatch):
                mb = perm[start : start + cfg.minibatch]
                logits, values = self.net(obs[mb], cands[mb], masks[mb])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(slots[mb])
                ratio = torch.exp(logp - old_logp[mb])
                clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
                pg_loss = -torch.min(ratio * adv[mb], clipped * adv[mb]).mean()
                v_loss = ((values - rets[mb]) ** 2).mean()
                entropy = dist.entropy().mean()
                loss = pg_loss + cfg.vf_coef * v_loss - ent_coef * entropy

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optim.step()

                stats["policy_loss"] += float(pg_loss.item())
                stats["value_loss"] += float(v_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["clip_frac"] += float(((ratio - 1).abs() > cfg.clip).float().mean())
                updates += 1
        return {k: v / max(updates, 1) for k, v in stats.items()}

    # ------------------------------------------------------------ evaluation

    def evaluate(self, opponent: str = "greedy", games: int | None = None, pool=None) -> dict:
        cfg = self.config
        games = games or cfg.eval_games
        net_blob = serialize_net(self.net)
        seeds = list(range(50_000, 50_000 + games))
        if pool is None:
            wins, margins = eval_games(net_blob, opponent, seeds, cfg.holdbacks)
        else:
            wins, margins = 0, []
            per = max(2, games // (cfg.workers * 2))
            futs = [
                pool.submit(eval_games, net_blob, opponent, seeds[i : i + per], cfg.holdbacks)
                for i in range(0, games, per)
            ]
            for fut in futs:
                w, m = fut.result()
                wins += w
                margins.extend(m)
        return {
            "opponent": opponent,
            "games": len(margins),
            "win_rate": wins / max(len(margins), 1),
            "mean_margin": float(np.mean(margins)) if margins else 0.0,
        }

    def _update_elo(self, greedy_eval: dict) -> float:
        p = min(max(greedy_eval["win_rate"], 0.01), 0.99)
        rating = ELO_ANCHOR["greedy"] + 400.0 * float(np.log10(p / (1 - p)))
        self.elo[f"ckpt_{self.total_games:07d}"] = round(rating, 1)
        self.elo["latest"] = round(rating, 1)
        return rating

    # ------------------------------------------------------------ main loop

    def train(self, num_games: int, progress_cb=None, log_evals: bool = True) -> None:
        cfg = self.config
        done = 0
        # run boundary: marks where this batch begins so analysis can show
        # "this run" vs cumulative. total_games in the record = start count.
        self._log({"type": "run_start", "run_games": num_games})
        next_eval = ((self.total_games // cfg.eval_every) + 1) * cfg.eval_every
        ctx = get_context("spawn")
        pool = (
            ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx)
            if cfg.workers > 1
            else None
        )
        try:
            while done < num_games:
                t0 = time.time()
                n_games = min(cfg.games_per_iter, num_games - done)
                frac = done / max(num_games, 1)
                ent_coef = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)

                def progress(collected, _done=done):
                    if progress_cb:
                        progress_cb(min(_done + collected, num_games), num_games, None)

                batch, roll_stats = self._collect(pool, n_games, progress)
                self._record_league(roll_stats)
                stats = self._update(batch, ent_coef) if len(batch["slots"]) else {}
                done += n_games
                self.total_games += n_games
                league_games = sum(1 for o in roll_stats["opponent"] if o != "self")
                stats.update(
                    type="iter",
                    games=n_games,
                    league_games=league_games,
                    steps=int(len(batch["slots"])),
                    mean_turns=float(np.mean(roll_stats["turns"])) if roll_stats["turns"] else 0.0,
                    ent_coef=round(ent_coef, 5),
                    seconds=round(time.time() - t0, 2),
                )
                self._log(stats)
                self.save()

                if log_evals and self.total_games >= next_eval:
                    self._run_evals(pool, progress_cb, done, num_games)
                    next_eval += cfg.eval_every

            if log_evals:
                self._run_evals(pool, progress_cb, done, num_games)
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)

    def _run_evals(self, pool, progress_cb, done: int, num_games: int) -> None:
        from .playstyle import playstyle_metrics
        from .probes import run_probes

        self.save(snapshot=True)  # snapshot first so the league can use it
        for opp in ("greedy", "random"):
            ev = self.evaluate(opp, pool=pool)
            ev["type"] = "eval"
            if opp == "greedy":
                ev["elo"] = round(self._update_elo(ev), 1)
            self._log(ev)
            if progress_cb:
                progress_cb(done, num_games, ev)
        style = playstyle_metrics(self.net, games=40, holdbacks=self.config.holdbacks)
        style["type"] = "playstyle"
        self._log(style)
        probes = {"type": "probes", "results": run_probes(self.net, self.config.holdbacks)}
        self._log(probes)
        self.save()
