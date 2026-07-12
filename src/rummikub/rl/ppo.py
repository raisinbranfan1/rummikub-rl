"""PPO self-play trainer for two-player Rummikub.

Both seats are played by the current policy (sampling from its action
distribution); every decision from both seats becomes a training step with a
terminal reward of +1 (win) / -1 (loss). Advantages use GAE over each
player's own decision sequence.

Artifacts live in a runs directory (default ``runs/``):

- ``checkpoints/latest.pt``           rolling checkpoint (model+optim+counters)
- ``checkpoints/ckpt_<games>.pt``     periodic snapshots for playback/compare
- ``history.jsonl``                   one line per PPO iteration / evaluation
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..agents import make_agent
from ..game import Game
from .features import featurize_step
from .policy import PolicyAgent, PolicyNet

DEFAULT_RUNS_DIR = Path("runs")


@dataclass
class TrainConfig:
    games_per_iter: int = 24
    epochs: int = 4
    minibatch: int = 512
    lr: float = 3e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    holdbacks: int = 3  # extra hold-back candidates the policy may pick
    eval_every: int = 200  # games between eval + snapshot
    eval_games: int = 50


@dataclass
class GameBatch:
    obs: list = field(default_factory=list)
    cands: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    slots: list = field(default_factory=list)
    logps: list = field(default_factory=list)
    values: list = field(default_factory=list)
    advantages: list = field(default_factory=list)
    returns: list = field(default_factory=list)
    turns: list = field(default_factory=list)  # per-game lengths
    winner_tiles_left: list = field(default_factory=list)


class Trainer:
    def __init__(self, runs_dir: Path | str = DEFAULT_RUNS_DIR, config: TrainConfig | None = None):
        self.runs_dir = Path(runs_dir)
        self.ckpt_dir = self.runs_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.runs_dir / "history.jsonl"
        self.config = config or TrainConfig()
        self.net = PolicyNet()
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.config.lr)
        self.total_games = 0
        self.rng = np.random.default_rng(0)
        latest = self.ckpt_dir / "latest.pt"
        if latest.exists():
            self.load(latest)

    # ------------------------------------------------------------ persistence

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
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
            "saved_at": time.time(),
        }
        torch.save(ckpt, self.ckpt_dir / "latest.pt")
        if snapshot:
            torch.save(ckpt, self.ckpt_dir / f"ckpt_{self.total_games:07d}.pt")

    def _log(self, record: dict) -> None:
        record["total_games"] = self.total_games
        record["time"] = time.time()
        with open(self.history_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------ rollouts

    def _play_selfplay_game(self, batch: GameBatch, seed: int) -> None:
        cfg = self.config
        agents = [None, None]  # we drive both seats manually to capture logps
        game = Game(agents, seed=seed, first_player=seed % 2, holdbacks=cfg.holdbacks)
        # per-seat trajectories: indices into the (global) batch arrays
        traj: list[list[int]] = [[], []]
        winner = None
        with torch.no_grad():
            while game.turn < 2000:
                p = game.current
                plays = game.candidates()
                obs = game.observation(p)
                o, c, m, idx_map = featurize_step(obs, plays)
                logits, value = self.net(
                    torch.from_numpy(o).unsqueeze(0),
                    torch.from_numpy(c).unsqueeze(0),
                    torch.from_numpy(m).unsqueeze(0),
                )
                dist = torch.distributions.Categorical(logits=logits[0])
                slot = int(dist.sample().item())
                logp = float(dist.log_prob(torch.tensor(slot)).item())
                choice = idx_map[slot] if slot < len(idx_map) else idx_map[-1]

                traj[p].append(len(batch.obs))
                batch.obs.append(o)
                batch.cands.append(c)
                batch.masks.append(m)
                batch.slots.append(slot)
                batch.logps.append(logp)
                batch.values.append(float(value.item()))
                # placeholders, filled in index-aligned once the game ends
                batch.advantages.append(0.0)
                batch.returns.append(0.0)

                winner = game.step(external_choice=choice)
                if winner is not None or game._all_passed_recently():
                    break
        if winner is None:  # exhaustion: lower rack value wins
            from ..tiles import counts_value

            vals = [counts_value(r) for r in game.racks]
            winner = int(np.argmin(vals))
        batch.turns.append(game.turn)
        loser = 1 - winner
        batch.winner_tiles_left.append(int(game.racks[loser].sum()))

        # GAE per player over their own decisions; terminal reward only.
        for p in range(2):
            idxs = traj[p]
            if not idxs:
                continue
            reward = 1.0 if p == winner else -1.0
            vals = [batch.values[i] for i in idxs]
            adv = np.zeros(len(idxs), dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(len(idxs))):
                v_next = vals[t + 1] if t + 1 < len(idxs) else 0.0
                r_t = reward if t == len(idxs) - 1 else 0.0
                delta = r_t + cfg.gamma * v_next - vals[t]
                last_gae = delta + cfg.gamma * cfg.lam * last_gae
                adv[t] = last_gae
            for t, i in enumerate(idxs):
                batch.advantages[i] = float(adv[t])
                batch.returns[i] = float(adv[t] + vals[t])

    # ------------------------------------------------------------ updates

    def _update(self, batch: GameBatch) -> dict:
        cfg = self.config
        obs = torch.from_numpy(np.stack(batch.obs))
        cands = torch.from_numpy(np.stack(batch.cands))
        masks = torch.from_numpy(np.stack(batch.masks))
        slots = torch.tensor(batch.slots, dtype=torch.long)
        old_logp = torch.tensor(batch.logps, dtype=torch.float32)
        adv = torch.tensor(batch.advantages, dtype=torch.float32)
        rets = torch.tensor(batch.returns, dtype=torch.float32)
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
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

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

    def evaluate(self, opponent: str = "greedy", games: int | None = None) -> dict:
        games = games or self.config.eval_games
        agent = PolicyAgent(self.net, sample=False)
        wins = 0
        margins = []
        for i in range(games):
            opp = make_agent(opponent, seed=90_000 + i)
            seats = [agent, opp] if i % 2 == 0 else [opp, agent]
            me = 0 if i % 2 == 0 else 1
            result = Game(seats, seed=50_000 + i, first_player=i % 2).play()
            wins += result.winner == me
            margins.append(result.scores[me])
        return {
            "opponent": opponent,
            "games": games,
            "win_rate": wins / games,
            "mean_margin": float(np.mean(margins)),
        }

    # ------------------------------------------------------------ main loop

    def train(self, num_games: int, progress_cb=None, log_evals: bool = True) -> None:
        cfg = self.config
        done = 0
        next_eval = ((self.total_games // cfg.eval_every) + 1) * cfg.eval_every
        while done < num_games:
            t0 = time.time()
            batch = GameBatch()
            n_games = min(cfg.games_per_iter, num_games - done)
            for g in range(n_games):
                seed = int(self.rng.integers(1, 2**31 - 1))
                self._play_selfplay_game(batch, seed)
                if progress_cb:
                    progress_cb(done + g + 1, num_games, None)
            stats = self._update(batch)
            done += n_games
            self.total_games += n_games
            stats.update(
                type="iter",
                games=n_games,
                steps=len(batch.slots),
                mean_turns=float(np.mean(batch.turns)),
                mean_loser_tiles=float(np.mean(batch.winner_tiles_left)),
                seconds=time.time() - t0,
            )
            self._log(stats)
            self.save()

            if log_evals and self.total_games >= next_eval:
                for opp in ("greedy", "random"):
                    ev = self.evaluate(opp)
                    ev["type"] = "eval"
                    self._log(ev)
                    if progress_cb:
                        progress_cb(done, num_games, ev)
                self.save(snapshot=True)
                next_eval += cfg.eval_every

        # end-of-run eval + snapshot so short runs still get history points
        if log_evals:
            for opp in ("greedy", "random"):
                ev = self.evaluate(opp)
                ev["type"] = "eval"
                self._log(ev)
                if progress_cb:
                    progress_cb(done, num_games, ev)
        self.save(snapshot=True)
