# CONTINUITY — project state & context

*Purpose: everything a fresh session (human or AI) needs to continue this
project. Update this file whenever milestones land or decisions change.*
*Last updated: 2026-07-11.*

## The goal

Two AIs learn Rummikub (base game, 2-player focus) by RL self-play; analyze
many simulated games to understand optimal play. Owner wants a daily-driver
web UI: run training, watch the current model play, see progress/stats, and
occasionally play against it. Public repo:
https://github.com/raisinbranfan1/rummikub-rl

## Status

- **Milestone 1 — DONE (2026-07-11)**: engine, exact DP solver, greedy/random
  baselines, parallel simulation, analysis. 67+ tests.
- **Milestone 2 — DONE (2026-07-11)**: PPO self-play trainer, checkpoints +
  history, FastAPI web UI (Train / Watch / Play / Stats tabs).
- **Milestone 3 — NEXT**: longer training runs; analysis of learned play at
  scale (hold-back value, joker timing, opening-rack win probability).

## How to run

```bash
uv sync                    # deps (torch, fastapi, ...)
uv run pytest              # full test suite
uv run uvicorn rummikub.server:app --port 8765   # web UI at localhost:8765
uv run python scripts/train.py --games 500       # headless training
uv run python scripts/run_sim.py --games 1000 --agents greedy random
```

Training artifacts live in `runs/` (gitignored): `checkpoints/latest.pt`
(rolling, resumed automatically), `checkpoints/ckpt_<games>.pt` (snapshots
each eval for playback comparison), `history.jsonl` (iter + eval records),
`status.json` (live progress; the UI polls it).

## Architecture decisions (the important ones)

1. **Action space = solver-enumerated candidates.** The solver
   (`src/rummikub/solver.py`) computes optimal table rearrangements via exact
   DP over numbers 1..13 (both jokers in the DP state, run lengths capped at
   3, ≤2 open runs per color). Candidates per turn: max-tiles, max-value,
   hold-back variants (`holdbacks` param), draw. The RL policy picks among
   candidates — it does not place tiles.
2. **Policy = candidate scorer** (`src/rummikub/rl/policy.py`): encoder MLP
   over obs (rack/table count vectors + scalars) + per-candidate scorer +
   value head. Small net (~60k params); the solver carries the game
   knowledge.
3. **PPO self-play** (`src/rummikub/rl/ppo.py`): both seats sample from the
   current policy; terminal ±1 reward; GAE per player; training resumes from
   `latest.pt` automatically. Config in `TrainConfig` (holdbacks=3 during
   training so the policy can learn to hold tiles).
4. **Web UI** (`src/rummikub/server.py` + `web/index.html`, vanilla JS):
   training runs as a *subprocess* of the server (survives page reloads;
   status via `runs/status.json`). Playback = full game with
   `record_playback=True` snapshots. Human play = agent-less seat driven by
   `Game.step(external_choice=...)`.

## Known findings & gotchas

- **Random-over-candidates is already strong** (greedy only wins 50.8% vs
  random over 1000 games) because every candidate is solver-optimal. Don't
  expect huge win-rate jumps from RL; the learnable edge is hold-back/draw
  subtleties. Judge progress vs *greedy* and by margin, not just win rate.
- Rummikub is high-variance; evaluations need ≥200 games for ±3% precision.
- Solver: pure Python, ~1–130 ms/position (worst on huge tables). If RL
  throughput becomes the bottleneck: multiprocess rollout collection first,
  then consider a Rust/numba solver port.
- Self-play games with a sampling policy run ~2.5 s/game; a 200-game run is
  ~8 min on the owner's machine.
- `MAX_OPEN_RUNS = 2` per color in the solver: exotic 3-parallel-run
  arrangements are unreachable, harmless in practice (see solver.py docs).
- Engine invariants are enforced every meld play (`Game._validate_meld_play`)
  — a `RuleViolation` means a solver bug, not a bad agent.

## Testing

`tests/test_melds.py` (rules), `test_solver.py` (DP incl. jokers/rearrange),
`test_game.py` (engine), `test_simulation.py` (full-game invariants),
`test_rl.py` (featurization, masking, PPO smoke run, playback, external
choice). Run `uv run pytest -q` before pushing — all green expected.

## Conventions

- Python 3.11+, `uv` for env; count vectors (`np.int8[53]`) everywhere.
- Commit style: descriptive subject + bullet body; Co-Authored-By Claude.
- The web UI has no build step — plain HTML/JS in `web/index.html`.
