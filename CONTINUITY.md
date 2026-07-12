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
- **Milestone 3 Stage 1 — DONE (2026-07-11)**: throughput (~19k games/hour:
  multiprocess rollouts + cached solver transitions, ~12× vs milestone 2) +
  intelligence upgrades: tile-counting/opponent-signal observations
  (FEATURE_VERSION 2, 171-dim obs), psychological candidate set (hold-back
  sweep, hold_joker, initial-meld sandbag, defensive arrangements), league
  training vs frozen snapshots + greedy (PFSP-lite), margin-shaped reward,
  Elo ladder (greedy = 1500).
- **Milestone 3 Stage 2 — DONE (2026-07-11)**: analysis suite — win-prob
  curve + per-turn "AI's view" (candidate probabilities) on playback,
  playstyle-evolution charts, behavior probes (5 constructed scenarios in
  rl/probes.py, logged each eval + scripts/backfill_analysis.py), matchup
  matrix in the UI, opening-rack analysis (scripts/analyze_openings.py),
  HTML report generator (scripts/report.py). `Game.from_position` builds
  constructed positions.
- **NEXT**: the user runs an overnight training run (~100k+ games), then we
  interpret results together (playstyle evolution, probe trends, Elo). Later
  levers if strength plateaus: net capacity, K-best solver enumeration,
  reward tuning, Rust solver port for 10x more games.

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

## Standing rules (user-mandated)

- **NEVER reset the AI to scratch without an explicit user prompt.** Nightly
  runs accumulate: training always resumes from `runs/checkpoints/latest.pt`
  (built into `Trainer.__init__`; pinned by
  `test_training_accumulates_across_runs`). Do not delete `runs/`, and treat
  anything that orphans checkpoints (FEATURE_VERSION bump, PolicyNet
  architecture change) as destroying days of compute — warn explicitly and
  get a fresh, specific yes first.
- Every `scripts/train.py` invocation logs a `run_start` record; analysis
  supports both scopes — "current training batch" and cumulative (Stats-tab
  toggle, `scripts/report.py --scope run|all`).

## Known findings & gotchas

- **Random-over-candidates is already strong** (greedy only wins 50.8% vs
  random over 1000 games) because every candidate is solver-optimal. Don't
  expect huge win-rate jumps from RL; the learnable edge is hold-back/draw
  subtleties. Judge progress vs *greedy* by Elo/margin, not just win rate.
- Rummikub is high-variance; evaluations need ≥200 games for ±3% precision.
- Throughput ≈ 19k games/hour (8 workers, M-series). One overnight run
  ≈ 100–150k games. The dominant per-turn cost is the solver; its
  `_number_transitions` lru_cache is the key optimization — clearing or
  keying it wrong is a 5× regression.
- **FEATURE_VERSION (rl/features.py) gates checkpoints.** Changing any obs
  or candidate feature requires bumping it, which orphans all prior
  checkpoints (the UI reports a friendly 409). Old `runs/` must be deleted.
- Multiprocessing uses spawn: rollout entry points live at module level in
  `rl/rollout.py`; anything they touch must be picklable/import-safe.
  Heredoc/`<stdin>` Python cannot spawn workers — use a real script file.
- League opponents are argmax-frozen; only the learner seat's decisions
  train in league games. `runs/league.json` tracks per-opponent win rates.
- `MAX_OPEN_RUNS = 2` per color in the solver: exotic 3-parallel-run
  arrangements are unreachable, harmless in practice (see solver.py docs).
- Engine invariants are enforced every meld play (`Game._validate_meld_play`)
  — a `RuleViolation` means a solver bug, not a bad agent.
- Playback/human/eval games run with `holdbacks=4` to match training; a
  policy evaluated with holdbacks=0 loses its hold/defensive action space.

## Testing

`tests/test_melds.py` (rules), `test_solver.py` (DP incl. jokers/rearrange),
`test_game.py` (engine), `test_simulation.py` (full-game invariants),
`test_rl.py` (featurization, masking, PPO smoke run, playback, external
choice). Run `uv run pytest -q` before pushing — all green expected.

## Conventions

- Python 3.11+, `uv` for env; count vectors (`np.int8[53]`) everywhere.
- Commit style: descriptive subject + bullet body; Co-Authored-By Claude.
- The web UI has no build step — plain HTML/JS in `web/index.html`.
