# rummikub-rl

A digital implementation of base **Rummikub** built for AI research: a rules
engine, an exact move solver, baseline agents, and a batch self-play
simulation framework. The end goal is reinforcement-learning self-play — two
agents playing millions of games against each other — and post-hoc analysis
of what optimal play looks like.

## Rules implemented (base game)

- 106 tiles: numbers 1–13 in four colors × 2 copies, plus 2 jokers; 14 tiles
  per starting rack, 2–4 players.
- Melds: **groups** (3–4 same number, distinct colors) and **runs** (3+
  consecutive, one color, no wrap-around). Jokers substitute for any tile.
- **Initial meld**: a player's first play must be rack-only melds totaling
  ≥ 30 points (jokers count as the tile they represent), with no table
  manipulation on that play.
- After melding, a turn either plays ≥ 1 rack tile — with arbitrary
  rearrangement of the table, as long as every meld is valid at end of turn —
  or draws a tile (passes if the pool is empty).
- First empty rack wins; losers score minus their remaining rack value
  (joker = 30), the winner scores the sum. Exhausted-pool rounds go to the
  lowest rack value.

## Architecture

The key design decision is the **action space**. Finding the best play in
Rummikub — including rearranging the whole table — is a hard combinatorial
problem, so raw tile-by-tile actions are hopeless for RL. Instead:

> Each turn, an exact solver enumerates a small set of candidate plays
> (max-tiles, max-value, hold-back variants, draw), and the agent — random,
> greedy, or eventually a learned policy — picks one.

```
src/rummikub/
├── tiles.py      # tile encoding; racks/table/pool are 53-length count vectors
├── melds.py      # group/run validation with jokers, meld scoring
├── solver.py     # exact DP over numbers 1..13; candidate play enumeration
├── game.py       # GameState, turn loop, rule enforcement, scoring
├── agents/       # Agent interface + random / greedy baselines
├── simulate.py   # parallel batch self-play with per-turn logging
└── analysis.py   # win rates, game length, tempo stats, plots
```

The solver is the classic Rummikub dynamic program (cf. van Rijn et al.,
*Endgame analysis of Rummikub*): sweep numbers 1→13, tracking per color the
lengths of open runs (capped at 3) plus remaining jokers, deciding at each
number which runs extend/end/start and which tiles feed same-number groups.
It is exact under a ≤ 2-open-runs-per-color restriction (see the module
docstring in `solver.py`), handles both jokers in the DP state, and
reconstructs the concrete new table arrangement for every candidate play.

## The web interface

```bash
uv run uvicorn rummikub.server:app --port 8765   # open http://localhost:8765
```

Four tabs, designed for a "sit down and use it daily" workflow:

- **Train** — pick a number of self-play games, hit start; live progress bar,
  lifetime game counter, ETA, and evaluation history. Training runs as a
  subprocess and survives page reloads; it resumes from the latest
  checkpoint automatically.
- **Watch** — play any checkpoint against itself, greedy, random, or an
  older checkpoint, then step through the full game turn by turn (slider +
  auto-play), seeing both racks and every table rearrangement.
- **Play** — take a seat against the current model: your rack, the table,
  and solver-enumerated candidate moves as buttons.
- **Stats** — win-rate and Elo charts over training, playstyle-evolution
  charts (hold-back / defensive / joker-keeping / draw rates), behavior-probe
  results, league table, an on-demand matchup matrix between any
  checkpoints/baselines, and one-click evaluations.

The Watch tab doubles as an introspection tool: a win-probability curve
shows what each AI believed turn by turn, and an "AI's view" panel lists
every candidate it considered with the probability it assigned — so you can
see *why* it sandbagged, blocked, or kept its joker.

## RL design

PPO league self-play (`src/rummikub/rl/`), built to cover every strategic
("psychological") dimension of human Rummikub play:

- **Observations** include the *unseen* tile distribution (deck − table −
  own rack: tile counting), opponent draw history (a draw reveals they had
  no play), meld tempo, and joker locations — everything a card-counting
  human tracks.
- **Candidates** go beyond max-tiles/max-value: hold-back variants of every
  played kind (sandbagging), *hold_joker* (joker timing), initial-meld
  sandbags that still clear 30, and *defensive* arrangements — same tiles
  played, table arranged to minimize opponent attachment points (blocking).
- **Training** mixes mirror self-play with **league games** against frozen
  snapshots and the greedy baseline (PFSP-lite: opponents that beat the
  current policy are sampled more), preventing self-play drift. Rewards are
  terminal ±1 plus a margin bonus; an **Elo ladder** (greedy = 1500) tracks
  progress across checkpoints.
- **Throughput**: multiprocess rollout workers + a memoized solver
  transition table give ~19k games/hour on an M-series laptop — an
  overnight run is ~100–150k games.

Checkpoints (feature-versioned), `history.jsonl`, `league.json`, `elo.json`,
and live `status.json` land in `runs/`.

## Usage

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                          # rules, solver, invariants, RL

# simulate 1000 greedy-vs-random games in parallel
uv run python scripts/run_sim.py --games 1000 --agents greedy random --seed 42

# summary stats + plots from the logs
uv run python scripts/analyze.py --data data
```

`run_sim.py` writes `games.csv` (one row per game: winner, scores, length)
and `turns.csv` (one row per turn: action, tiles played, rack sizes) for
analysis in pandas or anything else.

### Programmatic use

```python
from rummikub.game import Game
from rummikub.agents import make_agent

game = Game([make_agent("greedy", seed=1), make_agent("random", seed=2)], seed=0)
result = game.play()
print(result.winner, result.scores, result.turns)
```

## First finding (1000 games, seed 42)

Greedy (always max-tiles) beats random-over-candidates only **50.8%** of the
time — yet crushes an always-draw agent 60/60. This is not a bug; it is a
property of the action-space design: since *every* candidate is produced by
the exact solver, even a random policy plays near-optimally. Luck of the
draw dominates the small remaining edge (greedy melds first on turn ~6.4 vs
~8.6, draws 60% vs 70% of turns). The interesting skill left to learn —
when to hold tiles back, when to draw strategically, joker timing — is
precisely what milestone 2's RL policy will target.

## Roadmap

- **Milestone 1 — done**: engine + solver + baselines + simulation + analysis.
- **Milestone 2 — done**: PPO self-play training + checkpoints + web UI
  (train / watch / play / stats).
- **Milestone 3 — next**: long training runs and analysis of learned play at
  scale — value of holding tiles vs. shedding, joker timing, initial-meld
  tempo, opening-rack win-probability estimates.
- Performance work as needed: the solver is pure Python (~1–100 ms per
  position); candidates are multiprocess rollouts, then Rust/numba ports if
  RL throughput demands it.

See `CONTINUITY.md` for full project state and architecture decisions.
