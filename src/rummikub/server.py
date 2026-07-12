"""Local web interface: train, watch playback, play vs the AI, see stats.

Run with:  uv run uvicorn rummikub.server:app --port 8765
Training runs as a subprocess (scripts/train.py) writing runs/status.json,
so it survives page reloads and the UI just polls status.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .agents import make_agent
from .game import Game
from .rl.policy import PolicyAgent, PolicyNet
from .tiles import kinds_from_counts, tile_name

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path(os.environ.get("RUMMIKUB_RUNS_DIR", ROOT / "runs"))
WEB_DIR = ROOT / "web"

app = FastAPI(title="rummikub-rl")

_train_proc: subprocess.Popen | None = None
_sessions: dict[str, dict] = {}
_net_cache: dict[str, tuple[float, PolicyNet]] = {}


# ------------------------------------------------------------ helpers


def load_policy_net(name: str) -> PolicyNet:
    """Load a checkpoint by name ('latest' or 'ckpt_0000200'), with caching."""
    from .rl.ppo import CheckpointVersionError, load_checkpoint

    path = RUNS_DIR / "checkpoints" / f"{name}.pt"
    if not path.exists():
        raise HTTPException(404, f"checkpoint {name!r} not found — train first")
    mtime = path.stat().st_mtime
    cached = _net_cache.get(name)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        ckpt = load_checkpoint(path)
    except CheckpointVersionError as e:
        raise HTTPException(409, str(e)) from None
    net = PolicyNet()
    net.load_state_dict(ckpt["model"])
    net.eval()
    _net_cache[name] = (mtime, net)
    return net


def build_agent(spec: str, seed: int | None = None):
    """spec: 'greedy' | 'random' | 'latest' | 'ckpt_*' -> Agent."""
    if spec in ("greedy", "random"):
        return make_agent(spec, seed=seed)
    return PolicyAgent(load_policy_net(spec), seed=seed, sample=False)


def describe_play(play) -> str:
    if play.action == "draw":
        return "Draw a tile"
    names = " ".join(tile_name(k) for k in kinds_from_counts(play.rack_used))
    what = {
        "initial": "Initial meld",
        "max_tiles": "Play (most tiles)",
        "max_value": "Play (most points)",
    }.get(play.label, "Play")
    if play.label.startswith("hold_"):
        held = tile_name(int(play.label.removeprefix("hold_")))
        what = f"Play but hold a {held}"
    return f"{what}: {names}  ({play.tiles} tiles, {play.shed_value} pts)"


def game_state_payload(game: Game, human_seat: int) -> dict:
    over = any(int(r.sum()) == 0 for r in game.racks) or game._all_passed_recently()
    payload = {
        "over": over,
        "turn": game.turn,
        "current": game.current,
        "human_seat": human_seat,
        "your_rack": [tile_name(k) for k in kinds_from_counts(game.racks[human_seat])],
        "opp_rack_size": int(game.racks[1 - human_seat].sum()),
        "melds": [[tile_name(k) for k in m] for m in game.table_melds],
        "pool_size": len(game.pool),
        "has_melded": game.has_melded[human_seat],
        "candidates": [],
        "winner": None,
    }
    if over:
        empty = [p for p in range(game.n) if int(game.racks[p].sum()) == 0]
        if empty:
            payload["winner"] = empty[0]
        else:  # exhaustion
            from .tiles import counts_value

            payload["winner"] = int(np.argmin([counts_value(r) for r in game.racks]))
    elif game.current == human_seat:
        payload["candidates"] = [describe_play(p) for p in game.candidates()]
    return payload


# ------------------------------------------------------------ status / training


class TrainRequest(BaseModel):
    games: int = 200


@app.get("/api/status")
def status() -> dict:
    st = {"state": "idle"}
    status_path = RUNS_DIR / "status.json"
    if status_path.exists():
        st = json.loads(status_path.read_text())
        if st.get("state") == "running":
            pid = st.get("pid")
            alive = _train_proc is not None and _train_proc.poll() is None
            if not alive and pid:
                try:
                    os.kill(pid, 0)
                    alive = True
                except (OSError, ProcessLookupError):
                    alive = False
            if not alive:
                st["state"] = "stale"  # process died without finishing
    ckpts = sorted(
        p.stem for p in (RUNS_DIR / "checkpoints").glob("ckpt_*.pt")
    ) if (RUNS_DIR / "checkpoints").exists() else []
    st["checkpoints"] = ckpts
    st["has_latest"] = (RUNS_DIR / "checkpoints" / "latest.pt").exists()
    return st


@app.post("/api/train")
def start_training(req: TrainRequest) -> dict:
    global _train_proc
    st = status()
    if st.get("state") == "running":
        raise HTTPException(409, "a training run is already in progress")
    if not (1 <= req.games <= 100_000):
        raise HTTPException(400, "games must be between 1 and 100000")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    # write status *before* spawning so the UI never sees a stale "idle"
    prev_total = 0
    latest = RUNS_DIR / "checkpoints" / "latest.pt"
    if latest.exists():
        try:
            import torch

            prev_total = int(
                torch.load(latest, map_location="cpu", weights_only=False).get("total_games", 0)
            )
        except Exception:
            pass
    (RUNS_DIR / "status.json").write_text(
        json.dumps(
            {
                "state": "running",
                "run_games": req.games,
                "done": 0,
                "total_games": prev_total,
                "elapsed_s": 0,
                "eta_s": None,
                "last_eval": {},
            }
        )
    )
    _train_proc = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "train.py"),
         "--games", str(req.games), "--runs-dir", str(RUNS_DIR)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=(RUNS_DIR / "train_stderr.log").open("w"),
    )
    return {"started": True, "games": req.games, "pid": _train_proc.pid}


@app.post("/api/train/stop")
def stop_training() -> dict:
    st = json.loads((RUNS_DIR / "status.json").read_text()) if (RUNS_DIR / "status.json").exists() else {}
    pid = st.get("pid")
    stopped = False
    if _train_proc is not None and _train_proc.poll() is None:
        _train_proc.terminate()
        stopped = True
    elif pid and st.get("state") == "running":
        try:
            os.kill(pid, 15)
            stopped = True
        except (OSError, ProcessLookupError):
            pass
    return {"stopped": stopped}


@app.get("/api/history")
def history() -> dict:
    path = RUNS_DIR / "history.jsonl"
    out = {
        "iters": [], "evals": [], "playstyle": [], "probes": [],
        "run_starts": [], "league": {}, "elo": {},
    }
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            kind = rec.get("type")
            if kind == "eval":
                out["evals"].append(rec)
            elif kind == "iter":
                out["iters"].append(rec)
            elif kind == "playstyle":
                out["playstyle"].append(rec)
            elif kind == "probes":
                out["probes"].append(rec)
            elif kind == "run_start":
                out["run_starts"].append(rec)
    # cutoff for "current batch" filtering: lifetime games when the most
    # recent training run began
    out["current_run_start"] = (
        out["run_starts"][-1]["total_games"] if out["run_starts"] else 0
    )
    league_path = RUNS_DIR / "league.json"
    if league_path.exists():
        out["league"] = json.loads(league_path.read_text())
    elo_path = RUNS_DIR / "elo.json"
    if elo_path.exists():
        out["elo"] = json.loads(elo_path.read_text())
    return out


# ------------------------------------------------------------ playback


class PlaybackRequest(BaseModel):
    model_a: str = "latest"
    model_b: str = "self"  # "self" mirrors model_a
    seed: int | None = None


@app.post("/api/playback")
def playback(req: PlaybackRequest) -> dict:
    from .rl.introspect import introspected_game

    seed = req.seed if req.seed is not None else int(np.random.default_rng().integers(1, 10**9))
    spec_b = req.model_a if req.model_b == "self" else req.model_b
    agents = [build_agent(req.model_a, seed=seed), build_agent(spec_b, seed=seed + 1)]
    # holdbacks=4 matches training: trained policies get their full action space
    game = introspected_game(agents, seed=seed, holdbacks=4)
    winner, scores = _final_result(game)
    return {
        "seed": seed,
        "players": [req.model_a, spec_b],
        "winner": winner,
        "scores": scores,
        "turns": game.turn,
        "snapshots": game.snapshots,
    }


def _final_result(game: Game) -> tuple[int, list[int]]:
    from .tiles import counts_value

    rack_values = [counts_value(r) for r in game.racks]
    empty = [p for p in range(game.n) if int(game.racks[p].sum()) == 0]
    winner = empty[0] if empty else int(np.argmin(rack_values))
    scores = [0] * game.n
    for q in range(game.n):
        if q != winner:
            scores[q] = -(rack_values[q] - rack_values[winner])
    scores[winner] = -sum(scores)
    return winner, scores


# ------------------------------------------------------------ play vs model


class NewGameRequest(BaseModel):
    model: str = "latest"
    human_first: bool = True
    seed: int | None = None


class MoveRequest(BaseModel):
    game_id: str
    choice: int


def _advance_ai(session: dict) -> list[str]:
    """Run AI turns until it's the human's turn or the game ends."""
    game: Game = session["game"]
    human = session["human_seat"]
    log = []
    while game.current != human:
        if any(int(r.sum()) == 0 for r in game.racks) or game._all_passed_recently():
            break
        before = len(game.snapshots)
        winner = game.step()
        snap = game.snapshots[before] if len(game.snapshots) > before else None
        if snap:
            action = snap["action"]
            if action == "meld":
                log.append(f"AI played {snap['tiles_played']} tiles ({snap['label']})")
            else:
                log.append(f"AI {'drew a tile' if action == 'draw' else 'passed'}")
        if winner is not None:
            break
    return log


@app.post("/api/game/new")
def new_game(req: NewGameRequest) -> dict:
    seed = req.seed if req.seed is not None else int(np.random.default_rng().integers(1, 10**9))
    human_seat = 0
    ai = build_agent(req.model, seed=seed)
    agents = [None, ai]
    game = Game(
        agents,
        seed=seed,
        first_player=0 if req.human_first else 1,
        record_playback=True,
        holdbacks=4,  # human + policy both get the full candidate set
    )
    game_id = uuid.uuid4().hex[:12]
    session = {"game": game, "human_seat": human_seat, "model": req.model}
    _sessions[game_id] = session
    if len(_sessions) > 20:  # drop oldest sessions
        for k in list(_sessions)[: len(_sessions) - 20]:
            del _sessions[k]
    ai_log = _advance_ai(session)
    payload = game_state_payload(game, human_seat)
    payload.update(game_id=game_id, ai_log=ai_log, model=req.model, seed=seed)
    return payload


@app.post("/api/game/move")
def game_move(req: MoveRequest) -> dict:
    session = _sessions.get(req.game_id)
    if session is None:
        raise HTTPException(404, "unknown or expired game")
    game: Game = session["game"]
    human = session["human_seat"]
    if game.current != human:
        raise HTTPException(400, "not your turn")
    n_candidates = len(game.candidates())
    if not (0 <= req.choice < n_candidates):
        raise HTTPException(400, "invalid choice")
    winner = game.step(external_choice=req.choice)
    ai_log = [] if winner is not None else _advance_ai(session)
    payload = game_state_payload(game, human)
    payload.update(game_id=req.game_id, ai_log=ai_log, model=session["model"])
    return payload


# ------------------------------------------------------------ evaluation


class EvalRequest(BaseModel):
    opponent: str = "greedy"
    games: int = 30
    model: str = "latest"


@app.post("/api/evaluate")
def evaluate(req: EvalRequest) -> dict:
    if not (2 <= req.games <= 200):
        raise HTTPException(400, "games must be 2..200")
    agent = build_agent(req.model)
    wins = 0
    margins = []
    for i in range(req.games):
        opp = make_agent(req.opponent, seed=70_000 + i)
        seats = [agent, opp] if i % 2 == 0 else [opp, agent]
        me = 0 if i % 2 == 0 else 1
        result = Game(seats, seed=30_000 + i, first_player=i % 2, holdbacks=4).play()
        wins += result.winner == me
        margins.append(result.scores[me])
    return {
        "model": req.model,
        "opponent": req.opponent,
        "games": req.games,
        "win_rate": wins / req.games,
        "mean_margin": float(np.mean(margins)),
    }


# ------------------------------------------------------------ matchup matrix


class MatchupRequest(BaseModel):
    models: list[str]
    games: int = 30


@app.post("/api/matchup")
def matchup(req: MatchupRequest) -> dict:
    """Round-robin win-rate matrix over the given model specs."""
    from .rl.rollout import eval_games, serialize_net

    if not (2 <= len(req.models) <= 8):
        raise HTTPException(400, "pick 2-8 models")
    if not (4 <= req.games <= 200):
        raise HTTPException(400, "games must be 4..200")

    def spec_path(name: str) -> str:
        if name in ("greedy", "random"):
            return name
        return str(RUNS_DIR / "checkpoints" / f"{name}.pt")

    matrix: dict[str, dict[str, float | None]] = {}
    for a in req.models:
        matrix[a] = {}
        for b in req.models:
            if a == b:
                matrix[a][b] = None
                continue
            seeds = list(range(60_000, 60_000 + req.games))
            if a in ("greedy", "random"):
                if b in ("greedy", "random"):
                    # bot vs bot: play directly
                    wins = 0
                    for i, seed in enumerate(seeds):
                        seats = [build_agent(a, seed=seed), build_agent(b, seed=seed + 1)]
                        if i % 2:
                            seats.reverse()
                        me = i % 2  # seat of model a
                        r = Game(seats, seed=seed, first_player=i % 2, holdbacks=4).play()
                        wins += r.winner == me
                    matrix[a][b] = wins / req.games
                else:
                    net = load_policy_net(b)
                    wins, _ = eval_games(serialize_net(net), a, seeds, holdbacks=4)
                    matrix[a][b] = 1.0 - wins / req.games  # a's win rate
            else:
                net = load_policy_net(a)
                wins, _ = eval_games(serialize_net(net), spec_path(b), seeds, holdbacks=4)
                matrix[a][b] = wins / req.games
    return {"models": req.models, "games": req.games, "matrix": matrix}


# ------------------------------------------------------------ static


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
