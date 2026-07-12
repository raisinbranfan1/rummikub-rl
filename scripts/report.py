#!/usr/bin/env python
"""Generate a self-contained HTML training report from runs/.

Charts (matplotlib PNGs, base64-inlined): Elo, win rates, playstyle
evolution; tables: league, probes, config. One file you can archive or share.

    uv run python scripts/report.py            # -> runs/report/report.html
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_history(runs: Path, scope: str = "all") -> dict:
    out: dict = {"iter": [], "eval": [], "playstyle": [], "probes": [], "run_start": []}
    path = runs / "history.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            out.setdefault(rec.get("type", "other"), []).append(rec)
    if scope == "run" and out["run_start"]:
        cutoff = out["run_start"][-1].get("total_games", 0)
        for key in ("iter", "eval", "playstyle", "probes"):
            out[key] = [r for r in out[key] if r.get("total_games", 0) > cutoff]
    for key in ("playstyle", "probes", "eval"):
        out[key].sort(key=lambda r: r.get("total_games", 0))
    return out


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def img(b64: str) -> str:
    return f'<img src="data:image/png;base64,{b64}" style="max-width:100%">'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--scope", choices=("all", "run"), default="all",
                    help="'all' = cumulative across every run; 'run' = latest batch only")
    args = ap.parse_args()
    runs = args.runs_dir
    h = read_history(runs, scope=args.scope)
    league = json.loads((runs / "league.json").read_text()) if (runs / "league.json").exists() else {}

    parts = [
        "<style>body{font:14px sans-serif;max-width:900px;margin:30px auto;color:#222}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px}"
        "h2{margin-top:32px}</style>",
        f"<h1>Rummikub RL training report</h1>"
        f"<p>{time.strftime('%Y-%m-%d %H:%M')} — scope: "
        f"{'latest batch only' if args.scope == 'run' else 'cumulative (all runs)'}, "
        f"{len(h['run_start'])} training runs recorded</p>",
    ]

    evals = [e for e in h["eval"] if e.get("opponent") == "greedy"]
    if evals:
        x = [e["total_games"] for e in evals]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        axes[0].plot(x, [e.get("elo") for e in evals], "o-", color="purple")
        axes[0].axhline(1500, ls="--", c="gray")
        axes[0].set_title("Elo (greedy=1500)")
        axes[0].set_xlabel("training games")
        for opp, color in (("greedy", "tab:blue"), ("random", "tab:green")):
            ev = [e for e in h["eval"] if e.get("opponent") == opp]
            axes[1].plot([e["total_games"] for e in ev],
                         [100 * e["win_rate"] for e in ev], "o-", color=color, label=opp)
        axes[1].axhline(50, ls="--", c="gray")
        axes[1].set_title("win rate %")
        axes[1].legend()
        parts.append("<h2>Strength</h2>" + img(fig_to_b64(fig)))

    if h["playstyle"]:
        x = [r["total_games"] for r in h["playstyle"]]
        fig, ax = plt.subplots(figsize=(11, 3.6))
        for key in ("hold_rate", "defensive_rate", "hold_joker_rate", "draw_when_could_play"):
            ax.plot(x, [100 * r[key] for r in h["playstyle"]], "o-", label=key)
        ax.set_ylabel("%")
        ax.set_xlabel("training games")
        ax.legend(fontsize=8)
        ax.set_title("playstyle evolution")
        parts.append("<h2>Playstyle</h2>" + img(fig_to_b64(fig)))

    if h["probes"]:
        latest = h["probes"][-1]["results"]
        rows = "".join(
            f"<tr><td>{k}</td><td>{100 * v['prob']:.1f}%</td><td>{v['chosen']}</td></tr>"
            for k, v in latest.items()
        )
        parts.append(
            "<h2>Behavior probes (latest)</h2>"
            "<table><tr><th>probe</th><th>strategic-choice prob</th><th>pick</th></tr>"
            + rows + "</table>"
        )
        fig, ax = plt.subplots(figsize=(11, 3.6))
        names = list(h["probes"][-1]["results"].keys())
        for name in names:
            ax.plot([r["total_games"] for r in h["probes"]],
                    [100 * r["results"].get(name, {}).get("prob", 0) for r in h["probes"]],
                    "o-", label=name)
        ax.set_ylabel("%")
        ax.legend(fontsize=8)
        ax.set_title("probe probabilities over training")
        parts.append(img(fig_to_b64(fig)))

    if league:
        rows = "".join(
            f"<tr><td>{k}</td><td>{v['games']}</td>"
            f"<td>{100 * v['wins'] / max(v['games'], 1):.1f}%</td></tr>"
            for k, v in sorted(league.items())
        )
        parts.append(
            "<h2>League</h2><table><tr><th>opponent</th><th>games</th>"
            "<th>learner win rate</th></tr>" + rows + "</table>"
        )

    out = runs / "report" / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
