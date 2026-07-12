"""Post-hoc analysis of simulation logs: win rates, game lengths, tempo."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def summarize(games: pd.DataFrame, turns: pd.DataFrame) -> dict:
    """Headline statistics for a batch of games."""
    n = len(games)
    summary: dict = {
        "games": n,
        "mean_turns": float(games["turns"].mean()),
        "median_turns": float(games["turns"].median()),
        "exhaustion_rate": float(games["by_exhaustion"].mean()),
    }
    # win rate / mean score per agent name (aggregated over seats)
    seats = [c for c in games.columns if c.startswith("agent_p")]
    for agent in sorted(set(games[seats].values.ravel())):
        played = 0
        won = 0
        score = 0
        for seat in seats:
            p = int(seat.removeprefix("agent_p"))
            mask = games[seat] == agent
            played += int(mask.sum())
            won += int((mask & (games["winner"] == p)).sum())
            score += int(games.loc[mask, f"score_p{p}"].sum())
        summary[f"win_rate[{agent}]"] = won / played if played else float("nan")
        summary[f"mean_score[{agent}]"] = score / played if played else float("nan")

    # tempo: turn of first meld per agent
    melds = turns[turns["action"] == "meld"]
    first_melds = melds.groupby(["game", "agent"])["turn"].min().reset_index()
    for agent, grp in first_melds.groupby("agent"):
        summary[f"mean_first_meld_turn[{agent}]"] = float(grp["turn"].mean())
    for agent, grp in melds.groupby("agent"):
        summary[f"mean_tiles_per_meld[{agent}]"] = float(grp["tiles_played"].mean())
    draws = turns[turns["action"] == "draw"]
    for agent, grp in draws.groupby("agent"):
        summary[f"draw_rate[{agent}]"] = len(grp) / len(turns[turns["agent"] == agent])
    return summary


def print_summary(summary: dict) -> None:
    width = max(len(k) for k in summary)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k:<{width}}  {v:.3f}")
        else:
            print(f"{k:<{width}}  {v}")


def make_plots(games: pd.DataFrame, turns: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Write standard diagnostic plots; returns the file paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(7, 4))
    games["turns"].plot.hist(bins=30, ax=ax, alpha=0.8)
    ax.set_xlabel("turns per game")
    ax.set_title("Game length distribution")
    p = out_dir / "game_length.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(7, 4))
    for agent, grp in turns.groupby("agent"):
        mean_rack = grp.groupby("turn")["rack_size_after"].mean()
        ax.plot(mean_rack.index, mean_rack.values, label=agent)
    ax.set_xlabel("turn")
    ax.set_ylabel("mean rack size")
    ax.set_title("Rack size over time")
    ax.legend()
    p = out_dir / "rack_size.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(7, 4))
    wr = games.groupby("winner_agent").size() / len(games)
    wr.plot.bar(ax=ax)
    ax.set_ylabel("win rate")
    ax.set_title("Win rate by agent")
    p = out_dir / "win_rate.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    return paths
