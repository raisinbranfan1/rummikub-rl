"""Stage 2 analysis suite: from_position, introspection, playstyle, probes."""

import numpy as np
import pytest

from rummikub.agents import make_agent
from rummikub.game import Game
from rummikub.rl.introspect import decision_context, introspected_game
from rummikub.rl.playstyle import playstyle_metrics
from rummikub.rl.policy import PolicyAgent, PolicyNet
from rummikub.rl.probes import PROBES, run_probes
from rummikub.tiles import DECK_SIZE, counts_from_kinds, parse_tiles


def cv(names):
    return counts_from_kinds(parse_tiles(names))


# ------------------------------------------------------------ from_position


def test_from_position_valid():
    g = Game.from_position(
        agents=[make_agent("greedy", 1), make_agent("greedy", 2)],
        racks=[cv("R1 R2 B5"), cv("K9 K10 K11 O3")],
        table_melds=[tuple(parse_tiles("R7 B7 K7"))],
        has_melded=[True, True],
        seed=3,
    )
    total = int(g.racks[0].sum() + g.racks[1].sum() + g.table.sum()) + len(g.pool)
    assert total == DECK_SIZE
    # position is playable
    winner = g.step()
    assert winner is None or winner in (0, 1)


def test_from_position_rejects_overuse():
    with pytest.raises(ValueError):
        Game.from_position(
            agents=[None, None],
            racks=[cv("R5 R5"), cv("R5")],  # 3 copies of R5
            table_melds=[],
            has_melded=[True, True],
        )


def test_from_position_rejects_invalid_meld():
    with pytest.raises(ValueError):
        Game.from_position(
            agents=[None, None],
            racks=[cv("R1"), cv("B1")],
            table_melds=[tuple(parse_tiles("R4 B5 K6"))],
            has_melded=[True, True],
        )


def test_from_position_pool_size():
    g = Game.from_position(
        agents=[None, None],
        racks=[cv("R1 R2 R3"), cv("B1 B2 B3")],
        table_melds=[],
        has_melded=[True, True],
        pool_size=5,
    )
    assert len(g.pool) == 5


# ------------------------------------------------------------ introspection


def test_decision_context_probs_sum_to_one():
    net = PolicyNet(hidden=32)
    g = Game([PolicyAgent(net), make_agent("greedy", 1)], seed=2, holdbacks=4)
    cands, winprob, plays = decision_context(net, g)
    assert len(cands) == len(plays)
    assert abs(sum(c["prob"] for c in cands) - 1.0) < 1e-3
    assert 0.0 <= winprob <= 1.0
    assert all("desc" in c and "label" in c for c in cands)


def test_introspected_game_enriches_snapshots():
    net = PolicyNet(hidden=32)
    agents = [PolicyAgent(net, seed=1, sample=True), make_agent("greedy", 2)]
    g = introspected_game(agents, seed=8, holdbacks=4)
    decision_snaps = [s for s in g.snapshots if s.get("candidates")]
    assert decision_snaps, "no decision context recorded"
    policy_snaps = [s for s in decision_snaps if s["player"] == 0]
    assert all("win_prob" in s for s in policy_snaps)
    assert all(0 <= s["chosen"] < len(s["candidates"]) + 8 for s in decision_snaps)
    # greedy snapshots have candidates but no probabilities
    bot_snaps = [s for s in decision_snaps if s["player"] == 1]
    assert all(c["prob"] is None for s in bot_snaps for c in s["candidates"])


# ------------------------------------------------------------ playstyle


def test_playstyle_metrics_shape():
    net = PolicyNet(hidden=32)
    m = playstyle_metrics(net, games=4)
    for key in (
        "hold_rate",
        "defensive_rate",
        "hold_joker_rate",
        "draw_when_could_play",
        "win_rate_vs_greedy",
    ):
        assert 0.0 <= m[key] <= 1.0, key
    assert m["mean_game_length"] > 0


# ------------------------------------------------------------ probes


def test_probes_positions_are_constructible_and_run():
    net = PolicyNet(hidden=32)
    results = run_probes(net)
    assert set(results) == {p["name"] for p in PROBES}
    for name, r in results.items():
        assert 0.0 <= r["prob"] <= 1.0, name
        assert isinstance(r["chosen"], str)


def test_probe_strategic_choices_are_offered():
    """Each probe should actually surface the candidate it watches."""
    net = PolicyNet(hidden=32)
    results = run_probes(net)
    offered = {name: r["offered"] for name, r in results.items()}
    assert all(offered.values()), f"probe choices not offered: {offered}"
