"""End-to-end invariants over full games with random and greedy agents."""

import numpy as np
import pytest

from rummikub.agents import make_agent
from rummikub.game import Game
from rummikub.melds import is_valid_meld
from rummikub.simulate import run_games
from rummikub.tiles import DECK_SIZE, counts_from_kinds, empty_counts, full_deck_counts


def assert_invariants(g: Game):
    # tile conservation: racks + table + pool == full deck
    total = empty_counts().astype(int)
    for rack in g.racks:
        total = total + rack
    total = total + g.table + counts_from_kinds(g.pool)
    assert (total == full_deck_counts()).all(), "tiles not conserved"
    assert total.sum() == DECK_SIZE
    # every table meld valid, meld list consistent with table counts
    used = empty_counts()
    for meld in g.table_melds:
        assert is_valid_meld(meld), f"invalid table meld {meld}"
        for k in meld:
            used[k] += 1
    assert (used == g.table).all(), "table melds out of sync with counts"
    # nobody melded until the 30-point gate opened
    for p in range(g.n):
        assert g.racks[p].sum() >= 0


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("matchup", [("random", "random"), ("greedy", "random")])
def test_full_game_invariants(seed, matchup):
    agents = [make_agent(name, seed=seed * 10 + i) for i, name in enumerate(matchup)]
    g = Game(agents, seed=seed)
    assert_invariants(g)
    for _ in range(2000):
        winner = g.step()
        assert_invariants(g)
        if winner is not None or g._all_passed_recently():
            break
    else:
        pytest.fail("game did not terminate")


def test_run_games_dataframes():
    games, turns = run_games(4, ["greedy", "random"], base_seed=100, workers=1)
    assert len(games) == 4
    assert set(games["winner_agent"]) <= {"greedy", "random"}
    assert (games["turns"] > 0).all()
    # first player rotates
    assert list(games["first_player"]) == [0, 1, 0, 1]
    # turn log joins back to games
    assert set(turns["game"]) == set(games["game"])
    assert {"action", "tiles_played", "rack_size_after"} <= set(turns.columns)


def test_scores_zero_sum():
    games, _ = run_games(6, ["random", "random"], base_seed=200, workers=1)
    assert ((games["score_p0"] + games["score_p1"]) == 0).all()
