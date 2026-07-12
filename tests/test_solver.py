import numpy as np
import pytest

from rummikub.melds import is_valid_meld
from rummikub.solver import Solution, enumerate_plays, solve
from rummikub.tiles import (
    JOKER,
    counts_from_kinds,
    empty_counts,
    format_counts,
    parse_tiles,
)


def cv(names: str):
    return counts_from_kinds(parse_tiles(names)) if names else empty_counts()


def check_solution(sol: Solution, table, rack):
    """Structural invariants every solution must satisfy."""
    assert sol is not None
    for meld in sol.melds:
        assert is_valid_meld(meld), f"invalid meld {meld}"
    used = empty_counts()
    for meld in sol.melds:
        for k in meld:
            used[k] += 1
    expected = table + sol.rack_used
    assert (used == expected).all(), (
        f"meld tiles != table + played: {format_counts(used)} vs "
        f"{format_counts(expected)}"
    )
    assert (sol.rack_used <= rack).all()
    assert sol.tiles == sol.rack_used.sum()


# ------------------------------------------------------------ basic solves


def test_empty_table_empty_rack():
    sol = solve(empty_counts(), empty_counts())
    check_solution(sol, empty_counts(), empty_counts())
    assert sol.tiles == 0 and sol.melds == []


def test_simple_run_from_rack():
    table, rack = cv(""), cv("R1 R2 R3")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 3


def test_simple_group_from_rack():
    table, rack = cv(""), cv("R7 B7 K7 O7")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 4


def test_no_play_available():
    table, rack = cv(""), cv("R1 B5 K9")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 0


def test_extend_table_run():
    table, rack = cv("R4 R5 R6"), cv("R7 B1")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 1  # R7 extends, B1 unplayable


def test_unarrangeable_table_returns_none():
    assert solve(cv("R5"), empty_counts()) is None
    assert solve(cv("R5 R6"), empty_counts()) is None


def test_table_must_be_fully_used():
    # Table R4 R5 R6 stays valid; rack B4 K4 has no home -> only 0-tile play.
    table, rack = cv("R4 R5 R6"), cv("B4 K4")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 0


def test_rearrangement_split_run():
    # Table R1 R2 R3 R4; rack B4 K4: split into R1R2R3 + group of 4s.
    table, rack = cv("R1 R2 R3 R4"), cv("B4 K4")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 2


def test_long_run_split_to_absorb_middle_tile():
    # Table R1..R6 + duplicate R3 R4 R5 from rack: two overlapping runs.
    table, rack = cv("R1 R2 R3 R4 R5 R6"), cv("R3 R4 R5")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 3


def test_group_steal_for_run():
    # Table: group of 7s (4 colors) + R8 R9 on rack: steal R7 -> run R7R8R9.
    table, rack = cv("R7 B7 K7 O7"), cv("R8 R9")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 2


# ------------------------------------------------------------ jokers


def test_joker_extends_run():
    table, rack = cv(""), cv("R4 R5 J")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 3


def test_joker_in_group():
    table, rack = cv(""), cv("R9 B9 J")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 3


def test_two_jokers_bridge_run():
    table, rack = cv(""), cv("K5 J J K8")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 4


def test_table_joker_must_stay_used():
    # Table run R5 R6 J; rack R7: J absorbed into the 4-long run.
    table, rack = cv("R5 R6 J"), cv("R7")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 1


def test_joker_reclaim_into_new_meld():
    # Table R5 R6 J (J=7); rack R7 B9 K9: real R7 frees J to complete 9s group.
    table, rack = cv("R5 R6 J"), cv("R7 B9 K9")
    sol = solve(table, rack)
    check_solution(sol, table, rack)
    assert sol.tiles == 3


def test_lone_table_joker_is_unarrangeable():
    assert solve(cv("J"), empty_counts()) is None


# ------------------------------------------------------------ objectives


def test_value_objective_prefers_points():
    # tiles: R1 R2 R3 sheds 3 tiles/6 pts; value: R13 B13 K13 sheds 39 pts.
    rack = cv("R1 R2 R3 R13 B13 K13")
    sol_t = solve(empty_counts(), rack, "tiles")
    sol_v = solve(empty_counts(), rack, "value")
    check_solution(sol_t, empty_counts(), rack)
    check_solution(sol_v, empty_counts(), rack)
    assert sol_t.tiles == 6  # both melds playable at once
    assert sol_v.shed_value == sol_t.shed_value == 45


def test_meld_points_run_vs_shed():
    rack = cv("R1 R2 R3")
    sol = solve(empty_counts(), rack, "meld")
    assert sol.meld_points == 6


# ------------------------------------------------------------ enumerate_plays


def test_initial_meld_requires_30():
    plays = enumerate_plays(empty_counts(), cv("R9 B9 K9"), has_melded=False)
    assert [p.action for p in plays] == ["draw"]  # 27 < 30

    plays = enumerate_plays(empty_counts(), cv("R10 B10 K10"), has_melded=False)
    assert plays[0].action == "meld" and plays[0].label == "initial"
    assert plays[0].tiles == 3
    assert plays[-1].action == "draw"


def test_initial_meld_joker_counts_as_represented():
    # R13 B13 J = 39 points -> allowed.
    plays = enumerate_plays(empty_counts(), cv("R13 B13 J"), has_melded=False)
    assert plays[0].action == "meld"


def test_initial_meld_multiple_sets_sum():
    # 5+5+5 + 6+6+6 = 33 >= 30 across two sets.
    rack = cv("R5 B5 K5 R6 B6 K6")
    plays = enumerate_plays(empty_counts(), rack, has_melded=False)
    assert plays[0].action == "meld" and plays[0].tiles == 6


def test_regular_play_candidates():
    table, rack = cv("R4 R5 R6"), cv("R7 R8 B2")
    plays = enumerate_plays(table, rack, has_melded=True)
    labels = [p.label for p in plays]
    assert labels[0] == "max_tiles"
    assert plays[0].tiles == 2
    assert labels[-1] == "draw"


def test_holdback_variants():
    table, rack = cv("R4 R5 R6"), cv("R7 R8")
    plays = enumerate_plays(table, rack, has_melded=True, holdbacks=2)
    labels = {p.label for p in plays}
    assert "max_tiles" in labels
    # Holding back R8 still allows playing R7.
    assert any(l.startswith("hold_") for l in labels)


def test_draw_always_last():
    plays = enumerate_plays(cv("R4 R5 R6"), cv("B1"), has_melded=True)
    assert [p.action for p in plays] == ["draw"]


# ------------------------------------------------------------ stage 1: psych plays


def test_defensive_objective_produces_valid_arrangement():
    from rummikub.solver import extendability

    # R1..R8 can be one long run (2 open ends... high end open) or two runs.
    table, rack = cv("R1 R2 R3 R4 R5 R6"), cv("R7 R8")
    sol_t = solve(table, rack, "tiles")
    sol_d = solve(table, rack, "defensive")
    check_solution(sol_t, table, rack)
    check_solution(sol_d, table, rack)
    assert sol_d.tiles == sol_t.tiles  # defense never costs tiles
    assert extendability(sol_d.melds) <= extendability(sol_t.melds)


def test_defensive_prefers_group_of_four():
    # Table: 3-color group of 9s + rack O9: defensive closes the group.
    table, rack = cv("R9 B9 K9"), cv("O9")
    sol = solve(table, rack, "defensive")
    check_solution(sol, table, rack)
    assert sol.tiles == 1
    assert len(sol.melds) == 1 and len(sol.melds[0]) == 4


def test_extendability_helper():
    from rummikub.solver import extendability
    from rummikub.tiles import parse_tiles

    assert extendability([tuple(parse_tiles("R1 R2 R3"))]) == 1  # only high end open
    assert extendability([tuple(parse_tiles("R11 R12 R13"))]) == 1  # only low end
    assert extendability([tuple(parse_tiles("R5 R6 R7"))]) == 2
    assert extendability([tuple(parse_tiles("R9 B9 K9"))]) == 1  # 4th color fits
    assert extendability([tuple(parse_tiles("R9 B9 K9 O9"))]) == 0


def test_hold_joker_candidate():
    # Max play spends the joker (R4 R5 J run); hold_joker keeps it, playing
    # nothing else... then no play - so give an alternative meld too.
    rack = cv("R4 R5 J B7 K7 O7")
    plays = enumerate_plays(cv(""), rack, has_melded=True, holdbacks=4)
    labels = {p.label for p in plays}
    assert "max_tiles" in labels
    assert "hold_joker" in labels
    hj = next(p for p in plays if p.label == "hold_joker")
    assert hj.rack_used[52] == 0  # joker stays on the rack


def test_holdback_sweep_offers_variants():
    table = cv("R8 R9 R10")
    rack = cv("R11 R12 B4 K4")
    plays = enumerate_plays(table, rack, has_melded=True, holdbacks=3)
    labels = [p.label for p in plays]
    assert labels[0] == "max_tiles"
    assert plays[0].tiles == 2  # R11 R12 extend the run
    hold = [p for p in plays if p.label.startswith("hold_")]
    assert hold, "expected hold-back variants"
    for p in hold:
        assert p.tiles < plays[0].tiles  # holding back sheds fewer tiles


def test_initial_meld_sandbag_variants():
    # 13s group (39 pts) + 5s group (15): max dumps both; sandbag keeps one.
    rack = cv("R13 B13 K13 R5 B5 K5")
    plays = enumerate_plays(cv(""), rack, has_melded=False, holdbacks=4)
    labels = [p.label for p in plays]
    assert labels[0] == "initial"
    initial = plays[0]
    assert initial.tiles == 6  # max play uses all
    sandbags = [p for p in plays if p.label.startswith("initial_hold")]
    assert sandbags, "expected initial-meld hold-back variants"
    for p in sandbags:
        # every sandbag variant must itself clear 30
        from rummikub.melds import meld_value

        assert sum(meld_value(m) for m in p.melds) >= 30


def test_max_cands_covers_new_candidates():
    from rummikub.rl.features import MAX_CANDS

    table, rack = cv("R4 R5 R6"), cv("R7 R8 B7 K7 O7 J B1 B2 B3")
    plays = enumerate_plays(table, rack, has_melded=True, holdbacks=6)
    assert len(plays) <= MAX_CANDS
