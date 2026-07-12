import numpy as np
import pytest

from rummikub.melds import is_group, is_run, is_valid_meld, meld_value
from rummikub.tiles import (
    DECK_SIZE,
    JOKER,
    counts_from_kinds,
    counts_value,
    format_counts,
    full_deck_counts,
    kinds_from_counts,
    parse_tile,
    parse_tiles,
    tile_name,
)


def m(names: str):
    return parse_tiles(names)


# ---------------------------------------------------------------- tiles


def test_deck_has_106_tiles():
    assert full_deck_counts().sum() == DECK_SIZE == 106


def test_tile_name_roundtrip():
    for k in range(53):
        assert parse_tile(tile_name(k)) == k


def test_counts_roundtrip():
    kinds = m("R1 R1 B13 K7 J")
    assert kinds_from_counts(counts_from_kinds(kinds)) == sorted(kinds)


def test_counts_from_kinds_rejects_triples():
    with pytest.raises(ValueError):
        counts_from_kinds(m("R5 R5 R5"))


def test_format_counts():
    assert format_counts(counts_from_kinds(m("B2 R7 J"))) == "R7 B2 J"


def test_counts_value_joker_penalty():
    assert counts_value(counts_from_kinds(m("R10 B3 J"))) == 43


# ---------------------------------------------------------------- groups


def test_valid_groups():
    assert is_group(m("R7 B7 K7"))
    assert is_group(m("R7 B7 K7 O7"))
    assert is_group(m("R7 B7 J"))
    assert is_group(m("R7 J J"))


def test_invalid_groups():
    assert not is_group(m("R7 R7 B7"))  # duplicate color
    assert not is_group(m("R7 B7"))  # too short
    assert not is_group(m("R7 B7 K8"))  # mixed numbers
    assert not is_group(m("R7 B7 K7 O7 J"))  # too long


# ---------------------------------------------------------------- runs


def test_valid_runs():
    assert is_run(m("R4 R5 R6"))
    assert is_run(m("B1 B2 B3 B4 B5"))
    assert is_run(m("R4 J R6"))
    assert is_run(m("R12 R13 J"))  # joker as 11
    assert is_run(m("R1 R2 J"))  # joker as 3
    assert is_run(m("K5 J J K8"))


def test_invalid_runs():
    assert not is_run(m("R4 R5 B6"))  # mixed colors
    assert not is_run(m("R4 R6 R8"))  # gaps too wide for 0 jokers
    assert not is_run(m("R12 R13 R1"))  # no wrap-around
    assert not is_run(m("R4 R4 R5"))  # duplicate number
    assert not is_run(m("R4 R5"))  # too short


def test_joker_run_at_top_boundary():
    # R13 J J can only be 11-12-13 (no wrap past 13): valid.
    assert is_run(m("R13 J J"))


def test_full_13_run():
    assert is_run(m("R1 R2 R3 R4 R5 R6 R7 R8 R9 R10 R11 R12 R13"))


# ---------------------------------------------------------------- values


def test_meld_value_group():
    assert meld_value(m("R7 B7 K7")) == 21
    assert meld_value(m("R13 B13 K13 O13")) == 52


def test_meld_value_run():
    assert meld_value(m("R4 R5 R6")) == 15


def test_meld_value_joker_takes_best_interpretation():
    # Group of 7s = 21, but run 7-8-9 = 24: joker rule allows the better one.
    assert meld_value(m("R7 J J")) == 24
    # R12 R13 J: joker must be 11 -> 36
    assert meld_value(m("R12 R13 J")) == 36
    # R1 R2 J: joker as 3 -> 6 (can't extend below 1)
    assert meld_value(m("R1 R2 J")) == 6


def test_meld_value_invalid_is_zero():
    assert meld_value(m("R4 R5 B6")) == 0


def test_valid_meld_dispatch():
    assert is_valid_meld(m("R7 B7 K7"))
    assert is_valid_meld(m("R4 R5 R6"))
    assert not is_valid_meld(m("R4 B5 K6"))
