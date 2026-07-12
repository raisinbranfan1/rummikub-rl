"""Meld (set) validation and scoring.

A meld is a list of tile kinds (see :mod:`rummikub.tiles`), possibly
containing jokers. Two meld types exist in base Rummikub:

- **Group**: 3-4 tiles of the same number in distinct colors.
- **Run**: 3+ consecutive numbers in a single color (1 low, no wrap).

Jokers substitute for any tile. Because a meld is stored as an unordered
multiset, a joker's identity is implicit; validity means *some* consistent
assignment of the jokers exists, and :func:`meld_value` scores the meld
under the highest-value valid assignment (players may choose the
interpretation, which matters for the 30-point initial meld).
"""

from __future__ import annotations

from .tiles import JOKER, NUM_NUMBERS, color_of, number_of

Meld = tuple[int, ...]

MIN_MELD_LEN = 3
MAX_GROUP_LEN = 4


def _split(meld) -> tuple[list[int], int]:
    """Split a meld into (non-joker kinds, joker count)."""
    tiles = [k for k in meld if k != JOKER]
    return tiles, len(meld) - len(tiles)


def is_group(meld) -> bool:
    """True if the meld is a valid group under some joker assignment."""
    tiles, jokers = _split(meld)
    n = len(meld)
    if not (MIN_MELD_LEN <= n <= MAX_GROUP_LEN):
        return False
    if not tiles:  # jokers alone can't reach length 3 (only 2 exist)
        return False
    numbers = {number_of(k) for k in tiles}
    colors = [color_of(k) for k in tiles]
    return len(numbers) == 1 and len(set(colors)) == len(colors)


def _run_window(meld) -> tuple[int, int] | None:
    """If the meld can be a run, return the (lowest, highest) start numbers
    of valid placements of its number window; else None."""
    tiles, jokers = _split(meld)
    n = len(meld)
    if n < MIN_MELD_LEN or n > NUM_NUMBERS or not tiles:
        return None
    colors = {color_of(k) for k in tiles}
    if len(colors) != 1:
        return None
    numbers = sorted(number_of(k) for k in tiles)
    if len(set(numbers)) != len(numbers):
        return None
    lo, hi = numbers[0], numbers[-1]
    # The run occupies a window of n consecutive numbers containing all
    # non-joker numbers; jokers fill the remaining slots.
    if hi - lo + 1 > n:
        return None
    start_min = max(1, hi - n + 1)
    start_max = min(lo, NUM_NUMBERS - n + 1)
    if start_min > start_max:
        return None
    return start_min, start_max


def is_run(meld) -> bool:
    """True if the meld is a valid run under some joker assignment."""
    return _run_window(meld) is not None


def is_valid_meld(meld) -> bool:
    return is_group(meld) or is_run(meld)


def meld_value(meld) -> int:
    """Face value of the meld under its highest-value valid interpretation.

    Jokers count as the tile they stand for. Returns 0 for invalid melds.
    """
    best = 0
    tiles, _ = _split(meld)
    n = len(meld)
    if is_group(meld):
        best = number_of(tiles[0]) * n
    window = _run_window(meld)
    if window is not None:
        start = window[1]  # highest placement maximizes the sum
        best = max(best, n * start + n * (n - 1) // 2)
    return best
