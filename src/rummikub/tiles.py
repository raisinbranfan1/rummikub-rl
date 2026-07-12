"""Tile encoding and deck utilities.

Tiles are encoded as integer *kinds* in [0, 52]:

- Kinds 0..51 are number tiles: ``kind = color * 13 + (number - 1)``
  with colors 0=Red, 1=Blue, 2=Black, 3=Orange and numbers 1..13.
- Kind 52 is the joker.

Every kind exists exactly twice, giving the 106-tile deck. Collections of
tiles (racks, the table pool, the draw pile) are represented as count
vectors: ``np.ndarray`` of shape (53,), dtype int8, entries in {0, 1, 2}.
"""

from __future__ import annotations

import numpy as np

NUM_COLORS = 4
NUM_NUMBERS = 13
NUM_TILE_KINDS = NUM_COLORS * NUM_NUMBERS  # 52 distinct number tiles
JOKER = 52
NUM_KINDS = NUM_TILE_KINDS + 1  # 53 including joker
COPIES = 2
DECK_SIZE = NUM_KINDS * COPIES  # 106

COLOR_NAMES = ("Red", "Blue", "Black", "Orange")
COLOR_CODES = ("R", "B", "K", "O")
_CODE_TO_COLOR = {c: i for i, c in enumerate(COLOR_CODES)}

JOKER_PENALTY = 30  # rack value of a joker at scoring time


def kind(color: int, number: int) -> int:
    """Return the kind index for a number tile (number in 1..13)."""
    if not (0 <= color < NUM_COLORS and 1 <= number <= NUM_NUMBERS):
        raise ValueError(f"invalid tile color={color} number={number}")
    return color * NUM_NUMBERS + (number - 1)


def color_of(k: int) -> int:
    """Color index of a number-tile kind. Undefined for the joker."""
    return k // NUM_NUMBERS


def number_of(k: int) -> int:
    """Face number (1..13) of a number-tile kind. Undefined for the joker."""
    return k % NUM_NUMBERS + 1


def empty_counts() -> np.ndarray:
    """A zeroed 53-length count vector."""
    return np.zeros(NUM_KINDS, dtype=np.int8)


def full_deck_counts() -> np.ndarray:
    """Count vector for the complete 106-tile deck."""
    return np.full(NUM_KINDS, COPIES, dtype=np.int8)


def counts_from_kinds(kinds) -> np.ndarray:
    """Build a count vector from an iterable of kind indices."""
    v = empty_counts()
    for k in kinds:
        v[k] += 1
    if (v > COPIES).any():
        raise ValueError("more than 2 copies of a tile kind")
    return v


def kinds_from_counts(counts: np.ndarray) -> list[int]:
    """Expand a count vector into a sorted list of kind indices."""
    out: list[int] = []
    for k in np.nonzero(counts)[0]:
        out.extend([int(k)] * int(counts[k]))
    return out


def tile_name(k: int) -> str:
    """Human-readable tile name, e.g. 'R7', 'K13', 'J'."""
    if k == JOKER:
        return "J"
    return f"{COLOR_CODES[color_of(k)]}{number_of(k)}"


def parse_tile(name: str) -> int:
    """Inverse of tile_name: 'R7' -> kind, 'J' -> JOKER."""
    name = name.strip()
    if name.upper() == "J":
        return JOKER
    color = _CODE_TO_COLOR[name[0].upper()]
    return kind(color, int(name[1:]))


def parse_tiles(names: str) -> list[int]:
    """Parse a space-separated tile string, e.g. 'R7 R8 R9 J'."""
    return [parse_tile(t) for t in names.split()]


def format_counts(counts: np.ndarray) -> str:
    """Readable rendering of a count vector, e.g. 'R7 R7 B3 J'."""
    return " ".join(tile_name(k) for k in kinds_from_counts(counts))


def counts_value(counts: np.ndarray, joker_value: int = JOKER_PENALTY) -> int:
    """Total face value of a tile collection (joker = joker_value).

    Used for end-of-game rack scoring.
    """
    total = int(counts[JOKER]) * joker_value
    for k in np.nonzero(counts[:NUM_TILE_KINDS])[0]:
        total += number_of(int(k)) * int(counts[k])
    return total
