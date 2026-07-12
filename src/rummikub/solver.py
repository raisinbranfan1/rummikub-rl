"""Move solver: exact dynamic programming over numbers 1..13.

The central question each turn is: given the tiles on the table (which must
*all* remain in valid melds) and the tiles on a player's rack (which may
optionally be added), what arrangements of table+rack tiles into valid melds
exist, and which one is best?

This is solved with the classic Rummikub DP (cf. van Rijn et al., "Endgame
analysis of Rummikub"): sweep the numbers 1..13; the DP state tracks, per
color, the lengths of currently *open* runs (capped at 3 = "already valid"),
plus how many jokers remain uncommitted. At each number we decide, per color,
which open runs extend (with a real tile or a joker), which end, which new
runs start, and how many tiles feed same-number groups; group feasibility per
number is checked against a precomputed partition table.

Simplifying assumption: at most ``MAX_OPEN_RUNS = 2`` runs per color are open
simultaneously. Three parallel same-color runs require a joker standing in
for a third copy of a tile; positions needing that are vanishingly rare and
always have equally-valid alternatives in practice. Because the engine only
ever puts solver-produced arrangements on the table, the search space is
closed under this restriction (the current table is always re-arrangeable).

Objectives:

- ``tiles``: maximize (rack tiles played, shed value) — the greedy default.
- ``value``: maximize (shed value, rack tiles played); a rack joker sheds 30.
- ``meld``:  maximize represented meld points (joker = the number it stands
  for) — used for the 30-point initial meld, where the table is empty.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .melds import meld_value
from .tiles import (
    JOKER,
    JOKER_PENALTY,
    NUM_COLORS,
    NUM_NUMBERS,
    empty_counts,
    kind as tile_kind,
)

RUN_CAP = 3  # capped open-run length in DP state (3 means ">= 3, valid")
MAX_OPEN_RUNS = 2  # max simultaneously open runs per color (see module doc)

OBJECTIVES = ("tiles", "value", "meld")


@dataclass
class Solution:
    """A full arrangement of table + some rack tiles into valid melds."""

    melds: list[tuple[int, ...]]  # runs are in number order (joker position explicit)
    rack_used: np.ndarray  # count vector of rack tiles played
    tiles: int  # number of rack tiles played
    shed_value: int  # face value shed from the rack (joker = 30)
    meld_points: int  # represented value of all melds (for the 30-point rule)


@dataclass
class Play:
    """A candidate move an agent can choose."""

    action: str  # "meld" or "draw"
    label: str  # e.g. "max_tiles", "max_value", "initial", "draw"
    melds: list[tuple[int, ...]]  # new full table arrangement ([] for draw;
    # for an initial meld this holds only the *new* melds — the table may
    # not be touched, so the engine appends them)
    rack_used: np.ndarray | None
    tiles: int
    shed_value: int


# --------------------------------------------------------------- groups

# At a given number, tiles not feeding runs must form groups (3-4 distinct
# colors, jokers wild). Inputs are tiny (color counts in 0..2, jokers 0..2),
# so we memoize a canonical partition for every case.


@lru_cache(maxsize=None)
def _group_partition(
    g: tuple[int, int, int, int], jokers: int
) -> tuple[tuple[tuple[int, ...], int], ...] | None:
    """Partition color counts + jokers into valid groups.

    Returns a tuple of (colors, joker_count) groups, or None if impossible.
    """
    total = sum(g) + jokers
    if total == 0:
        return ()
    if total < 3:
        return None
    present = [c for c in range(NUM_COLORS) if g[c] > 0]
    for size in (4, 3):
        for j in range(min(jokers, size - 1) + 1):
            nreal = size - j
            if nreal > len(present):
                continue
            for combo in combinations(present, nreal):
                rest_g = list(g)
                for c in combo:
                    rest_g[c] -= 1
                rest = _group_partition(tuple(rest_g), jokers - j)
                if rest is not None:
                    return ((combo, j),) + rest
    return None


# --------------------------------------------------------------- per-color options

# Decision for one color at one number:
#   ends:  capped lengths of open runs that end (must be RUN_CAP)
#   conts: (prev_capped_len, used_joker) for runs that extend through n
#   starts: (real_starts, joker_starts) new runs opening at n
#   g_real: real tiles of this color/number fed to groups
# Cache key space is tiny: p is one of a few dozen tuples, m,o in 0..2,
# jokers_left in 0..2.


@lru_cache(maxsize=None)
def _color_options(
    p: tuple[int, ...], m: int, o: int, jokers_left: int
) -> tuple[tuple, ...]:
    """All per-color decisions. Yields (new_p, dec, rack_real, jokers_used, g_real)."""
    run_choices = []
    for l in p:
        opts = ["cr", "cj"]
        if l >= RUN_CAP:
            opts.append("end")
        run_choices.append(opts)

    out: dict[tuple, None] = {}
    for assign in product(*run_choices):
        ends: list[int] = []
        conts: list[tuple[int, bool]] = []
        cont_real = cont_j = 0
        for l, a in zip(p, assign):
            if a == "end":
                ends.append(l)
            elif a == "cr":
                conts.append((l, False))
                cont_real += 1
            else:
                conts.append((l, True))
                cont_j += 1
        n_cont = len(conts)
        for sr in range(MAX_OPEN_RUNS - n_cont + 1):
            if cont_real + sr > m + o:
                break
            for sj in range(MAX_OPEN_RUNS - n_cont - sr + 1):
                jk = cont_j + sj
                if jk > jokers_left:
                    break
                for g_real in range(m + o + 1):
                    real = cont_real + sr + g_real
                    if real < m:
                        continue
                    if real > m + o:
                        break
                    new_p = tuple(
                        sorted(
                            [min(l + 1, RUN_CAP) for l, _ in conts]
                            + [1] * (sr + sj)
                        )
                    )
                    dec = (tuple(sorted(ends)), tuple(sorted(conts)), (sr, sj), g_real)
                    out[(new_p, dec, real - m, jk, g_real)] = None
    return tuple(out.keys())


# --------------------------------------------------------------- DP core


def solve(table: np.ndarray, rack: np.ndarray, objective: str = "tiles") -> Solution | None:
    """Best arrangement of all table tiles plus an optimal rack subset.

    Returns None only if the table itself cannot be arranged (never happens
    for tables produced by this solver).
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}")
    tiles_first = objective == "tiles"
    jt0, jr0 = int(table[JOKER]), int(rack[JOKER])
    init_state = (((), (), (), ()), jt0, jr0)

    # layers[n]: state -> (score, prev_state, decision)
    layers: list[dict] = [dict() for _ in range(NUM_NUMBERS + 1)]
    layers[0][init_state] = ((0, 0), None, None)

    for n in range(1, NUM_NUMBERS + 1):
        idx = n - 1
        m_c = [int(table[c * NUM_NUMBERS + idx]) for c in range(NUM_COLORS)]
        o_c = [int(rack[c * NUM_NUMBERS + idx]) for c in range(NUM_COLORS)]
        joker_val = n if objective == "meld" else JOKER_PENALTY
        cur = layers[n]

        for state, (score, _, _) in layers[n - 1].items():
            runs, jt, jr = state
            total_j = jt + jr

            # Recurse over colors, accumulating run states, group feed and score.
            def rec(c, jokers_left, acc_runs, acc_g, acc_dec, d_tiles, d_value):
                if c == NUM_COLORS:
                    for jg in range(jokers_left + 1):
                        part = _group_partition(acc_g, jg)
                        if part is None:
                            continue
                        j_used = (total_j - jokers_left) + jg
                        t_used = min(j_used, jt)
                        r_used = j_used - t_used
                        new_state = (acc_runs, jt - t_used, jr - r_used)
                        dt = d_tiles + r_used
                        dv = d_value + r_used * joker_val
                        delta = (dt, dv) if tiles_first else (dv, dt)
                        new_score = (score[0] + delta[0], score[1] + delta[1])
                        prev = cur.get(new_state)
                        if prev is None or new_score > prev[0]:
                            cur[new_state] = (
                                new_score,
                                state,
                                (acc_dec, part, jg),
                            )
                    return
                for new_p, dec, rack_real, jk, g_real in _color_options(
                    runs[c], m_c[c], o_c[c], jokers_left
                ):
                    rec(
                        c + 1,
                        jokers_left - jk,
                        acc_runs + (new_p,),
                        acc_g + (g_real,),
                        acc_dec + (dec,),
                        d_tiles + rack_real,
                        d_value + rack_real * n,
                    )

            rec(0, total_j, (), (), (), 0, 0)

    # Final states: every open run must be complete, all table jokers used.
    best_state = None
    best_score = None
    for state, (sc, _, _) in layers[NUM_NUMBERS].items():
        runs, jt, _ = state
        if jt != 0:
            continue
        if any(l < RUN_CAP for p in runs for l in p):
            continue
        if best_score is None or sc > best_score:
            best_score, best_state = sc, state
    if best_state is None:
        return None

    # Backtrack decisions, then replay forward to build concrete melds.
    decisions = []
    state = best_state
    for n in range(NUM_NUMBERS, 0, -1):
        _, prev, dec = layers[n][state]
        decisions.append(dec)
        state = prev
    decisions.reverse()

    melds, rack_used = _replay(decisions, table)
    shed_value = int(rack_used[JOKER]) * JOKER_PENALTY + sum(
        (k % NUM_NUMBERS + 1) * int(rack_used[k])
        for k in np.nonzero(rack_used[:JOKER])[0]
    )
    meld_points = sum(meld_value(m) for m in melds)
    return Solution(
        melds=melds,
        rack_used=rack_used,
        tiles=int(rack_used.sum()),
        shed_value=shed_value,
        meld_points=meld_points,
    )


def _pop_run(open_runs: list, capped: int) -> dict:
    for i, run in enumerate(open_runs):
        if run["capped"] == capped:
            return open_runs.pop(i)
    raise AssertionError("replay desync: no open run with matching length")


def _replay(decisions, table: np.ndarray):
    """Rebuild concrete melds + rack usage from the DP decision path."""
    open_runs: list[list[dict]] = [[] for _ in range(NUM_COLORS)]
    melds: list[tuple[int, ...]] = []
    rack_used = empty_counts()
    jt = int(table[JOKER])

    for n, (color_decs, part, jg) in enumerate(decisions, start=1):
        jokers_this = jg
        for c in range(NUM_COLORS):
            ends, conts, (sr, sj), g_real = color_decs[c]
            k = tile_kind(c, n)
            for l in ends:
                melds.append(tuple(_pop_run(open_runs[c], l)["tiles"]))
            continued = []
            for pl, isj in conts:
                run = _pop_run(open_runs[c], pl)
                run["tiles"].append(JOKER if isj else k)
                run["capped"] = min(pl + 1, RUN_CAP)
                continued.append(run)
                if isj:
                    jokers_this += 1
            open_runs[c].extend(continued)
            for _ in range(sr):
                open_runs[c].append({"capped": 1, "tiles": [k]})
            for _ in range(sj):
                open_runs[c].append({"capped": 1, "tiles": [JOKER]})
                jokers_this += 1
            real_used = sum(1 for _, isj in conts if not isj) + sr + g_real
            surplus = real_used - int(table[k])
            if surplus > 0:
                rack_used[k] += surplus
        for colors, j in part:
            melds.append(tuple(tile_kind(c, n) for c in colors) + (JOKER,) * j)
        t_used = min(jokers_this, jt)
        jt -= t_used
        rack_used[JOKER] += jokers_this - t_used

    for c in range(NUM_COLORS):
        for run in open_runs[c]:
            melds.append(tuple(run["tiles"]))
    return melds, rack_used


# --------------------------------------------------------------- candidates

DRAW = Play(action="draw", label="draw", melds=[], rack_used=None, tiles=0, shed_value=0)

INITIAL_MELD_MIN = 30


def _signature(melds, rack_used):
    return (
        tuple(sorted(tuple(sorted(m)) for m in melds)),
        rack_used.tobytes(),
    )


def enumerate_plays(
    table: np.ndarray,
    rack: np.ndarray,
    has_melded: bool,
    holdbacks: int = 0,
) -> list[Play]:
    """Candidate moves for an agent. Always includes DRAW (last).

    For a player who has not made their initial meld, candidates are
    rack-only meld sets worth >= 30 points; ``Play.melds`` then contains only
    the new melds (the engine appends them to the untouched table).

    ``holdbacks``: additionally offer up to this many variants of the max
    play that each hold back one played tile (highest face values first) —
    the hook that lets an RL agent learn to keep tiles.
    """
    plays: list[Play] = []
    seen = set()

    def add(label: str, sol: Solution | None):
        if sol is None or sol.tiles == 0:
            return
        new_melds = sol.melds
        sig = _signature(new_melds, sol.rack_used)
        if sig in seen:
            return
        seen.add(sig)
        plays.append(
            Play(
                action="meld",
                label=label,
                melds=new_melds,
                rack_used=sol.rack_used,
                tiles=sol.tiles,
                shed_value=sol.shed_value,
            )
        )

    if not has_melded:
        sol = solve(empty_counts(), rack, "meld")
        if sol is not None and sol.meld_points >= INITIAL_MELD_MIN:
            add("initial", sol)
    else:
        sol_t = solve(table, rack, "tiles")
        add("max_tiles", sol_t)
        sol_v = solve(table, rack, "value")
        add("max_value", sol_v)
        if holdbacks and sol_t is not None and sol_t.tiles > 1:
            played = [
                int(k)
                for k in np.nonzero(sol_t.rack_used)[0]
                if k != JOKER
            ]
            played.sort(key=lambda k: -(k % NUM_NUMBERS + 1))
            for k in played[:holdbacks]:
                reduced = rack.copy()
                reduced[k] -= 1
                add(f"hold_{k}", solve(table, reduced, "tiles"))

    plays.append(DRAW)
    return plays
