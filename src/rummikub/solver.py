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
- ``defensive``: maximize (rack tiles played, −table extendability) — same
  number of tiles shed, but arrange the table to deny the opponent
  attachment points (closed run ends, groups of 4). "Blocking" play.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .melds import _run_window, is_group, meld_value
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

OBJECTIVES = ("tiles", "value", "meld", "defensive")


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

# One number's full transition set depends only on (open runs, jokers left,
# table/rack tile counts at that number) — NOT on which number it is. The
# same keys recur constantly (e.g. "no tiles at this number anywhere", which
# is most numbers early game) across states, turns, and games, so caching
# this is the solver's main speed lever.


@lru_cache(maxsize=16384)  # ~tens of MB per process; workers each have one
def _number_transitions(
    runs: tuple, jt: int, jr: int, m: tuple, o: tuple
) -> tuple[tuple, ...]:
    """All transitions: (new_state, rack_real, rack_jokers, ends, starts,
    small_groups, decision). The last three feed the defensive objective."""
    total_j = jt + jr
    out: list[tuple] = []
    # iterative depth-first product over the 4 colors
    stack = [(0, total_j, (), (), (), 0, 0, 0)]
    # (color, jokers_left, acc_runs, acc_g, acc_dec, rack_real, n_ends, n_starts)
    while stack:
        c, jl, ar, ag, ad, rr, ne, ns = stack.pop()
        if c == NUM_COLORS:
            for jg in range(jl + 1):
                part = _group_partition(ag, jg)
                if part is None:
                    continue
                j_used = (total_j - jl) + jg
                t_used = min(j_used, jt)
                r_used = j_used - t_used
                small_groups = sum(1 for colors, j in part if len(colors) + j == 3)
                out.append(
                    (
                        (ar, jt - t_used, jr - r_used),
                        rr,
                        r_used,
                        ne,
                        ns,
                        small_groups,
                        (ad, part, jg),
                    )
                )
        else:
            for new_p, dec, rack_real, jk, g_real in _color_options(runs[c], m[c], o[c], jl):
                ends, conts, (sr, sj), _ = dec
                stack.append(
                    (
                        c + 1,
                        jl - jk,
                        ar + (new_p,),
                        ag + (g_real,),
                        ad + (dec,),
                        rr + rack_real,
                        ne + len(ends),
                        ns + sr + sj,
                    )
                )
    return tuple(out)


def solve(table: np.ndarray, rack: np.ndarray, objective: str = "tiles") -> Solution | None:
    """Best arrangement of all table tiles plus an optimal rack subset.

    Returns None only if the table itself cannot be arranged (never happens
    for tables produced by this solver).
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective {objective!r}")
    jt0, jr0 = int(table[JOKER]), int(rack[JOKER])
    init_state = (((), (), (), ()), jt0, jr0)

    # layers[n]: state -> (score, prev_state, decision)
    layers: list[dict] = [dict() for _ in range(NUM_NUMBERS + 1)]
    layers[0][init_state] = ((0, 0), None, None)

    for n in range(1, NUM_NUMBERS + 1):
        idx = n - 1
        m = tuple(int(table[c * NUM_NUMBERS + idx]) for c in range(NUM_COLORS))
        o = tuple(int(rack[c * NUM_NUMBERS + idx]) for c in range(NUM_COLORS))
        joker_val = n if objective == "meld" else JOKER_PENALTY
        # extendability deltas (defensive objective): a run ending before
        # number n has an open high end at n-1 (< 13); a run starting at
        # n > 1 has an open low end; a 3-tile group can take a 4th color.
        end_open = 1 if n - 1 < NUM_NUMBERS else 0
        start_open = 1 if n > 1 else 0
        cur = layers[n]

        for state, (score, _, _) in layers[n - 1].items():
            runs, jt, jr = state
            for new_state, rr, rj, ne, ns, sg, dec in _number_transitions(
                runs, jt, jr, m, o
            ):
                dt = rr + rj
                if objective == "tiles":
                    delta = (dt, rr * n + rj * joker_val)
                elif objective == "value":
                    delta = (rr * n + rj * joker_val, dt)
                elif objective == "meld":
                    delta = ((rr + rj) * n, dt)
                else:  # defensive: max tiles, then min table extendability
                    delta = (dt, -(ne * end_open + ns * start_open + sg))
                new_score = (score[0] + delta[0], score[1] + delta[1])
                prev = cur.get(new_state)
                if prev is None or new_score > prev[0]:
                    cur[new_state] = (new_score, state, dec)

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
    shed_value = int(rack_used[JOKER]) * JOKER_PENALTY + int(
        sum(
            (int(k) % NUM_NUMBERS + 1) * int(rack_used[k])
            for k in np.nonzero(rack_used[:JOKER])[0]
        )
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


def extendability(melds) -> int:
    """Heuristic count of attachment points a table offers: open run ends
    (not at 1/13) and 3-tile groups (a 4th color could join)."""
    score = 0
    for meld in melds:
        window = _run_window(meld)
        if window is not None:
            lo = window[1]  # tightest-high placement, same as meld_value
            score += (1 if lo > 1 else 0) + (1 if lo + len(meld) - 1 < NUM_NUMBERS else 0)
        elif is_group(meld) and len(meld) == 3:
            score += 1
    return score


def _hold_priority(k: int, rack_after: np.ndarray) -> float:
    """How attractive is holding one tile of kind ``k`` back? Face value plus
    a bonus if the rest of the rack keeps partners for it (pair / run
    neighbors), i.e. the held tile has future meld potential."""
    if k == JOKER:
        return 100.0  # joker holds are always worth offering (separate label)
    number = k % NUM_NUMBERS + 1
    color = k // NUM_NUMBERS
    bonus = 0.0
    if rack_after[k]:  # still holding its twin
        bonus += 4.0
    for other_color in range(NUM_COLORS):  # group partners
        if other_color != color and rack_after[other_color * NUM_NUMBERS + number - 1]:
            bonus += 2.0
    for dn in (-2, -1, 1, 2):  # run neighbors
        if 1 <= number + dn <= NUM_NUMBERS and rack_after[color * NUM_NUMBERS + number + dn - 1]:
            bonus += 1.5
    return number + bonus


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

    ``holdbacks`` > 0 widens the action space with the "psychological" plays:

    - up to ``holdbacks`` variants of the max play that each keep one played
      tile back (sandbagging), prioritized by the held tile's face value and
      remaining meld potential;
    - a ``hold_joker`` variant whenever the max play would spend a rack
      joker (joker timing);
    - a ``defensive`` arrangement (same tiles, table arranged to minimize
      opponent attachment points);
    - initial-meld hold-back variants that still clear 30 points.
    """
    plays: list[Play] = []
    seen = set()

    def add(label: str, sol: Solution | None) -> bool:
        if sol is None or sol.tiles == 0:
            return False
        sig = _signature(sol.melds, sol.rack_used)
        if sig in seen:
            return False
        seen.add(sig)
        plays.append(
            Play(
                action="meld",
                label=label,
                melds=sol.melds,
                rack_used=sol.rack_used,
                tiles=sol.tiles,
                shed_value=sol.shed_value,
            )
        )
        return True

    def hold_variants(base: Solution, solve_args: tuple, label_prefix: str = "hold",
                      min_meld_points: int = 0) -> None:
        if base.tiles <= 1:
            return
        rack_after = rack - base.rack_used
        played_kinds = [int(k) for k in np.nonzero(base.rack_used)[0]]
        if int(base.rack_used[JOKER]) and JOKER in played_kinds:
            reduced = rack.copy()
            reduced[JOKER] -= 1
            sol = solve(solve_args[0], reduced, solve_args[1])
            if sol is not None and sol.meld_points >= min_meld_points:
                add("hold_joker", sol)
            played_kinds.remove(JOKER)
        played_kinds.sort(key=lambda k: -_hold_priority(k, rack_after))
        for k in played_kinds[:holdbacks]:
            reduced = rack.copy()
            reduced[k] -= 1
            sol = solve(solve_args[0], reduced, solve_args[1])
            if sol is not None and sol.meld_points >= min_meld_points:
                add(f"{label_prefix}_{k}", sol)

    if not has_melded:
        empty = empty_counts()
        sol = solve(empty, rack, "meld")
        if sol is not None and sol.meld_points >= INITIAL_MELD_MIN:
            add("initial", sol)
            if holdbacks:
                hold_variants(sol, (empty, "meld"), label_prefix="initial_hold",
                              min_meld_points=INITIAL_MELD_MIN)
    else:
        sol_t = solve(table, rack, "tiles")
        add("max_tiles", sol_t)
        add("max_value", solve(table, rack, "value"))
        if holdbacks and sol_t is not None:
            add("defensive", solve(table, rack, "defensive"))
            hold_variants(sol_t, (table, "tiles"))

    plays.append(DRAW)
    return plays
