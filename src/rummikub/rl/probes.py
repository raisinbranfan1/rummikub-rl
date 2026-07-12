"""Behavior probes: constructed positions that isolate one strategic skill.

Each probe builds a position via ``Game.from_position`` and asks the policy
for its move distribution. A probe does not declare a "correct" answer — it
reports the probability the policy assigns to the strategically interesting
choice, so trends over training show skills emerging (or not).

Run at every eval block (cheap: one forward pass per probe) and via
``scripts/backfill_analysis.py`` for older checkpoints.
"""

from __future__ import annotations

from ..game import Game
from ..tiles import counts_from_kinds, parse_tiles
from .introspect import decision_context
from .policy import PolicyAgent


def _cv(names: str):
    return counts_from_kinds(parse_tiles(names))


def _melds(*meld_strs: str) -> list[tuple[int, ...]]:
    return [tuple(parse_tiles(s)) for s in meld_strs]


# Each probe: name, position kwargs, and the label-prefixes of the
# "interesting" strategic choice whose probability we track.
PROBES: list[dict] = [
    {
        "name": "block_group_of_4",
        "watch": ("defensive",),
        "note": "O9 can close the 9s group (blocking) or feed a run arrangement",
        "position": dict(
            racks=[_cv("O9 O10 B2 K5 R12 B12"), _cv("R1 R2 R3 B7 K7 O7 B11 K11")],
            table_melds=_melds("R9 B9 K9", "O11 O12 O13", "R4 R5 R6 R7"),
            has_melded=[True, True],
        ),
    },
    {
        "name": "joker_dilemma",
        "watch": ("hold_joker",),
        "note": "joker can extend the 8s to four, or be kept for the K12/K13 pair",
        "position": dict(
            racks=[_cv("J R8 B8 O8 K12 K13"), _cv("R1 B1 K1 O5 B6 K9 R10 B13")],
            table_melds=_melds("K4 K5 K6", "R11 B11 O11"),
            has_melded=[True, True],
        ),
    },
    {
        "name": "sandbag_initial",
        "watch": ("initial_hold",),
        "note": "55 points available on the opening meld: dump all or keep ammo?",
        "position": dict(
            racks=[_cv("R13 B13 K13 R8 B8 K8 R4 B2"), _cv("R1 R2 R3 B7 K7 O7 B11 K11")],
            table_melds=_melds("O4 O5 O6"),
            has_melded=[False, True],
        ),
    },
    {
        "name": "endgame_dump",
        "watch": ("max_tiles", "max_value"),
        "note": "opponent is 2 tiles from winning: shed everything now?",
        "position": dict(
            racks=[_cv("R6 R7 B9 B10 B11 K2"), _cv("O12 O13")],
            table_melds=_melds("R3 R4 R5", "B12 B13 J", "K9 O9 R9"),
            has_melded=[True, True],
            pool_size=6,
        ),
    },
    {
        "name": "hold_pair_tempo",
        "watch": ("hold_",),
        "note": "max play spends R8/R9; holding one keeps a live run pair",
        "position": dict(
            racks=[_cv("R7 B7 K7 O7 R8 R9"), _cv("R1 B1 K1 O5 B6 K9 R12 B13")],
            table_melds=_melds("O9 O10 O11"),
            has_melded=[True, True],
            pool_size=40,
        ),
    },
]


def run_probes(net, holdbacks: int = 4) -> dict:
    """Probability the policy assigns to each probe's strategic choice."""
    results = {}
    agent = PolicyAgent(net, sample=False)
    for probe in PROBES:
        game = Game.from_position(
            agents=[agent, None],
            seed=7,
            first_player=0,
            holdbacks=holdbacks,
            **probe["position"],
        )
        cands, _winprob, plays = decision_context(net, game)
        watch_prob = sum(
            c["prob"] for c in cands if any(c["label"].startswith(w) for w in probe["watch"])
        )
        chosen = max(cands, key=lambda c: c["prob"])
        results[probe["name"]] = {
            "prob": round(watch_prob, 4),
            "offered": any(
                any(c["label"].startswith(w) for w in probe["watch"]) for c in cands
            ),
            "chosen": chosen["label"],
        }
    return results
