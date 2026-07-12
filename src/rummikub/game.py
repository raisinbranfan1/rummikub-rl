"""Game engine: state, turn loop, rule enforcement, scoring.

Rules implemented (base/Sabra Rummikub):

- 106 tiles (2 x 1-13 in 4 colors + 2 jokers), 14 tiles per starting rack.
- Initial meld: a player's first play must be rack-only melds totaling >= 30
  points (jokers count as the tile they represent); no table manipulation
  on that play.
- After melding, a turn either adds >= 1 rack tile (with arbitrary table
  rearrangement, all melds valid at end of turn) or draws one tile.
- When the pool is empty, a player who cannot (or chooses not to) play
  passes; the round ends when all players pass consecutively.
- A player who empties their rack wins. Losers score minus their remaining
  rack value (joker = 30); the winner scores plus the sum of those values.
  If the round ends by exhaustion, the player with the lowest rack value
  wins and scores the sum of the *differences* to the other players.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .melds import is_valid_meld
from .solver import Play, enumerate_plays
from .tiles import (
    JOKER,
    JOKER_PENALTY,
    counts_from_kinds,
    counts_value,
    empty_counts,
    full_deck_counts,
    kinds_from_counts,
    tile_name,
)

RACK_SIZE = 14


@dataclass
class TurnRecord:
    turn: int
    player: int
    action: str  # "meld" | "draw" | "pass"
    label: str
    tiles_played: int
    value_shed: int
    rack_size_after: int
    table_size: int
    pool_size: int
    num_candidates: int


@dataclass
class GameResult:
    winner: int
    scores: list[int]  # winner positive, losers negative
    turns: int
    by_exhaustion: bool
    seed: int
    turn_records: list[TurnRecord] = field(default_factory=list)


class RuleViolation(AssertionError):
    """A play failed engine-side validation (indicates a solver bug)."""


class Game:
    """One seeded round of Rummikub between ``len(agents)`` players (2-4)."""

    def __init__(
        self,
        agents,
        seed: int,
        first_player: int = 0,
        holdbacks: int = 0,
        record_playback: bool = False,
    ):
        if not (2 <= len(agents) <= 4):
            raise ValueError("Rummikub supports 2-4 players")
        self.agents = agents  # an entry may be None: that seat must supply
        # its choice via step(external_choice=...) — used for human play
        self.n = len(agents)
        self.seed = seed
        self.holdbacks = holdbacks
        rng = np.random.default_rng(seed)
        deck = kinds_from_counts(full_deck_counts())
        rng.shuffle(deck)
        self.racks = []
        for p in range(self.n):
            self.racks.append(counts_from_kinds(deck[p * RACK_SIZE : (p + 1) * RACK_SIZE]))
        self.pool: list[int] = deck[self.n * RACK_SIZE :]
        self.table_melds: list[tuple[int, ...]] = []
        self.table = empty_counts()
        self.has_melded = [False] * self.n
        self.current = first_player
        self.turn = 0
        self.records: list[TurnRecord] = []
        # per-player behavioral signals (cheap to maintain, used in obs)
        self.recent_actions: list[deque] = [deque(maxlen=5) for _ in range(self.n)]
        self.last_meld_turn = [0] * self.n
        self.draws_total = [0] * self.n
        self.record_playback = record_playback
        self.snapshots: list[dict] = []
        if record_playback:
            self.snapshots.append(self._snapshot(action="deal", label="deal", player=-1))

    @classmethod
    def from_position(
        cls,
        agents,
        racks: list[np.ndarray],
        table_melds: list[tuple[int, ...]],
        has_melded: list[bool],
        seed: int = 0,
        first_player: int = 0,
        holdbacks: int = 0,
        pool_size: int | None = None,
    ) -> "Game":
        """Build a game from a constructed position (probes, tests, analysis).

        The pool is formed from whatever tiles are not in racks/table
        (shuffled by seed), optionally truncated to ``pool_size``. Raises if
        the position over-uses any tile or contains an invalid meld.
        """
        game = cls(agents, seed=seed, first_player=first_player, holdbacks=holdbacks)
        table = empty_counts()
        for meld in table_melds:
            if not is_valid_meld(meld):
                raise ValueError(f"invalid meld in position: {meld}")
            for k in meld:
                table[k] += 1
        used = table.copy()
        for rack in racks:
            used = used + rack
        if (used > full_deck_counts()).any():
            raise ValueError("position uses more copies of a tile than exist")
        game.racks = [r.astype(np.int8).copy() for r in racks]
        game.table_melds = list(table_melds)
        game.table = table
        game.has_melded = list(has_melded)
        remaining = kinds_from_counts(full_deck_counts() - used)
        rng = np.random.default_rng(seed)
        rng.shuffle(remaining)
        game.pool = remaining if pool_size is None else remaining[: max(pool_size, 0)]
        game.snapshots = []
        if game.record_playback:
            game.snapshots.append(game._snapshot(action="deal", label="deal", player=-1))
        return game

    # ------------------------------------------------------------ helpers

    def observation(self, player: int) -> dict:
        """What the acting player may legally know.

        Includes everything a card-counting human could track: the unseen
        tile distribution (deck minus table minus own rack — split between
        the opponents' racks and the pool) and opponent behavior signals
        (recent draws reveal they had no play; time since their last meld).
        """
        others = [p for p in range(self.n) if p != player]
        return {
            "player": player,
            "rack": self.racks[player].copy(),
            "table": self.table.copy(),
            "table_melds": list(self.table_melds),
            "has_melded": self.has_melded[player],
            "opponent_rack_sizes": [int(self.racks[p].sum()) for p in others],
            "opponents_have_melded": [self.has_melded[p] for p in others],
            "unseen": full_deck_counts() - self.table - self.racks[player],
            "opp_recent_draws": [
                sum(1 for a in self.recent_actions[p] if a != "meld") for p in others
            ],
            "opp_turns_since_meld": [
                (self.turn - self.last_meld_turn[p]) // self.n for p in others
            ],
            "opp_draws_total": [self.draws_total[p] for p in others],
            "table_jokers": int(self.table[JOKER]),
            "pool_size": len(self.pool),
            "turn": self.turn,
        }

    def candidates(self) -> list[Play]:
        """Candidate plays for the player to move (for external drivers)."""
        p = self.current
        return enumerate_plays(
            self.table, self.racks[p], self.has_melded[p], holdbacks=self.holdbacks
        )

    def _snapshot(self, action: str, label: str, player: int, tiles_played: int = 0) -> dict:
        return {
            "turn": self.turn,
            "player": player,
            "action": action,
            "label": label,
            "tiles_played": tiles_played,
            "melds": [[tile_name(k) for k in meld] for meld in self.table_melds],
            "racks": [
                [tile_name(k) for k in kinds_from_counts(r)] for r in self.racks
            ],
            "pool_size": len(self.pool),
            "next_player": self.current,
        }

    def _validate_meld_play(self, player: int, play: Play) -> None:
        """Defensive check that a solver play is legal. Cheap vs. solving."""
        rack = self.racks[player]
        if play.rack_used is None or int(play.rack_used.sum()) < 1:
            raise RuleViolation("meld play must shed at least one rack tile")
        if (play.rack_used > rack).any():
            raise RuleViolation("play uses tiles not on the player's rack")
        new_melds = (
            self.table_melds + play.melds if not self.has_melded[player] else play.melds
        )
        used = empty_counts()
        for meld in new_melds:
            if not is_valid_meld(meld):
                raise RuleViolation(f"invalid meld {meld}")
            for k in meld:
                used[k] += 1
        expected = self.table + play.rack_used
        if not (used == expected).all():
            raise RuleViolation("table arrangement does not conserve tiles")

    # ------------------------------------------------------------ turn loop

    def step(self, external_choice: int | None = None) -> int | None:
        """Play one turn. Returns the winner if the game ended, else None.

        ``external_choice`` supplies the move for an agent-less seat (human
        play through the UI); it indexes into :meth:`candidates`.
        """
        p = self.current
        self.turn += 1
        plays = enumerate_plays(
            self.table, self.racks[p], self.has_melded[p], holdbacks=self.holdbacks
        )
        if external_choice is not None:
            choice = external_choice
        elif self.agents[p] is not None:
            choice = self.agents[p].choose(self.observation(p), plays)
        else:
            raise ValueError(f"seat {p} has no agent; pass external_choice")
        play = plays[choice]

        if play.action == "meld":
            self._validate_meld_play(p, play)
            if not self.has_melded[p]:
                self.table_melds = self.table_melds + play.melds
                self.has_melded[p] = True
            else:
                self.table_melds = play.melds
            self.table = self.table + play.rack_used
            self.racks[p] = self.racks[p] - play.rack_used
            action, label = "meld", play.label
            tiles_played, value_shed = play.tiles, play.shed_value
        elif self.pool:
            k = self.pool.pop()
            self.racks[p][k] += 1
            action, label = "draw", "draw"
            tiles_played = value_shed = 0
        else:
            action, label = "pass", "pass"
            tiles_played = value_shed = 0

        self.recent_actions[p].append(action)
        if action == "meld":
            self.last_meld_turn[p] = self.turn
        elif action == "draw":
            self.draws_total[p] += 1
        self.records.append(
            TurnRecord(
                turn=self.turn,
                player=p,
                action=action,
                label=label,
                tiles_played=tiles_played,
                value_shed=value_shed,
                rack_size_after=int(self.racks[p].sum()),
                table_size=int(self.table.sum()),
                pool_size=len(self.pool),
                num_candidates=len(plays),
            )
        )
        self.current = (p + 1) % self.n
        if self.record_playback:
            self.snapshots.append(
                self._snapshot(action=action, label=label, player=p, tiles_played=tiles_played)
            )

        if self.racks[p].sum() == 0:
            return p
        return None

    def _all_passed_recently(self) -> bool:
        if len(self.records) < self.n:
            return False
        return all(r.action == "pass" for r in self.records[-self.n :])

    def play(self, max_turns: int = 2000) -> GameResult:
        winner = None
        by_exhaustion = False
        while self.turn < max_turns:
            winner = self.step()
            if winner is not None:
                break
            if self._all_passed_recently():
                by_exhaustion = True
                break
        rack_values = [counts_value(r, joker_value=JOKER_PENALTY) for r in self.racks]
        if winner is None:
            if not by_exhaustion:
                raise RuleViolation(f"game exceeded {max_turns} turns")
            winner = int(np.argmin(rack_values))
        scores = [0] * self.n
        for q in range(self.n):
            if q != winner:
                scores[q] = -(rack_values[q] - rack_values[winner])
        scores[winner] = -sum(scores[q] for q in range(self.n) if q != winner)
        return GameResult(
            winner=winner,
            scores=scores,
            turns=self.turn,
            by_exhaustion=by_exhaustion,
            seed=self.seed,
            turn_records=self.records,
        )
