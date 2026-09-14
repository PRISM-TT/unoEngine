"""Belief reconstruction from the full public history (standard library only).

Rebuilt from scratch on every decision, so behaviour is deterministic and
restart-safe without relying on process memory. The replay tracks:

- the current discard pile's card identities (public: every play is shown),
  with recycling detected from public pile-size changes -- recycled cards
  re-enter the unknown pool and are never subtracted permanently;
- the active colour and top card, cross-checked against the observation;
- per-opponent absence constraints from *normal* draws (``draw`` events).
  Initial and action-card penalties (``initial_draw_two``,
  ``penalty_draw``) are acquisitions only and never establish absence.

A normal draw proves the seat held no legal card *before* drawing: no
active-colour card, no top value/kind match, no Wild, and no Wild Draw Four
(a WD4 would have been legal exactly when no active-colour card is held, so
holding one contradicts the draw). Subsequent acquisitions weaken the
constraint: only ``hand_before - plays_after`` cards are still covered, plus
auto-kept cards proven unplayable in the same context. Voluntary keeps prove
nothing about the drawn card and leave the constraint unchanged; zero-card
draws establish absence with no acquisition; plays of a drawn card
(``from_draw``) do not consume a constrained card.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from uno_benchmark.cards import (
    COLOURED_ACTIONS,
    DRAW_TWO,
    NUMBER,
    REVERSE,
    SKIP,
    WILD,
    WILD_DRAW_FOUR,
    build_deck_faces,
    face_of,
)

DECK_COUNTER: Counter = Counter(build_deck_faces())


@dataclass
class SeatBelief:
    """Absence knowledge for one opponent seat."""

    seat: int
    has_constraint: bool = False
    constraint_color: str | None = None
    constraint_kind: str | None = None
    constraint_value: int | None = None
    hand_before: int = 0
    plays_after: int = 0
    auto_kept: int = 0

    def constrained_count(self, current_hand: int) -> int:
        """Cards of the current hand still covered by the absence info."""
        if not self.has_constraint:
            return 0
        covered = self.hand_before - self.plays_after + self.auto_kept
        return max(0, min(covered, current_hand))

    def matches_context(self, active_color, top_kind, top_value) -> bool:
        return (self.has_constraint
                and self.constraint_color == active_color
                and self.constraint_kind == top_kind
                and self.constraint_value == top_value)

    def clear(self) -> None:
        self.has_constraint = False
        self.constraint_color = None
        self.constraint_kind = None
        self.constraint_value = None
        self.hand_before = 0
        self.plays_after = 0
        self.auto_kept = 0


@dataclass
class TableBeliefs:
    discard: list = field(default_factory=list)  # believed discard identities
    top: tuple | None = None
    active_color: str | None = None
    seats: list = field(default_factory=list)  # SeatBelief per seat 0..3
    consistent: bool = True  # replay agrees with the observation


def reconstruct(history: list, own_seat: int) -> TableBeliefs:
    """Replay public events into table beliefs (no hidden state used)."""
    beliefs = TableBeliefs(seats=[SeatBelief(seat=s) for s in range(4)])
    discard: list = []
    top = None
    active = None

    for ev in history:
        etype = ev.get("type")
        seat = ev.get("seat")
        if etype == "game_start":
            init = ev.get("initial_discard") or {}
            face = face_of(init)
            discard = [face]
            top = face
            active = face[0]
        elif etype == "initial_discard":
            face = face_of(ev.get("card") or {})
            discard = [face]
            top = face
            active = face[0]
        elif etype == "initial_color_choice":
            active = ev.get("color")
        elif etype == "play":
            face = face_of(ev.get("card") or {})
            discard.append(face)
            top = face
            # Wild choices ride on the event; coloured cards set their colour.
            if face[1] in (WILD, WILD_DRAW_FOUR):
                active = ev.get("active_color", active)
            else:
                active = face[0]
            if seat is not None and seat != own_seat:
                if not ev.get("from_draw"):
                    beliefs.seats[seat].plays_after += 1
                # from_draw plays spend the just-drawn card, not a
                # previously constrained one.
        elif etype == "draw":
            drawn = int(ev.get("drawn") or 0)
            if seat is not None and seat != own_seat and top is not None:
                sizes = ev.get("hand_sizes") or []
                hand_before = sizes[seat] - drawn if seat < len(sizes) else 0
                belief = beliefs.seats[seat]
                belief.has_constraint = True
                belief.constraint_color = active
                belief.constraint_kind = top[1]
                belief.constraint_value = top[2]
                belief.hand_before = max(0, hand_before)
                belief.plays_after = 0
                belief.auto_kept = 0
        elif etype == "keep_auto":
            if seat is not None and seat != own_seat:
                belief = beliefs.seats[seat]
                if belief.has_constraint:
                    # The drawn card was proven unplayable in this context.
                    belief.auto_kept += 1
        elif etype in ("finish", "finish_auto"):
            if seat is not None and seat != own_seat:
                beliefs.seats[seat].clear()
        # Recycling is public: the engine keeps only the top discard, so a
        # reported discard size below our tracked size means every other
        # discard card re-entered the unknown pool.
        reported = ev.get("discard_pile_size")
        if (isinstance(reported, int) and top is not None
                and reported < len(discard)):
            discard = [top]
        elif (isinstance(reported, int) and reported > len(discard)):
            beliefs.consistent = False

    beliefs.discard = discard
    beliefs.top = top
    beliefs.active_color = active
    return beliefs


def unknown_counter(hand_faces: list, discard_faces: list) -> Counter:
    """Cards not in our hand and not in the known discard pile.

    These are exactly the other hands plus the draw pile (recycled cards
    included, since recycling drops them from ``discard_faces``).
    """
    pool = Counter(DECK_COUNTER)
    for face in hand_faces:
        pool[face] -= 1
    for face in discard_faces:
        pool[face] -= 1
    for face in list(pool):
        if pool[face] <= 0:
            del pool[face]
    return pool


def audit_expected_unknown(hand_sizes: list, own_seat: int,
                           draw_pile_size: int) -> int:
    """Expected unknown count: every other hand plus the draw pile."""
    return sum(n for s, n in enumerate(hand_sizes) if s != own_seat) + draw_pile_size
