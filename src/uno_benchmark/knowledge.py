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
from typing import Any

from uno_benchmark.cards import WILD, WILD_DRAW_FOUR, Face, build_deck_faces, face_of

DECK_COUNTER: Counter[Face] = Counter(build_deck_faces())


def pending_penalty(history: list[dict[str, Any]]) -> int:
    """Return the unresolved Draw Two / Wild Draw Four total.

    The organizer deliberately keeps the wire action vocabulary unchanged:
    ``draw`` accepts a pending penalty and ``play`` continues it.  The public
    history is sufficient to reconstruct the amount after a restart, so the
    benchmark does not need process-local state.
    """
    total = 0
    for ev in history:
        if ev.get("type") == "play":
            kind = face_of(ev.get("card") or {})[1]
            if kind == "draw_two":
                total += 2
            elif kind == "wild_draw_four":
                total += 4
        elif ev.get("type") == "penalty_draw":
            total = 0
    return total


@dataclass
class SeatBelief:
    """Absence knowledge for one opponent seat (index = seat number).

    The seat number is implied by its position in :attr:`TableBeliefs.seats`.
    """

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

    def matches_context(self, active_color: str | None, top_kind: str,
                        top_value: int | None) -> bool:
        """Whether this seat's absence info applies to the current context."""
        return (self.has_constraint
                and self.constraint_color == active_color
                and self.constraint_kind == top_kind
                and self.constraint_value == top_value)

    def clear(self) -> None:
        """Drop this seat's absence info (e.g. after it finished)."""
        self.has_constraint = False
        self.constraint_color = None
        self.constraint_kind = None
        self.constraint_value = None
        self.hand_before = 0
        self.plays_after = 0
        self.auto_kept = 0


@dataclass
class TableBeliefs:
    """Replayed public table state plus per-seat absence knowledge."""

    discard: list[Face] = field(default_factory=list)  # believed discard faces
    top: Face | None = None
    active_color: str | None = None
    seats: list[SeatBelief] = field(default_factory=list)  # one belief per table seat
    consistent: bool = True  # replay agrees with the observation


@dataclass
class _ReplayState:
    """Mutable cursor over the public table state while replaying."""

    discard: list[Face] = field(default_factory=list)
    top: Face | None = None
    active: str | None = None


def _set_initial_discard(state: _ReplayState, card: Any) -> None:
    """Reset the discard pile from a start / initial-discard event."""
    face = face_of(card or {})
    state.discard = [face]
    state.top = face
    state.active = face[0]


def _replay_play(beliefs: TableBeliefs, state: _ReplayState,
                 ev: dict[str, Any], own_seat: int) -> None:
    """Apply a public ``play`` event to the table state."""
    face = face_of(ev.get("card") or {})
    state.discard.append(face)
    state.top = face
    # Wild choices ride on the event; coloured cards set their colour.
    if face[1] in (WILD, WILD_DRAW_FOUR):
        state.active = ev.get("active_color", state.active)
    else:
        state.active = face[0]
    seat = ev.get("seat")
    # from_draw plays spend the just-drawn card, not a constrained one.
    if seat is not None and seat != own_seat and not ev.get("from_draw"):
        beliefs.seats[seat].plays_after += 1


def _replay_normal_draw(beliefs: TableBeliefs, state: _ReplayState,
                        ev: dict[str, Any], own_seat: int) -> None:
    """Record the absence constraint proven by a normal draw."""
    seat = ev.get("seat")
    top = state.top
    if seat is None or seat == own_seat or top is None:
        return
    drawn = int(ev.get("drawn") or 0)
    sizes = ev.get("hand_sizes") or []
    hand_before = sizes[seat] - drawn if seat < len(sizes) else 0
    belief = beliefs.seats[seat]
    belief.has_constraint = True
    belief.constraint_color = state.active
    belief.constraint_kind = top[1]
    belief.constraint_value = top[2]
    belief.hand_before = max(0, hand_before)
    belief.plays_after = 0
    belief.auto_kept = 0


def _replay_keep_auto(beliefs: TableBeliefs, ev: dict[str, Any],
                      own_seat: int) -> None:
    """Record an auto-kept draw proven unplayable in a matching context."""
    seat = ev.get("seat")
    if seat is None or seat == own_seat:
        return
    belief = beliefs.seats[seat]
    if belief.has_constraint:
        belief.auto_kept += 1


def _replay_finish(beliefs: TableBeliefs, ev: dict[str, Any],
                   own_seat: int) -> None:
    """Clear a seat's constraints once it finishes."""
    seat = ev.get("seat")
    if seat is not None and seat != own_seat:
        beliefs.seats[seat].clear()


def _check_recycling(beliefs: TableBeliefs, state: _ReplayState,
                     reported: Any) -> None:
    """Update discard identities when public sizes show a recycle."""
    if not isinstance(reported, int):
        return
    if state.top is not None and reported < len(state.discard):
        # The engine keeps only the top discard; every other discard card
        # re-entered the unknown pool.
        state.discard = [state.top]
    elif reported > len(state.discard):
        beliefs.consistent = False


def _replay_event(beliefs: TableBeliefs, state: _ReplayState,
                  ev: dict[str, Any], own_seat: int) -> None:
    """Apply one public history event to the table state."""
    etype = ev.get("type")
    if etype == "game_start":
        _set_initial_discard(state, ev.get("initial_discard"))
    elif etype == "initial_discard":
        _set_initial_discard(state, ev.get("card"))
    elif etype == "initial_color_choice":
        state.active = ev.get("color")
    elif etype == "play":
        _replay_play(beliefs, state, ev, own_seat)
    elif etype == "draw":
        _replay_normal_draw(beliefs, state, ev, own_seat)
    elif etype == "keep_auto":
        _replay_keep_auto(beliefs, ev, own_seat)
    elif etype in ("finish", "finish_auto"):
        _replay_finish(beliefs, ev, own_seat)
    _check_recycling(beliefs, state, ev.get("discard_pile_size"))


def reconstruct(
    history: list[dict[str, Any]], own_seat: int, players: int | None = None
) -> TableBeliefs:
    """Replay public events into table beliefs (no hidden state used)."""
    if players is None:
        players = next((len(e["hand_sizes"]) for e in history if isinstance(e.get("hand_sizes"), list)), 4)
    beliefs = TableBeliefs(seats=[SeatBelief() for _ in range(players)])
    state = _ReplayState()
    for ev in history:
        _replay_event(beliefs, state, ev, own_seat)
    beliefs.discard = state.discard
    beliefs.top = state.top
    beliefs.active_color = state.active
    return beliefs


def unknown_counter(hand_faces: list[Face],
                    discard_faces: list[Face]) -> Counter[Face]:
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


def audit_expected_unknown(hand_sizes: list[int], own_seat: int,
                           draw_pile_size: int) -> int:
    """Expected unknown count: every other hand plus the draw pile."""
    return sum(n for s, n in enumerate(hand_sizes) if s != own_seat) + draw_pile_size
