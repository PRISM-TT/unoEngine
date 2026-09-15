"""Fixed deterministic move selection for the benchmark agent.

Priority order (no randomness anywhere; ties break by supplied legal order):

1. Finish immediately when a legal play empties our hand.
2. Answer an imminent opponent finish (next unfinished seat holds one card)
   with penalty/skip/direction effects: Draw Two / Wild Draw Four first,
   then Skip, then Reverse.
3. Otherwise score every legal option on:
   - follow-up options left in our hand (exact, we know our cards),
   - the next opponents' probability of being forced to draw (finite
     population estimates from ``probabilities``), and
   - preserving flexible Wilds (playing one costs).
   AFTER_DRAW ``keep`` and initial colour choices are scored on the same
   scale as plays, so a drawn Wild is kept when its flexibility beats the
   tempo of playing it.

Every belief is rebuilt from the full public history on each call
(``knowledge.reconstruct``); the returned checkpoint is always None.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from uno_benchmark import knowledge
from uno_benchmark import probabilities as prob
from uno_benchmark.cards import (
    DRAW_TWO,
    REVERSE,
    SKIP,
    WILD,
    WILD_DRAW_FOUR,
    Face,
    face_of,
    is_playable_face,
)

# Fixed scoring weights (see STRATEGY docs; tuned once, never per game).
DANGER_PENALTY = 20.0  # Draw Two / WD4 into a one-card next player
DANGER_SKIP = 15.0  # Skip a one-card next player
DANGER_REVERSE = 10.0  # Reverse away from a one-card next player
W_FOLLOW = 1.0  # weight: own follow-up plays after our move
W_BLOCK = 2.0  # weight: upcoming opponents' must-draw probability
WILD_COST = 1.5  # spending a flexible Wild
WD4_COST = 1.0  # spending a flexible Wild Draw Four
PLAY_TEMPO = 0.1  # tiny nudge: playing beats keeping, all else equal


def next_unfinished(seat: int, direction: int, finished: set[int]) -> int:
    """Seat after ``seat`` in turn order that has not finished yet."""
    seat_now = seat
    for _ in range(4):
        seat_now = (seat_now + direction) % 4
        if seat_now not in finished:
            return seat_now
    return seat


def count_followup(remaining: list[Face], new_top: Face,
                   new_active: str | None) -> int:
    """Exact follow-up plays in our remaining hand (we know our cards)."""
    has_color = any(color == new_active for color, _, _ in remaining)
    return sum(1 for face in remaining
               if is_playable_face(face, new_top, new_active, has_color))


@dataclass
class _TableContext:
    """Per-decision inputs shared by the scoring helpers (immutable view)."""

    seat: int
    direction: int
    finished: set[int]
    hand_sizes: list[int]
    hand_faces: list[Face]
    beliefs: knowledge.TableBeliefs
    pool: Counter[Face]

    def pool_total(self) -> int:
        """Total unknown cards available to the other seats."""
        return sum(self.pool.values())

    def must_draw(self, opponent: int, color: str | None, top: Face) -> float:
        """P(``opponent`` is forced to draw in this context)."""
        hand_size = (self.hand_sizes[opponent]
                     if opponent < len(self.hand_sizes) else 0)
        if opponent in self.finished or hand_size <= 0 or self.pool_total() <= 0:
            return 0.0
        belief = self.beliefs.seats[opponent]
        constrained = belief.constrained_count(hand_size)
        counts = prob.count_pool_faces(self.pool, color, top)
        return prob.prob_must_draw(
            hand_size, constrained, self.pool_total(), counts,
            belief.matches_context(color, top[1], top[2]))

    def block_score(self, color: str | None, top: Face) -> float:
        """Weighted must-draw pressure on the next two opponents."""
        first = next_unfinished(self.seat, self.direction, self.finished)
        second = next_unfinished(first, self.direction, self.finished)
        return (self.must_draw(first, color, top)
                + 0.5 * self.must_draw(second, color, top))


def _build_context(observation: dict[str, Any]) -> _TableContext:
    """Rebuild beliefs and the unknown pool from the public observation."""
    seat = observation["seat"]
    hand_faces = [face_of(card) for card in observation.get("hand") or []]
    beliefs = knowledge.reconstruct(observation.get("history") or [], seat)
    obs_top = face_of(observation.get("top_discard") or {})
    obs_active = observation.get("active_color")
    if (not beliefs.consistent or beliefs.top != obs_top
            or beliefs.active_color != obs_active):
        # Never act on corrupt beliefs: drop absence info and the discard
        # identities (unknown = deck minus our hand), scoring stays sane.
        for belief in beliefs.seats:
            belief.clear()
        beliefs.discard = []
    pool = knowledge.unknown_counter(hand_faces, beliefs.discard)
    return _TableContext(
        seat=seat,
        direction=observation.get("direction", 1),
        finished=set(observation.get("finished_order") or []),
        hand_sizes=list(observation.get("hand_sizes") or [0, 0, 0, 0]),
        hand_faces=hand_faces,
        beliefs=beliefs,
        pool=pool,
    )


def _danger_bonus(kind: str) -> float:
    """Extra score for punishing a one-card next player."""
    if kind in (DRAW_TWO, WILD_DRAW_FOUR):
        return DANGER_PENALTY
    if kind == SKIP:
        return DANGER_SKIP
    if kind == REVERSE:
        return DANGER_REVERSE
    return 0.0


def _score_play(ctx: _TableContext, action: dict[str, Any],
                danger_next: bool) -> float:
    """Score a ``play`` action on the shared scale."""
    face = face_of(action.get("card") or {})
    wild = face[1] in (WILD, WILD_DRAW_FOUR)
    color = action.get("color") if wild else face[0]
    new_top: Face = (None, face[1], None) if wild else face
    remaining = list(ctx.hand_faces)
    try:
        remaining.remove(face)
    except ValueError:
        pass
    score = (W_FOLLOW * count_followup(remaining, new_top, color)
             + W_BLOCK * ctx.block_score(color, new_top)
             + PLAY_TEMPO)
    if face[1] == WILD:
        score -= WILD_COST
    elif face[1] == WILD_DRAW_FOUR:
        score -= WD4_COST
    if danger_next:
        score += _danger_bonus(face[1])
    return score


def _score_action(ctx: _TableContext, action: dict[str, Any],
                  danger_next: bool, obs_top: Face,
                  obs_active: str | None) -> float | None:
    """Score one legal action, or ``None`` for an unknown action type."""
    atype = action.get("type")
    if atype == "draw":
        return 0.0  # only legal option in its phase (fast path above)
    if atype == "keep":
        return (W_FOLLOW * count_followup(ctx.hand_faces, obs_top, obs_active)
                + W_BLOCK * ctx.block_score(obs_active, obs_top))
    if atype == "choose_color":
        color = action.get("color")
        return (W_FOLLOW * count_followup(ctx.hand_faces, obs_top, color)
                + W_BLOCK * ctx.block_score(color, obs_top))
    if atype == "play":
        return _score_play(ctx, action, danger_next)
    return None


def select_action(observation: dict[str, Any],
                  _agent_state: Any) -> tuple[str, Any]:
    """Return ``(action_id, None)``; always one of the supplied legal actions.

    The benchmark is stateless, so the incoming checkpoint is ignored.
    """
    legal = observation.get("legal_actions") or []
    if not legal:
        raise RuntimeError("benchmark: no legal actions supplied")
    if len(legal) == 1:
        return legal[0]["action_id"], None

    ctx = _build_context(observation)
    obs_top = face_of(observation.get("top_discard") or {})
    obs_active = observation.get("active_color")
    next_seat = next_unfinished(ctx.seat, ctx.direction, ctx.finished)
    danger_next = (next_seat not in ctx.finished
                   and next_seat < len(ctx.hand_sizes)
                   and ctx.hand_sizes[next_seat] == 1)

    # 1. Finish immediately when possible.
    if len(ctx.hand_faces) == 1:
        for action in legal:
            if action.get("type") == "play":
                return action["action_id"], None

    best_id = legal[0]["action_id"]
    best_score = None
    for action in legal:
        score = _score_action(ctx, action, danger_next, obs_top, obs_active)
        if score is None:
            continue  # unknown type: never select it
        if best_score is None or score > best_score:
            best_score = score
            best_id = action["action_id"]
    return best_id, None
