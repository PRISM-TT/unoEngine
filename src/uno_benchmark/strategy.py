"""Fixed deterministic move selection for the benchmark agent.

Priority order (no randomness anywhere; ties break by supplied legal order):

1. Finish immediately when a legal play empties our hand, or when a
   turn-preserving Skip chain (opponents never act along it) guarantees the
   finish within a bounded number of our own turns.
2. Continue an incoming multiplier chain when useful: Draw Two answers Draw
   Two, while WD4 answers either multiplier. Accepting a penalty is scored as
   losing tempo and taking the accumulated cards.
3. Answer short-hand opponents per attack: Draw Two / WD4 first, then Skip,
   then Reverse. The defence weight is scaled by the victim's estimated
   chance of finishing in the context we leave (a history-proven dead card
   earns nothing), Draw Two / WD4 add the value of the forced cards
   separately, a Reverse earns nothing when the denied seat still moves next
   (two players), and handing the upcoming move to a live threat is
   penalised.
4. Otherwise score every legal option on:
   - follow-up options left in our hand (doubled weight with 2 cards to set
     up the finish). When the move keeps the turn the context is exact and
     small hands get a bounded lookahead over our own cards; otherwise the
     count is discounted because intervening players can change the top,
   - the next opponents' probability of being forced to draw (finite
     population estimates from ``probabilities``, with absence info
     persisting across context changes and card conservation respected),
     weighted by distance over all three unfinished opponents, and
   - preserving flexible Wilds (playing one costs, scaled by our hand
     size: cheap to dump with 3 or fewer cards, full price at 5+), plus a
     tempo reward for playing that outweighs keeping an equally useful draw.
    AFTER_DRAW ``keep`` is scored on the same scale; initial colour choices
    are valued by the best play they enable (the engine keeps the turn), so
    a drawn Wild is kept only when its flexibility beats playing it (with an
    extra keep incentive for a lone drawn Wild in a big hand).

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
    COLORS,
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
DANGER_PENALTY = 20.0  # weight: Draw Two / WD4 denies a live finish
DANGER_SKIP = 15.0  # weight: Skip denies a live finish
DANGER_REVERSE = 10.0  # weight: Reverse denies a live finish
PENALTY_PER_CARD = 1.0  # value of each forced draw (Draw Two x2, WD4 x4)
STACK_CARD_BONUS = 1.0  # value of adding cards to an existing attack chain
TWO_CARD_RISK = 0.2  # finish-risk scale for a two-card seat (vs one card)
HAND_TURN_TO_ONE = 10.0  # weight: handing the upcoming move to a live threat
W_FOLLOW = 1.0  # weight: own follow-up plays after our move
W_FOLLOW_SETUP = 2.0  # follow-up weight with 2 cards (finish setup)
W_BLOCK = 2.0  # weight: upcoming opponents' must-draw probability
WILD_COST = 1.5  # spending a flexible Wild (full price, big hand)
WD4_COST = 1.0  # spending a flexible Wild Draw Four (full price, big hand)
PLAY_TEMPO = 1.1  # reward removing a card: playing beats keeping, same scale
KEEP_DRAWN_WILD = 1.0  # extra incentive to keep a drawn Wild (big hand only)
KEEP_WILD_HAND_MIN = 5  # hand size at/above which a drawn lone Wild is kept
DUMP_HAND_MAX = 3  # hand size at/below which Wilds are spent freely
FOLLOW_UNPRESERVED = 0.5  # follow-up discount when opponents can change top
LOOKAHEAD_HAND_MAX = 4  # bounded-lookahead only for hands this small or less
LOOKAHEAD_DEPTH = 4  # max own moves explored by the follow-up lookahead
GUARANTEED_CHAIN_MAX = 4  # max own turns searched for a guaranteed finish


def next_unfinished(
    seat: int, direction: int, finished: set[int], players: int = 4
) -> int:
    """Seat after ``seat`` in turn order that has not finished yet."""
    seat_now = seat
    for _ in range(players):
        seat_now = (seat_now + direction) % players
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
    phase: str = "TURN"
    drawn_ref: str | None = None
    pending_penalty: int = 0

    @property
    def players(self) -> int:
        return len(self.hand_sizes)

    def pool_total(self) -> int:
        """Total unknown cards available to the other seats."""
        return sum(self.pool.values())

    def must_draw(self, opponent: int, color: str | None, top: Face) -> float:
        """P(``opponent`` is forced to draw in this context)."""
        if opponent == self.seat:
            return 0.0
        hand_size = (self.hand_sizes[opponent]
                     if opponent < len(self.hand_sizes) else 0)
        if opponent in self.finished or hand_size <= 0 or self.pool_total() <= 0:
            return 0.0
        belief = self.beliefs.seats[opponent]
        constrained = belief.constrained_count(hand_size)
        counts = prob.count_pool_faces(self.pool, color, top)
        if belief.matches_context(color, top[1], top[2]):
            return prob.prob_must_draw(
                hand_size, constrained, self.pool_total(), counts, True)
        restricted = None
        if belief.has_constraint:
            # Stale context: covered cards still exclude the old colour,
            # the old kind/value match, and all Wilds.
            restricted = prob.count_restricted_faces(
                self.pool,
                (belief.constraint_color, belief.constraint_kind,
                 belief.constraint_value),
                color, top)
        return prob.prob_must_draw(
            hand_size, constrained, self.pool_total(), counts, False,
            restricted)

    def finish_risk(self, opponent: int, color: str | None,
                    top: Face) -> float:
        """Estimated chance a short seat finishes before we act again.

        A one-card seat finishes exactly when it can play, so the estimate is
        ``P(can play)`` in the given context; a two-card seat still needs two
        plays and is scaled down by :data:`TWO_CARD_RISK`. Longer hands are
        not treated as threats here (the danger weights are calibrated for
        the endgame). History that proves the covered card unplayable drives
        this to zero, so attacks are not rewarded against a dead card.
        """
        if opponent == self.seat or opponent in self.finished:
            return 0.0
        hand_size = (self.hand_sizes[opponent]
                     if opponent < len(self.hand_sizes) else 0)
        if hand_size <= 0:
            return 0.0
        can_play = 1.0 - self.must_draw(opponent, color, top)
        if hand_size == 1:
            return can_play
        if hand_size == 2:
            return TWO_CARD_RISK * can_play
        return 0.0

    def block_from(self, color: str | None, top: Face, first: int,
                   direction: int) -> float:
        """Weighted must-draw pressure on each opponent in turn order.

        ``first`` is the seat to move next after our action; pressure decays
        by half at each seat. Finished seats are skipped, and reaching our own
        seat ends the chain (a lone survivor has nobody to pressure).
        """
        total = 0.0
        weight = 1.0
        seat = first
        for _ in range(max(0, self.players - 1)):
            if seat == self.seat or seat in self.finished:
                break
            total += weight * self.must_draw(seat, color, top)
            weight *= 0.5
            seat = next_unfinished(seat, direction, self.finished, self.players)
        return total

    def block_score(self, color: str | None, top: Face) -> float:
        """Weighted must-draw pressure on the upcoming opponents."""
        first = next_unfinished(self.seat, self.direction, self.finished, self.players)
        return self.block_from(color, top, first, self.direction)


@dataclass
class _Consequences:
    """Who a played card actually affects (mirrors the engine effects)."""

    new_direction: int  # direction after the play (flipped by Reverse)
    denied: int | None  # seat losing its upcoming turn (Skip/Reverse victim)
    penalized: int | None  # seat forced to draw (Draw Two/WD4 recipient)
    next_to_move: int  # seat to move after this play resolves
    decision_seat: int | None = None  # seat first offered a stack/draw choice


@dataclass(frozen=True)
class _Position:
    """A hypothetical context for bounded own-move lookahead (immutable)."""

    hand: tuple[Face, ...]
    top: Face
    active: str | None
    direction: int
    finished: set[int]
    seat: int
    players: int = 4


def _resolve_effects(seat: int, direction: int, finished: set[int],
                     kind: str, players: int = 4) -> _Consequences:
    """Resolve ``kind`` played from ``seat`` into engine turn-order effects.

    Draw Two / WD4 hand the next unfinished seat the multiplier decision;
    accepting the penalty then skips that seat. Skip removes the next
    unfinished seat's turn; Reverse flips the direction so the seat that
    would have moved next is denied while the opposite side moves instead.
    """
    if kind == REVERSE:
        denied = next_unfinished(seat, direction, finished, players)
        new_direction = -direction
        nxt = next_unfinished(seat, new_direction, finished, players)
        return _Consequences(new_direction, denied, None, nxt)
    nxt = next_unfinished(seat, direction, finished, players)
    if kind == SKIP:
        after = next_unfinished(nxt, direction, finished, players)
        return _Consequences(direction, nxt, None, after)
    if kind in (DRAW_TWO, WILD_DRAW_FOUR):
        # Keep ``next_to_move`` as the eventual post-penalty seat for the
        # older scoring helpers, while recording the actual next decision:
        # the recipient may stack or accept the accumulated penalty.
        after = next_unfinished(nxt, direction, finished, players)
        return _Consequences(direction, None, nxt, after, nxt)
    return _Consequences(direction, None, None, nxt)


def _consequences(ctx: _TableContext, kind: str) -> _Consequences:
    """Resolve ``kind`` played from our seat (see :func:`_resolve_effects`)."""
    return _resolve_effects(ctx.seat, ctx.direction, ctx.finished, kind, ctx.players)


def _distinct_faces(hand: list[Face]) -> list[Face]:
    """Hand faces with duplicates removed, preserving first-seen order."""
    seen: list[Face] = []
    for face in hand:
        if face not in seen:
            seen.append(face)
    return seen


def _color_options(kind: str, face: Face) -> tuple[str | None, ...]:
    """Colours a play may choose: every colour for Wilds, else the card's."""
    if kind in (WILD, WILD_DRAW_FOUR):
        return COLORS
    return (face[0],)


def _chain_length(pos: _Position, depth: int) -> int:
    """Bounded lookahead: cards we can still play before the turn leaves us.

    Search is over our own cards only (no opponent model), capped by hand
    size and ``depth``. Every playable card counts; a play that keeps the turn
    (Skip) lets us look one card further, so a preserved context is evaluated
    as the state we actually reach on our next turn rather than a
    single-move count. A multiplier is not turn-preserving because its
    recipient may stack or accept the penalty.
    """
    if not pos.hand or depth <= 0:
        return 0
    has_color = any(color == pos.active for color, _, _ in pos.hand)
    best = 0
    for face in _distinct_faces(list(pos.hand)):
        if not is_playable_face(face, pos.top, pos.active, has_color):
            continue
        remaining = list(pos.hand)
        remaining.remove(face)
        if not remaining:
            best = max(best, 1)
            continue
        kind = face[1]
        cons = _resolve_effects(pos.seat, pos.direction, pos.finished, kind, pos.players)
        actual_next = cons.decision_seat or cons.next_to_move
        if actual_next != pos.seat:
            best = max(best, 1)
            continue
        new_top: Face = (None, kind, None) if kind in (
            WILD, WILD_DRAW_FOUR) else face
        for color in _color_options(kind, face):
            child = _Position(tuple(remaining), new_top, color,
                              cons.new_direction, pos.finished, pos.seat, pos.players)
            best = max(best, 1 + _chain_length(child, depth - 1))
    return best


def _can_finish_chain(pos: _Position, depth: int) -> bool:
    """Whether ``pos``'s hand can be emptied while always keeping the turn.

    Opponents never act along such a chain (each chosen play returns the turn
    to us), so the finish is guaranteed. Depth caps the search; the first
    play that empties the hand wins regardless of its effect.
    """
    if not pos.hand:
        return True
    if depth <= 0:
        return False
    has_color = any(color == pos.active for color, _, _ in pos.hand)
    for face in _distinct_faces(list(pos.hand)):
        if not is_playable_face(face, pos.top, pos.active, has_color):
            continue
        remaining = list(pos.hand)
        remaining.remove(face)
        if not remaining:
            return True
        kind = face[1]
        cons = _resolve_effects(pos.seat, pos.direction, pos.finished, kind, pos.players)
        actual_next = cons.decision_seat or cons.next_to_move
        if actual_next != pos.seat:
            continue
        new_top: Face = (None, kind, None) if kind in (
            WILD, WILD_DRAW_FOUR) else face
        for color in _color_options(kind, face):
            child = _Position(tuple(remaining), new_top, color,
                              cons.new_direction, pos.finished, pos.seat, pos.players)
            if _can_finish_chain(child, depth - 1):
                return True
    return False


def _action_guarantees_finish(ctx: _TableContext, action: dict[str, Any],
                              max_depth: int) -> bool:
    """Whether playing ``action`` forces our hand empty within ``max_depth``."""
    face = face_of(action.get("card") or {})
    kind = face[1]
    remaining = list(ctx.hand_faces)
    try:
        remaining.remove(face)
    except ValueError:
        return False
    if not remaining:
        return True
    cons = _resolve_effects(ctx.seat, ctx.direction, ctx.finished, kind, ctx.players)
    actual_next = cons.decision_seat or cons.next_to_move
    if actual_next != ctx.seat:
        return False
    wild = kind in (WILD, WILD_DRAW_FOUR)
    color = action.get("color") if wild else face[0]
    new_top: Face = (None, kind, None) if wild else face
    position = _Position(tuple(remaining), new_top, color,
                         cons.new_direction, ctx.finished, ctx.seat, ctx.players)
    return _can_finish_chain(position, max_depth - 1)


def _build_context(observation: dict[str, Any]) -> _TableContext:
    """Rebuild beliefs and the unknown pool from the public observation."""
    seat = observation["seat"]
    hand_faces = [face_of(card) for card in observation.get("hand") or []]
    history = observation.get("history") or []
    reported_hand_sizes = observation.get("hand_sizes")
    hand_sizes = list(reported_hand_sizes) if isinstance(reported_hand_sizes, list) else []
    beliefs = knowledge.reconstruct(history, seat, len(hand_sizes) or None)
    if not hand_sizes:
        hand_sizes = [0] * len(beliefs.seats)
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
    reported_pending = observation.get("pending_penalty")
    pending = (
        reported_pending
        if isinstance(reported_pending, int) and reported_pending >= 0
        else knowledge.pending_penalty(history)
    )
    return _TableContext(
        seat=seat,
        direction=observation.get("direction", 1),
        finished=set(observation.get("finished_order") or []),
        hand_sizes=hand_sizes,
        hand_faces=hand_faces,
        beliefs=beliefs,
        pool=pool,
        phase=observation.get("phase") or "TURN",
        drawn_ref=observation.get("drawn_card_ref"),
        pending_penalty=pending,
    )


def _wild_cost(kind: str, hand_size: int) -> float:
    """Cost of spending a flexible Wild, scaled by our hand size.

    With 5+ cards flexibility is worth the full price; with 3 or fewer we
    dump fast (placement points reward surviving over hoarding), and 4 sits
    halfway. Zero-size dump costs stay slightly positive so an equal plain
    card is still preferred when nothing else differs.
    """
    if kind == WILD:
        base = WILD_COST
    elif kind == WILD_DRAW_FOUR:
        base = WD4_COST
    else:
        return 0.0
    if hand_size <= DUMP_HAND_MAX:
        return base * 0.25
    if hand_size <= 4:
        return base * 0.5
    return base


def _danger_delta(ctx: _TableContext, kind: str, cons: _Consequences,
                  color: str | None, new_top: Face) -> float:
    """Score delta for how a play interacts with live short-hand threats.

    The denial/bury bonus is a weight times the victim's estimated chance of
    finishing in the context we leave (so a history-proven dead card earns
    nothing), and Draw Two / WD4 adds the value of the cards they force
    separately. Reverse earns nothing when the denied seat still moves next
    (the two-player case); handing the upcoming move to a live threat is
    penalised, scaled the same way.
    """
    delta = 0.0
    decision_seat = cons.decision_seat or cons.next_to_move
    if kind in (DRAW_TWO, WILD_DRAW_FOUR):
        added = 2 if kind == DRAW_TWO else 4
        forced = ctx.pending_penalty + added if ctx.pending_penalty else added
        delta += PENALTY_PER_CARD * forced
        if cons.penalized is not None:
            delta += DANGER_PENALTY * ctx.finish_risk(
                cons.penalized, color, new_top)
    elif kind == SKIP:
        if cons.denied is not None:
            delta += DANGER_SKIP * ctx.finish_risk(cons.denied, color, new_top)
    elif kind == REVERSE and cons.denied != cons.next_to_move:
        # A reverse only denies a turn when it does not hand the same seat
        # straight back (in a two-player game it does).
        if cons.denied is not None:
            delta += DANGER_REVERSE * ctx.finish_risk(
                cons.denied, color, new_top)
    if decision_seat != cons.penalized:
        delta -= HAND_TURN_TO_ONE * ctx.finish_risk(
            decision_seat, color, new_top)
    return delta


def _handover_penalty(ctx: _TableContext, color: str | None,
                      top: Face) -> float:
    """Penalty for passing the move to a live threat (no attack)."""
    nxt = next_unfinished(ctx.seat, ctx.direction, ctx.finished, ctx.players)
    return HAND_TURN_TO_ONE * ctx.finish_risk(nxt, color, top)


def _drawn_wild_keep_extra(ctx: _TableContext, action: dict[str, Any],
                           remaining: list[Face]) -> float:
    """Extra keep incentive for a just-drawn lone Wild in a big hand.

    A drawn Wild with no other Wild and 5+ cards is flexibility worth
    keeping; otherwise (small hand, spare Wild, or a normal card) tempo wins
    and the drawn card should be played.
    """
    if ctx.phase != "AFTER_DRAW":
        return 0.0
    if ctx.drawn_ref is None or action.get("card_ref") != ctx.drawn_ref:
        return 0.0
    if len(ctx.hand_faces) < KEEP_WILD_HAND_MIN:
        return 0.0
    if any(face[1] in (WILD, WILD_DRAW_FOUR) for face in remaining):
        return 0.0
    return KEEP_DRAWN_WILD


def _score_play(ctx: _TableContext, action: dict[str, Any]) -> float:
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
    cons = _consequences(ctx, face[1])
    decision_seat = cons.decision_seat or cons.next_to_move
    follow_weight = W_FOLLOW_SETUP if len(ctx.hand_faces) == 2 else W_FOLLOW
    # When the move keeps the turn the context is exactly what we act on
    # next, so small hands get a bounded lookahead; otherwise intervening
    # players can change the top and the single-move count is discounted.
    if decision_seat == ctx.seat and len(remaining) <= LOOKAHEAD_HAND_MAX:
        position = _Position(tuple(remaining), new_top, color,
                             cons.new_direction, ctx.finished, ctx.seat, ctx.players)
        follow = float(_chain_length(position, LOOKAHEAD_DEPTH))
    else:
        follow = float(count_followup(remaining, new_top, color))
        if decision_seat != ctx.seat:
            follow *= FOLLOW_UNPRESERVED
    score = (follow_weight * follow
             + W_BLOCK * ctx.block_from(color, new_top, decision_seat,
                                        cons.new_direction)
             + PLAY_TEMPO)
    if ctx.pending_penalty and face[1] in (DRAW_TWO, WILD_DRAW_FOUR):
        # The organizer has already restricted this action to a valid stack.
        # Prefer continuing the chain over taking the accumulated cards, with
        # WD4 receiving credit for its larger added multiplier.
        added = 2 if face[1] == DRAW_TWO else 4
        score += STACK_CARD_BONUS * (ctx.pending_penalty + added)
    score -= _wild_cost(face[1], len(ctx.hand_faces))
    score += _danger_delta(ctx, face[1], cons, color, new_top)
    if wild:
        score -= _drawn_wild_keep_extra(ctx, action, remaining)
    return score


def _score_choose_color(ctx: _TableContext, color: str | None,
                        obs_top: Face) -> float:
    """Score an initial colour choice by the play it lets us make next.

    The engine keeps the turn after ``choose_color``, so the state we act on
    is exact: value the colour by the best immediate play it enables (a Wild
    continuation may choose the same colour). With no playable card the only
    value left is the pressure the colour still exerts while we draw.
    """
    if color is None:
        return 0.0
    has_color = any(c == color for c, _, _ in ctx.hand_faces)
    best: float | None = None
    for face in _distinct_faces(ctx.hand_faces):
        if not is_playable_face(face, obs_top, color, has_color):
            continue
        action: dict[str, Any] = {
            "type": "play",
            "card": {"color": face[0], "kind": face[1], "value": face[2]},
        }
        if face[1] in (WILD, WILD_DRAW_FOUR):
            action["color"] = color
        score = _score_play(ctx, action)
        if best is None or score > best:
            best = score
    if best is None:
        return W_BLOCK * ctx.block_score(color, obs_top)
    return best


def _score_action(ctx: _TableContext, action: dict[str, Any],
                  obs_top: Face, obs_active: str | None) -> float | None:
    """Score one legal action, or ``None`` for an unknown action type."""
    atype = action.get("type")
    if atype == "draw":
        if ctx.pending_penalty:
            # This is the opt-out from stacking: take the cards and lose the
            # turn. If it is the only legal action, select_action's fast path
            # still chooses it.
            return -(PENALTY_PER_CARD * ctx.pending_penalty + PLAY_TEMPO)
        return 0.0  # only legal option in its phase (fast path above)
    if atype == "keep":
        return (W_FOLLOW * count_followup(ctx.hand_faces, obs_top, obs_active)
                * FOLLOW_UNPRESERVED
                + W_BLOCK * ctx.block_score(obs_active, obs_top)
                - _handover_penalty(ctx, obs_active, obs_top))
    if atype == "choose_color":
        return _score_choose_color(ctx, action.get("color"), obs_top)
    if atype == "play":
        return _score_play(ctx, action)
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

    # 1. Finish immediately when possible.
    if len(ctx.hand_faces) == 1:
        for action in legal:
            if action.get("type") == "play":
                return action["action_id"], None

    # 1b. Guaranteed finish on later turns (opponents never act along a
    # turn-preserving Skip / draw-penalty chain). Small hands only.
    hand_size = len(ctx.hand_faces)
    if 1 < hand_size <= GUARANTEED_CHAIN_MAX:
        for action in legal:
            if action.get("type") != "play":
                continue
            if _action_guarantees_finish(ctx, action, hand_size):
                return action["action_id"], None

    best_id = legal[0]["action_id"]
    best_score = None
    for action in legal:
        score = _score_action(ctx, action, obs_top, obs_active)
        if score is None:
            continue  # unknown type: never select it
        if best_score is None or score > best_score:
            best_score = score
            best_id = action["action_id"]
    return best_id, None
