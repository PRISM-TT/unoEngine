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

from uno_benchmark import knowledge
from uno_benchmark import probabilities as prob
from uno_benchmark.cards import (
    DRAW_TWO,
    REVERSE,
    SKIP,
    WILD,
    WILD_DRAW_FOUR,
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


def next_unfinished(seat: int, direction: int, finished: set) -> int:
    seat_now = seat
    for _ in range(4):
        seat_now = (seat_now + direction) % 4
        if seat_now not in finished:
            return seat_now
    return seat


def count_followup(remaining: list, new_top: tuple, new_active) -> int:
    """Exact follow-up plays in our remaining hand (we know our cards)."""
    has_color = any(color == new_active for color, _, _ in remaining)
    return sum(1 for face in remaining
               if is_playable_face(face, new_top, new_active, has_color))


def select_action(observation: dict, agent_state):
    """Return ``(action_id, None)``; always one of the supplied legal actions."""
    legal = observation.get("legal_actions") or []
    if not legal:
        raise RuntimeError("benchmark: no legal actions supplied")
    if len(legal) == 1:
        return legal[0]["action_id"], None

    seat = observation["seat"]
    direction = observation.get("direction", 1)
    finished = set(observation.get("finished_order") or [])
    hand_sizes = list(observation.get("hand_sizes") or [0, 0, 0, 0])
    hand_faces = [face_of(card) for card in observation.get("hand") or []]
    history = observation.get("history") or []

    beliefs = knowledge.reconstruct(history, seat)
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
    pool_total = sum(pool.values())

    def must_draw(opponent: int, color, top: tuple) -> float:
        hand_size = hand_sizes[opponent] if opponent < len(hand_sizes) else 0
        if opponent in finished or hand_size <= 0 or pool_total <= 0:
            return 0.0
        belief = beliefs.seats[opponent]
        constrained = belief.constrained_count(hand_size)
        n_match, n_color, n_wd4 = prob.count_pool_faces(pool, color, top)
        return prob.prob_must_draw(
            hand_size, constrained, pool_total, n_match, n_wd4, n_color,
            belief.matches_context(color, top[1], top[2]))

    def block_score(color, top: tuple) -> float:
        first = next_unfinished(seat, direction, finished)
        second = next_unfinished(first, direction, finished)
        return must_draw(first, color, top) + 0.5 * must_draw(second, color, top)

    next_seat = next_unfinished(seat, direction, finished)
    danger_next = (next_seat not in finished and next_seat < len(hand_sizes)
                   and hand_sizes[next_seat] == 1)

    # 1. Finish immediately when possible.
    if len(hand_faces) == 1:
        for action in legal:
            if action.get("type") == "play":
                return action["action_id"], None

    best_id = legal[0]["action_id"]
    best_score = None
    for action in legal:
        atype = action.get("type")
        if atype == "draw":
            score = 0.0  # only legal option in its phase (fast path above)
        elif atype == "keep":
            score = (W_FOLLOW * count_followup(hand_faces, obs_top, obs_active)
                     + W_BLOCK * block_score(obs_active, obs_top))
        elif atype == "choose_color":
            color = action.get("color")
            score = (W_FOLLOW * count_followup(hand_faces, obs_top, color)
                     + W_BLOCK * block_score(color, obs_top))
        elif atype == "play":
            face = face_of(action.get("card") or {})
            color = action.get("color") if face[1] in (WILD, WILD_DRAW_FOUR) else face[0]
            new_top = (None, face[1], None) if face[1] in (WILD, WILD_DRAW_FOUR) else face
            remaining = list(hand_faces)
            try:
                remaining.remove(face)
            except ValueError:
                pass
            score = (W_FOLLOW * count_followup(remaining, new_top, color)
                     + W_BLOCK * block_score(color, new_top)
                     + PLAY_TEMPO)
            if face[1] == WILD:
                score -= WILD_COST
            elif face[1] == WILD_DRAW_FOUR:
                score -= WD4_COST
            if danger_next:
                if face[1] in (DRAW_TWO, WILD_DRAW_FOUR):
                    score += DANGER_PENALTY
                elif face[1] == SKIP:
                    score += DANGER_SKIP
                elif face[1] == REVERSE:
                    score += DANGER_REVERSE
        else:
            continue  # unknown type: never select it
        if best_score is None or score > best_score:
            best_score = score
            best_id = action["action_id"]
    return best_id, None
