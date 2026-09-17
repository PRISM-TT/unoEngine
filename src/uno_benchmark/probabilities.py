"""Finite-population opponent estimates (standard library only).

Each opponent hand is modelled as a sample without replacement from the
unknown pool (``knowledge.unknown_counter``). Absence constraints split the
hand into ``constrained`` cards (covered by a matching normal-draw absence)
and free cards (later acquisitions plus anything unproven).

Approximations (documented, deterministic):

- Free cards are a uniform random sample from the unknown pool. Opponent
  hands are not exactly uniform samples (past plays were choices, not
  draws), but conditional on the public counts this is the neutral prior,
  and the absence constraints carry the actual information.
- A matching-context constraint makes its covered cards certainly
  unplayable, so only free cards can play. The covered cards are still real
  cards drawn from the unknown pool, so the free sample is conditioned on
  them already being allocated: it is drawn from the pool with the covered
  cards removed (card conservation), not from the full pool.
- The free sample in the stale-constraint branch is conditioned the same
  way: after the covered sample is allocated from the restricted pool, the
  free cards are drawn from the full pool minus those covered cards.
- A changed active colour or top retires only the match: covered cards still
  hold no old-colour card, no old kind/value match, and no Wild, so they are
  modelled as a second uniform sample from the unknown pool minus those
  excluded faces, independent of the free sample. This independence is the
  added approximation (the two samples partition one hand); the exclusion
  itself is exact given the constraint.
- Wild Draw Four legality is exact, not gated by an independence
  assumption: every active-colour card is itself playable, so "no match"
  already implies "no active-colour card" -- exactly when a WD4 is legal.
  The complement of "can play" is therefore one hypergeometric term: the
  free sample holds neither a match face nor a WD4.
"""

from __future__ import annotations

from collections import Counter
from math import comb

from uno_benchmark.cards import COLOURED_ACTIONS, NUMBER, WILD, WILD_DRAW_FOUR, Face


def prob_none(population: int, successes: int, draws: int) -> float:
    """P(draw no success) sampling ``draws`` without replacement."""
    if draws <= 0:
        return 1.0
    if successes <= 0:
        return 1.0
    if population <= 0 or draws > population:
        return 0.0
    failures = population - successes
    if failures < 0:
        return 0.0
    if draws > failures:
        return 0.0
    return comb(failures, draws) / comb(population, draws)


def _face_matches(color: str | None, kind: str, value: int | None,
                  active_color: str | None, top: Face) -> bool:
    """Whether a non-wild face matches the current context."""
    if color == active_color:
        return True
    if kind == NUMBER and top[1] == NUMBER and value == top[2]:
        return True
    return kind in COLOURED_ACTIONS and top[1] == kind


def count_pool_faces(pool: Counter[Face], active_color: str | None,
                     top: Face) -> tuple[int, int]:
    """Split the unknown pool for one context.

    Returns ``(n_match, n_wd4)``: faces playable ignoring the WD4
    restriction (colour/number/kind matches plus wilds), and Wild Draw Four
    faces. Active-colour faces need no separate count: each one is itself
    playable, so it is already inside ``n_match``.
    """
    n_match = 0
    n_wd4 = 0
    for (color, kind, value), count in pool.items():
        if kind == WILD_DRAW_FOUR:
            n_wd4 += count
        elif (kind == WILD
              or _face_matches(color, kind, value, active_color, top)):
            n_match += count
    return n_match, n_wd4


def count_restricted_faces(pool: Counter[Face],
                           constraint: tuple[str | None, str | None,
                                             int | None],
                           active_color: str | None,
                           top: Face) -> tuple[int, int]:
    """Split the unknown pool for covered cards under a stale constraint.

    A normal draw on ``constraint`` (colour, kind, value) proved the covered
    cards hold no card of the old colour, no old kind/value match of any
    colour, and no Wild or Wild Draw Four -- facts that survive a context
    change. Returns ``(restricted_total, n_restricted_plays)``: unknown
    cards outside all excluded faces, and among them the faces playable in
    the current context (colour/number/kind matches; never Wilds, which the
    covered cards provably lack).
    """
    old_color, old_kind, old_value = constraint
    restricted_total = 0
    n_plays = 0
    for (color, kind, value), count in pool.items():
        if kind == WILD or kind == WILD_DRAW_FOUR:
            continue
        if color == old_color:
            continue
        if (old_kind == NUMBER and kind == NUMBER and value == old_value):
            continue
        if old_kind in COLOURED_ACTIONS and kind == old_kind:
            continue
        restricted_total += count
        if _face_matches(color, kind, value, active_color, top):
            n_plays += count
    return restricted_total, n_plays


def prob_can_play(hand_size: int, constrained: int, pool_total: int,
                  pool_counts: tuple[int, int],
                  context_matches: bool,
                  restricted: tuple[int, int] | None = None) -> float:
    """P(seat holds a legal play for the given context).

    ``pool_counts`` is the ``(n_match, n_wd4)`` split from
    :func:`count_pool_faces`. With a stale constraint, ``restricted`` is the
    :func:`count_restricted_faces` split for the covered cards.
    """
    n_match, n_wd4 = pool_counts
    if hand_size <= 0 or pool_total <= 0:
        return 0.0
    hand_size = min(hand_size, pool_total)
    if context_matches or restricted is None:
        # Covered cards hold no match face and no WD4, so only free cards
        # can play. They are real cards, so condition the free sample on the
        # covered cards already being allocated: draw it from the pool with
        # the covered cards removed.
        covered = max(0, min(constrained, hand_size))
        free = hand_size - covered
        return 1.0 - prob_none(pool_total - covered, n_match + n_wd4, free)
    restricted_total, n_restricted_plays = restricted
    covered = min(constrained, hand_size, restricted_total)
    free = hand_size - covered
    return 1.0 - (prob_none(restricted_total, n_restricted_plays, covered)
                  * prob_none(pool_total - covered, n_match + n_wd4, free))


def prob_must_draw(hand_size: int, constrained: int, pool_total: int,
                   pool_counts: tuple[int, int],
                   context_matches: bool,
                   restricted: tuple[int, int] | None = None) -> float:
    """P(seat has no legal play) = complement of :func:`prob_can_play`."""
    return 1.0 - prob_can_play(
        hand_size, constrained, pool_total, pool_counts, context_matches,
        restricted)
