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
  unplayable, so only free cards can play. A changed active colour or top
  retires the constraint (``context_matches=False``): cross-context
  information (e.g. proven wild absence) is ignored, which mildly
  overestimates opponents and plays safe.
- Wild Draw Four legality needs the holder to lack the active colour. The
  WD4 contribution is gated on exactly that: P(hand holds no active-colour
  card), computed hypergeometrically (constrained cards are known
  colour-free when the context matches).
"""

from __future__ import annotations

from collections import Counter
from math import comb

from uno_benchmark.cards import COLOURED_ACTIONS, NUMBER, WILD, WILD_DRAW_FOUR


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


def count_pool_faces(pool: Counter, active_color, top: tuple) -> tuple[int, int, int]:
    """Split the unknown pool for one context.

    Returns ``(n_match, n_color, n_wd4)``: faces playable ignoring the WD4
    restriction (colour/number/kind matches plus wilds), faces carrying the
    active colour, and Wild Draw Four faces.
    """
    n_match = 0
    n_color = 0
    n_wd4 = 0
    top_kind, top_value = top[1], top[2]
    for (color, kind, value), count in pool.items():
        if kind == WILD_DRAW_FOUR:
            n_wd4 += count
            continue
        if kind == WILD:
            n_match += count
            continue
        if color == active_color:
            n_color += count
            n_match += count
        elif kind == NUMBER and top_kind == NUMBER and value == top_value:
            n_match += count
        elif kind in COLOURED_ACTIONS and top_kind == kind:
            n_match += count
    return n_match, n_color, n_wd4


def prob_can_play(hand_size: int, constrained: int, pool_total: int,
                  n_match: int, n_wd4: int, n_color: int,
                  context_matches: bool) -> float:
    """P(seat holds a legal play for the given context)."""
    if hand_size <= 0 or pool_total <= 0:
        return 0.0
    hand_size = min(hand_size, pool_total)
    if context_matches:
        free = max(0, min(hand_size, hand_size - constrained))
        color_draws = free  # constrained cards are known colour-free
    else:
        free = hand_size
        color_draws = hand_size
    free = min(free, pool_total)
    p_no_match = prob_none(pool_total, n_match, free)
    p_has_match = 1.0 - p_no_match
    # Second chance: no ordinary match, but a WD4 that is actually legal,
    # i.e. the hand additionally holds no active-colour card.
    p_wd4_present = 1.0 - prob_none(pool_total, n_wd4, free)
    p_no_color = prob_none(pool_total, n_color, min(color_draws, pool_total))
    total = p_has_match + p_no_match * p_wd4_present * p_no_color
    return max(0.0, min(1.0, total))


def prob_must_draw(*args, **kwargs) -> float:
    """P(seat has no legal play) = complement of :func:`prob_can_play`."""
    return 1.0 - prob_can_play(*args, **kwargs)
