"""Probability tests: hypergeometric edges and WD4 colour gating."""

import importlib
import sys
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

prob = importlib.import_module("uno_benchmark.probabilities")
cards = importlib.import_module("uno_benchmark.cards")


class HypergeomTest(unittest.TestCase):
    """Hypergeometric edge cases."""

    def test_edges(self) -> None:
        """Vacuous and must-hit cases return 1.0 / 0.0."""
        self.assertEqual(prob.prob_none(108, 10, 0), 1.0)
        self.assertEqual(prob.prob_none(108, 0, 5), 1.0)
        self.assertEqual(prob.prob_none(0, 0, 1), 1.0)  # vacuous: no successes
        self.assertEqual(prob.prob_none(10, 9, 2), 0.0)  # must hit
        self.assertEqual(prob.prob_none(5, 5, 6), 0.0)  # over-draw: must hit

    def test_known_value(self) -> None:
        """C(4,2)/C(6,2) = 6/15."""
        self.assertAlmostEqual(prob.prob_none(6, 2, 2), 0.4)

    def test_monotone_in_hand_size(self) -> None:
        """Drawing more cards never raises P(no success)."""
        last = 1.0
        for hand in range(1, 10):
            value = prob.prob_none(100, 20, hand)
            self.assertLessEqual(value, last)
            last = value


class PoolCountTest(unittest.TestCase):
    """Pool splitting into match faces and Wild Draw Fours."""

    def test_counts_split_faces(self) -> None:
        """Colour, value and wild matches all count; WD4 splits out."""
        pool = Counter({
            ("red", "number", 5): 2,
            ("blue", "number", 5): 1,   # value match vs red 5
            ("red", "skip", None): 2,   # colour match
            ("green", "skip", None): 1,  # no match vs red number top
            (None, "wild", None): 1,
            (None, "wild_draw_four", None): 2,
        })
        n_match, n_wd4 = prob.count_pool_faces(pool, "red",
                                               ("red", "number", 5))
        self.assertEqual(n_match, 2 + 1 + 2 + 1)  # colour + value + wild
        self.assertEqual(n_wd4, 2)

    def test_kind_match_counts(self) -> None:
        """A top-card kind match counts as playable."""
        pool = Counter({("green", "skip", None): 2, ("red", "skip", None): 1,
                        ("red", "number", 3): 1})
        n_match, n_wd4 = prob.count_pool_faces(pool, "red",
                                               ("blue", "skip", None))
        self.assertEqual(n_match, 2 + 1 + 1)  # kind x2 + colour
        self.assertEqual(n_wd4, 0)


def brute_prob_can_play(faces: list[Any], hand_size: int,
                        active_color: str | None, top: Any) -> float:
    """Exact P by enumerating every subset with true card legality."""
    total = hits = 0
    for combo in combinations(range(len(faces)), hand_size):
        total += 1
        hand = [faces[i] for i in combo]
        has_color = any(color == active_color for color, _, _ in hand)
        if any(cards.is_playable_face(face, top, active_color, has_color)
               for face in hand):
            hits += 1
    return hits / total


class CanPlayTest(unittest.TestCase):
    """Estimated P(can play) versus known exact cases."""

    def test_fully_constrained_matching_context_cannot_play(self) -> None:
        """All cards covered by a matching constraint -> no play."""
        self.assertEqual(prob.prob_can_play(5, 5, 90, (20, 4), True), 0.0)

    def test_empty_hand_cannot_play(self) -> None:
        """An empty hand can never play."""
        self.assertEqual(prob.prob_can_play(0, 0, 90, (20, 4), False), 0.0)

    def test_unconstrained_matches_hypergeometric(self) -> None:
        """With no constraint the estimate equals the hypergeometric value."""
        expected = 1.0 - prob.prob_none(90, 20, 5)
        got = prob.prob_can_play(5, 0, 90, (20, 0), False)
        self.assertAlmostEqual(got, expected)

    def test_wd4_or_colour_single_card_hand_always_plays(self) -> None:
        """Regression: one-card hand from one colour card and one WD4."""
        pool = Counter({("red", "number", 5): 1,
                        (None, "wild_draw_four", None): 1})
        counts = prob.count_pool_faces(pool, "red", ("red", "number", 9))
        self.assertEqual(prob.prob_can_play(1, 0, 2, counts, False), 1.0)

    def test_colour_cards_count_as_themselves_not_just_wd4_gates(self) -> None:
        """Seven cards from four WD4s and six reds must include a play."""
        self.assertEqual(prob.prob_can_play(7, 0, 10, (6, 4), False), 1.0)

    def test_dead_pool_never_plays(self) -> None:
        """A pool with no match faces yields P = 0."""
        pool = Counter({("blue", "number", 1): 2})
        counts = prob.count_pool_faces(pool, "red", ("red", "number", 5))
        self.assertEqual(counts, (0, 0))
        self.assertEqual(prob.prob_can_play(1, 0, 2, (0, 0), False), 0.0)

    def test_matches_brute_force_enumeration(self) -> None:
        """Small pools match exact subset enumeration."""
        cases: list[tuple[list[Any], int, str, Any]] = [
            ([("red", "number", 5), ("blue", "number", 1),
              (None, "wild_draw_four", None)], 1, "red", ("red", "number", 9)),
            ([("red", "number", 5), ("blue", "number", 1),
              (None, "wild_draw_four", None)], 2, "red", ("red", "number", 9)),
            ([("green", "skip", None), ("green", "skip", None),
              ("red", "number", 3), (None, "wild", None),
              (None, "wild_draw_four", None)], 2, "red", ("blue", "skip", None)),
            ([("blue", "number", 1), ("blue", "number", 2),
              ("yellow", "reverse", None)], 2, "red", ("red", "number", 5)),
        ]
        for faces, hand_size, active, top in cases:
            pool = Counter(faces)
            counts = prob.count_pool_faces(pool, active, top)
            got = prob.prob_can_play(hand_size, 0, len(faces), counts, False)
            expected = brute_prob_can_play(faces, hand_size, active, top)
            self.assertAlmostEqual(got, expected, places=9,
                                   msg=f"{faces} h={hand_size}")

    def test_constraint_reduces_estimated_ability(self) -> None:
        """Covering cards with a constraint lowers P(can play)."""
        free = prob.prob_can_play(5, 0, 90, (20, 4), True)
        constrained = prob.prob_can_play(5, 3, 90, (20, 4), True)
        self.assertLess(constrained, free)

    def test_conservation_conditions_free_sample(self) -> None:
        """Conditioning on allocated covered cards gives the exact 1/2.

        A three-card pool holds one match and two non-matches; a two-card
        hand has one covered (non-match) card. Sampling the free card from
        the full pool gives 2/3 must-draw, but the covered card is already
        allocated, so the free card comes from the remaining two cards and
        must-draw is 1/2.
        """
        self.assertAlmostEqual(prob.prob_must_draw(2, 1, 3, (1, 0), True), 0.5)
        # The unconditioned full-pool sample is the old (wrong) 2/3.
        self.assertAlmostEqual(prob.prob_none(3, 1, 1), 2.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
