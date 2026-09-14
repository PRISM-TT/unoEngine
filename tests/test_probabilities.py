"""Probability tests: hypergeometric edges and WD4 colour gating."""

import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from uno_benchmark import probabilities as prob  # noqa: E402


class HypergeomTest(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(prob.prob_none(108, 10, 0), 1.0)
        self.assertEqual(prob.prob_none(108, 0, 5), 1.0)
        self.assertEqual(prob.prob_none(0, 0, 1), 1.0)  # vacuous: no successes
        self.assertEqual(prob.prob_none(10, 9, 2), 0.0)  # must hit
        self.assertEqual(prob.prob_none(5, 5, 6), 0.0)  # over-draw: must hit

    def test_known_value(self):
        # C(4,2)/C(6,2) = 6/15
        self.assertAlmostEqual(prob.prob_none(6, 2, 2), 0.4)

    def test_monotone_in_hand_size(self):
        last = 1.0
        for hand in range(1, 10):
            value = prob.prob_none(100, 20, hand)
            self.assertLessEqual(value, last)
            last = value


class PoolCountTest(unittest.TestCase):
    def test_counts_split_faces(self):
        pool = Counter({
            ("red", "number", 5): 2,
            ("blue", "number", 5): 1,   # value match vs red 5
            ("red", "skip", None): 2,   # colour match
            ("green", "skip", None): 1,  # kind match vs red skip? no (top number)
            (None, "wild", None): 1,
            (None, "wild_draw_four", None): 2,
        })
        n_match, n_color, n_wd4 = prob.count_pool_faces(
            pool, "red", ("red", "number", 5))
        self.assertEqual(n_match, 2 + 1 + 2 + 1)  # colour + value + wild
        self.assertEqual(n_color, 2 + 2)
        self.assertEqual(n_wd4, 2)

    def test_kind_match_counts(self):
        pool = Counter({("green", "skip", None): 2, ("red", "skip", None): 1,
                        ("red", "number", 3): 1})
        n_match, _, _ = prob.count_pool_faces(pool, "red", ("blue", "skip", None))
        self.assertEqual(n_match, 2 + 1 + 1)  # kind x2 + colour


class CanPlayTest(unittest.TestCase):
    def test_fully_constrained_matching_context_cannot_play(self):
        self.assertEqual(prob.prob_can_play(5, 5, 90, 20, 4, 15, True), 0.0)

    def test_empty_hand_cannot_play(self):
        self.assertEqual(prob.prob_can_play(0, 0, 90, 20, 4, 15, False), 0.0)

    def test_unconstrained_matches_hypergeometric(self):
        expected = 1.0 - prob.prob_none(90, 20, 5)
        # WD4 term needs colour absence; with every pool card coloured red,
        # p_no_color is 0 and the WD4 term vanishes.
        got = prob.prob_can_play(5, 0, 90, 20, 0, 90, False)
        self.assertAlmostEqual(got, expected)

    def test_wd4_gated_on_colour_absence(self):
        # Pool: only WD4s and red cards, active red. A 7-card hand must hold a
        # red card... unless the pool is tiny; use a pool where colour absence
        # is impossible: every non-WD4 card is red and hand covers them all.
        pool_total, n_wd4, n_color = 10, 4, 6
        # Hand of 7 from 10 with 6 reds: P(no red) = C(4,7)/C(10,7) = 0.
        self.assertEqual(prob.prob_none(pool_total, n_color, 7), 0.0)
        got = prob.prob_can_play(7, 0, pool_total, 0, n_wd4, n_color, False)
        self.assertEqual(got, 0.0)  # WD4s present but never legal
        # With no red cards at all, the same WD4s are fully live.
        live = prob.prob_can_play(2, 0, 4, 0, 4, 0, False)
        self.assertAlmostEqual(live, 1.0 - prob.prob_none(4, 4, 2))

    def test_constraint_reduces_estimated_ability(self):
        free = prob.prob_can_play(5, 0, 90, 20, 4, 15, True)
        constrained = prob.prob_can_play(5, 3, 90, 20, 4, 15, True)
        self.assertLess(constrained, free)


if __name__ == "__main__":
    unittest.main()
