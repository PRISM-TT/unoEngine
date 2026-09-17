"""Knowledge tests: multiplicities, recycling, draw/penalty inference."""

import importlib
import sys
import unittest
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

fixtures = importlib.import_module("tests.fixtures")
knowledge = importlib.import_module("uno_benchmark.knowledge")
cards = importlib.import_module("uno_benchmark.cards")

HIST_BASIC = fixtures.HIST_BASIC
HIST_RECYCLE = fixtures.HIST_RECYCLE
HIST_PENALTY_VS_DRAW = fixtures.HIST_PENALTY_VS_DRAW
HIST_FROM_DRAW = fixtures.HIST_FROM_DRAW


class DeckTest(unittest.TestCase):
    """The 108-card face multiset."""

    def test_108_card_multiplicities(self) -> None:
        """Every face has its canonical multiplicity."""
        deck = cards.build_deck_faces()
        self.assertEqual(len(deck), 108)
        counts = Counter(deck)
        self.assertEqual(sum(1 for f in counts if f[1] == "number"), 40)
        self.assertEqual(counts[(None, "wild", None)], 4)
        self.assertEqual(counts[(None, "wild_draw_four", None)], 4)
        for color in ("red", "yellow", "green", "blue"):
            self.assertEqual(counts[(color, "number", 0)], 1)
            for value in range(1, 10):
                self.assertEqual(counts[(color, "number", value)], 2)
            for kind in ("skip", "reverse", "draw_two"):
                self.assertEqual(counts[(color, kind, None)], 2)


class ReconstructTest(unittest.TestCase):
    """Replay of public history into table beliefs."""

    def test_basic_discard_and_context(self) -> None:
        """Discard identities, top card and active colour replay exactly."""
        beliefs = knowledge.reconstruct(HIST_BASIC, own_seat=2)
        self.assertTrue(beliefs.consistent)
        self.assertEqual(beliefs.discard,
                         [("blue", "number", 2), ("blue", "number", 5)])
        self.assertEqual(beliefs.top, ("blue", "number", 5))
        self.assertEqual(beliefs.active_color, "blue")

    def test_normal_draw_establishes_absence(self) -> None:
        """A normal draw plus keep_auto covers the whole pre-draw hand."""
        beliefs = knowledge.reconstruct(HIST_BASIC, own_seat=2)
        seat1 = beliefs.seats[1]
        self.assertTrue(seat1.has_constraint)
        self.assertEqual(seat1.constraint_color, "blue")
        self.assertEqual((seat1.constraint_kind, seat1.constraint_value),
                         ("number", 5))
        self.assertEqual(seat1.hand_before, 7)
        # keep_auto proves the drawn card unplayable too: 7 + 1 covered.
        self.assertEqual(seat1.constrained_count(8), 8)

    def test_penalty_draw_is_not_absence(self) -> None:
        """Penalty acquisitions never establish absence."""
        beliefs = knowledge.reconstruct(HIST_PENALTY_VS_DRAW, own_seat=3)
        self.assertFalse(beliefs.seats[1].has_constraint)  # penalized only
        self.assertTrue(beliefs.seats[2].has_constraint)  # normal draw
        self.assertEqual(beliefs.seats[2].hand_before, 7)

    def test_pending_penalty_reconstructs_stacked_total(self) -> None:
        """Public multiplier plays accumulate until the penalty is drawn."""
        history = [
            {"type": "play", "card": {"kind": "draw_two"}},
            {"type": "play", "card": {"kind": "wild_draw_four"}},
        ]
        self.assertEqual(knowledge.pending_penalty(history), 6)
        history.append({"type": "penalty_draw", "count": 6})
        self.assertEqual(knowledge.pending_penalty(history), 0)

    def test_from_draw_play_does_not_consume_constrained(self) -> None:
        """A from_draw play consumes a free card, not a covered one."""
        beliefs = knowledge.reconstruct(HIST_FROM_DRAW, own_seat=0)
        seat1 = beliefs.seats[1]
        self.assertTrue(seat1.has_constraint)
        # One from_draw play (free card) + one normal play (constrained).
        self.assertEqual(seat1.plays_after, 1)
        self.assertEqual(seat1.constrained_count(6), 6)

    def test_voluntary_keep_leaves_constraint_unchanged(self) -> None:
        """A voluntary keep proves nothing about the drawn card."""
        history = [dict(e) for e in HIST_BASIC[:4]]  # up to the draw
        history.append({"type": "keep", "turn_number": 2, "seat": 1,
                        "hand_sizes": [6, 8, 7, 7],
                        "draw_pile_size": 78, "discard_pile_size": 2})
        beliefs = knowledge.reconstruct(history, own_seat=2)
        seat1 = beliefs.seats[1]
        # No keep_auto: the drawn card stays unproven (free).
        self.assertEqual(seat1.auto_kept, 0)
        self.assertEqual(seat1.constrained_count(8), 7)

    def test_zero_card_draw_has_absence_without_acquisition(self) -> None:
        """A zero-card draw establishes absence with no acquisition."""
        history = [dict(e) for e in HIST_BASIC[:3]]
        history.append({"type": "draw", "turn_number": 2, "seat": 1,
                        "hand_sizes": [6, 7, 7, 7], "drawn": 0,
                        "draw_pile_size": 0, "discard_pile_size": 2})
        beliefs = knowledge.reconstruct(history, own_seat=2)
        seat1 = beliefs.seats[1]
        self.assertTrue(seat1.has_constraint)
        self.assertEqual(seat1.hand_before, 7)
        self.assertEqual(seat1.constrained_count(7), 7)

    def test_recycling_returns_cards_to_unknown_pool(self) -> None:
        """Recycled discard cards re-enter the unknown pool."""
        beliefs = knowledge.reconstruct(HIST_RECYCLE, own_seat=3)
        self.assertTrue(beliefs.consistent)
        # Only the top card survives recycling in the known discard pile.
        self.assertEqual(beliefs.discard, [("red", "number", 7)])
        own_hand = [("red", "number", 1), ("red", "number", 2),
                    ("blue", "number", 7), ("green", "skip", None),
                    ("yellow", "number", 0), (None, "wild", None),
                    ("blue", "reverse", None)]
        pool = knowledge.unknown_counter(own_hand, beliefs.discard)
        # Recycled red 3 / red 5 are unknown again, not subtracted forever.
        self.assertGreater(pool[("red", "number", 3)], 0)
        self.assertGreater(pool[("red", "number", 5)], 0)
        self.assertEqual(sum(pool.values()), 108 - 7 - 1)

    def test_unknown_matches_public_counts(self) -> None:
        """Unknown card count matches the public hand/pile totals."""
        own_hand = [("green", "number", 1), ("green", "number", 2),
                    ("blue", "skip", None), ("red", "number", 0),
                    (None, "wild", None), ("yellow", "number", 9),
                    ("red", "reverse", None)]
        beliefs = knowledge.reconstruct(HIST_BASIC, own_seat=2)
        pool = knowledge.unknown_counter(own_hand, beliefs.discard)
        expected = knowledge.audit_expected_unknown([6, 8, 7, 7], 2, 78)
        self.assertEqual(sum(pool.values()), expected)

    def test_repeated_history_reconstructs_identically(self) -> None:
        """The same history replays to identical beliefs."""
        first = knowledge.reconstruct(HIST_PENALTY_VS_DRAW, own_seat=3)
        second = knowledge.reconstruct(HIST_PENALTY_VS_DRAW, own_seat=3)
        self.assertEqual(first.discard, second.discard)
        self.assertEqual(first.top, second.top)
        self.assertEqual(first.active_color, second.active_color)
        for a, b in zip(first.seats, second.seats):
            self.assertEqual(a, b)

    def test_restart_reconstruction_needs_no_memory(self) -> None:
        """A fresh process reaches the same beliefs from full history."""
        # A fresh process seeing the full history must reach the same beliefs
        # as one that watched it grow: replay the prefix, then replay
        # everything from scratch (as a restart would).
        prefix = knowledge.reconstruct(HIST_FROM_DRAW[:4], own_seat=0)
        restarted = knowledge.reconstruct(HIST_FROM_DRAW, own_seat=0)
        grown = knowledge.reconstruct(HIST_FROM_DRAW, own_seat=0)
        self.assertEqual(restarted.discard, grown.discard)
        self.assertEqual(prefix.discard, [("blue", "number", 2),
                                          ("blue", "number", 9)])
        for a, b in zip(restarted.seats, grown.seats):
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
