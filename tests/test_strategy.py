"""Strategy tests: finish, danger response, scoring, ties, robustness."""

import importlib
import sys
import unittest
from pathlib import Path
from typing import Any, cast

_ROOT = Path(__file__).resolve().parent.parent
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

fixtures = importlib.import_module("tests.fixtures")
strategy = importlib.import_module("uno_benchmark.strategy")

HIST_BASIC = fixtures.HIST_BASIC
select_action = strategy.select_action
count_followup = strategy.count_followup

TOP_RED_9: dict[str, Any] = {"color": "red", "kind": "number", "value": 9}
Face = tuple[str | None, str, int | None]
RED_5: Face = ("red", "number", 5)
RED_DRAW_TWO: Face = ("red", "draw_two", None)
RED_SKIP: Face = ("red", "skip", None)
BLUE_1: Face = ("blue", "number", 1)


def turn_obs(hand: list[Face], legal: list[dict[str, Any]],
             **overrides: Any) -> dict[str, Any]:
    """Build a TURN observation with the standard test context."""
    fields: dict[str, Any] = {
        "phase": "TURN", "hand": hand, "legal": legal,
        "history": HIST_BASIC, "active_color": "blue",
        "top": {"color": "blue", "kind": "number", "value": 5},
        "hand_sizes": (len(hand), 8, 7, 7),
    }
    fields.update(overrides)
    return cast(dict[str, Any], fixtures.make_obs(**fields))


class FinishTest(unittest.TestCase):
    """Immediate-finish behaviour."""

    def test_last_card_played_immediately(self) -> None:
        """The last card is always played."""
        obs = turn_obs([RED_5], [fixtures.play_action("a0", "h0", RED_5)])
        aid, state = select_action(obs, None)
        self.assertEqual(aid, "a0")
        self.assertIsNone(state)


class DangerTest(unittest.TestCase):
    """Responses to a one-card next player."""

    def test_draw_two_into_one_card_next(self) -> None:
        """Draw Two is chosen over a plain play into danger."""
        obs = turn_obs(
            [RED_5, RED_DRAW_TWO, BLUE_1],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_DRAW_TWO)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(3, 1, 4, 5))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_skip_beats_canonical_order_when_next_is_dangerous(self) -> None:
        """Skip outranks a plain play when the next seat is dangerous."""
        obs = turn_obs(
            [RED_5, RED_SKIP],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_SKIP)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 1, 4, 5))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_reverse_direction_moves_danger_calculation(self) -> None:
        """Direction -1 from seat 0: the next seat is 3, not 1."""
        obs = turn_obs(
            [RED_5, RED_DRAW_TWO],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_DRAW_TWO)],
            active_color="red", top=dict(TOP_RED_9), direction=-1,
            hand_sizes=(2, 6, 4, 1))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_no_danger_no_penalty_bonus(self) -> None:
        """No danger means the choice is stable across checkpoints."""
        obs = turn_obs(
            [RED_5, RED_DRAW_TWO, BLUE_1],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_DRAW_TWO)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(3, 6, 4, 5))
        first, _ = select_action(obs, None)
        second, _ = select_action(obs, {"any": "checkpoint"})
        self.assertEqual(first, second)
        self.assertIn(first, ("a0", "a1"))


class ScoringTest(unittest.TestCase):
    """Scoring and tie-breaking."""

    def test_tie_breaks_by_supplied_legal_order(self) -> None:
        """Equal scores keep the supplied legal order."""
        hand = [RED_5, RED_5, BLUE_1]
        obs = turn_obs(
            hand,
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_5)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(3, 6, 4, 5))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")

    def test_colour_choice_scoring_beats_list_order(self) -> None:
        """The better colour choice wins over list order."""
        hand: list[Face] = [("red", "number", 1), ("red", "number", 2),
                            ("blue", "number", 3)]
        obs = fixtures.make_obs(
            phase="CHOOSE_INITIAL_COLOR", hand=hand, history=HIST_BASIC[:2],
            active_color=None,
            top={"color": None, "kind": "wild", "value": None},
            hand_sizes=(3, 7, 7, 7),
            legal=[{"action_id": "a0", "type": "choose_color", "color": "blue"},
                   {"action_id": "a1", "type": "choose_color", "color": "red"}])
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_after_draw_answers_legally_and_deterministically(self) -> None:
        """AFTER_DRAW answers are legal and checkpoint-independent."""
        hand: list[Face] = [BLUE_1, (None, "wild", None)]
        obs = fixtures.make_obs(
            phase="AFTER_DRAW", hand=hand, history=HIST_BASIC,
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 8, 7, 7), drawn_ref="h1",
            legal=[{"action_id": "a0", "type": "keep"},
                   fixtures.play_action("a1", "h1", (None, "wild", None),
                                        chosen="red")])
        first, _ = select_action(obs, None)
        second, _ = select_action(obs, {"stale": [1, 2, 3]})
        self.assertIn(first, ("a0", "a1"))
        self.assertEqual(first, second)

    def test_stateless_across_checkpoints(self) -> None:
        """The checkpoint never changes the decision."""
        obs = turn_obs([RED_5, BLUE_1],
                       [fixtures.play_action("a0", "h0", RED_5)],
                       active_color="red", top=dict(TOP_RED_9))
        self.assertEqual(select_action(obs, None)[0],
                         select_action(obs, {"count": 99})[0])


class FollowupTest(unittest.TestCase):
    """Exact follow-up counting."""

    def test_exact_counts_with_wd4_restriction(self) -> None:
        """WD4 counts only when no active-colour card is held."""
        remaining: list[Face] = [("red", "number", 5),
                                 (None, "wild_draw_four", None)]
        # Active red present -> WD4 not playable; only the red 5 follows.
        self.assertEqual(
            count_followup(remaining, ("red", "number", 9), "red"), 1)
        # No red in hand -> WD4 becomes playable.
        self.assertEqual(
            count_followup([("blue", "number", 1),
                            (None, "wild_draw_four", None)],
                           ("red", "number", 9), "red"), 1)


class RobustnessTest(unittest.TestCase):
    """Corrupt input and empty legal-action handling."""

    def test_corrupt_history_still_answers_legally(self) -> None:
        """A corrupt replay still picks a legal action."""
        obs = turn_obs([RED_5], [fixtures.play_action("a0", "h0", RED_5)],
                       active_color="green",  # disagrees with replayed blue
                       top={"color": "green", "kind": "number", "value": 1})
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")

    def test_empty_legal_raises(self) -> None:
        """No legal actions raises rather than guessing."""
        obs = fixtures.make_obs(legal=[])
        with self.assertRaises(RuntimeError):
            select_action(obs, None)


if __name__ == "__main__":
    unittest.main()
