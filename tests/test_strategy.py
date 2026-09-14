"""Strategy tests: finish, danger response, scoring, ties, robustness."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures  # noqa: E402  (imported for path parity when run directly)
from fixtures import HIST_BASIC, make_obs, play_action  # noqa: E402
from uno_benchmark.strategy import count_followup, select_action  # noqa: E402

TOP_RED_9 = {"color": "red", "kind": "number", "value": 9}
RED_5 = ("red", "number", 5)
RED_DRAW_TWO = ("red", "draw_two", None)
RED_SKIP = ("red", "skip", None)
BLUE_1 = ("blue", "number", 1)


def turn_obs(hand, legal, **kw):
    params = dict(phase="TURN", hand=hand, legal=legal, history=HIST_BASIC,
                  active_color="blue",
                  top={"color": "blue", "kind": "number", "value": 5},
                  hand_sizes=(len(hand), 8, 7, 7))
    params.update(kw)
    return make_obs(**params)


class FinishTest(unittest.TestCase):
    def test_last_card_played_immediately(self):
        obs = turn_obs([RED_5], [play_action("a0", "h0", *RED_5)])
        aid, state = select_action(obs, None)
        self.assertEqual(aid, "a0")
        self.assertIsNone(state)


class DangerTest(unittest.TestCase):
    def test_draw_two_into_one_card_next(self):
        obs = turn_obs(
            [RED_5, RED_DRAW_TWO, BLUE_1],
            [play_action("a0", "h0", *RED_5),
             play_action("a1", "h1", *RED_DRAW_TWO)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(3, 1, 4, 5))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_skip_beats_canonical_order_when_next_is_dangerous(self):
        obs = turn_obs(
            [RED_5, RED_SKIP],
            [play_action("a0", "h0", *RED_5),
             play_action("a1", "h1", *RED_SKIP)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 1, 4, 5))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_reverse_direction_moves_danger_calculation(self):
        # Direction -1 from seat 0: the next seat is 3, not 1.
        obs = turn_obs(
            [RED_5, RED_DRAW_TWO],
            [play_action("a0", "h0", *RED_5),
             play_action("a1", "h1", *RED_DRAW_TWO)],
            active_color="red", top=dict(TOP_RED_9), direction=-1,
            hand_sizes=(2, 6, 4, 1))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_no_danger_no_penalty_bonus(self):
        obs = turn_obs(
            [RED_5, RED_DRAW_TWO, BLUE_1],
            [play_action("a0", "h0", *RED_5),
             play_action("a1", "h1", *RED_DRAW_TWO)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(3, 6, 4, 5))
        first, _ = select_action(obs, None)
        second, _ = select_action(obs, {"any": "checkpoint"})
        self.assertEqual(first, second)
        self.assertIn(first, ("a0", "a1"))


class ScoringTest(unittest.TestCase):
    def test_tie_breaks_by_supplied_legal_order(self):
        hand = [RED_5, RED_5, BLUE_1]
        obs = turn_obs(
            hand,
            [play_action("a0", "h0", *RED_5),
             play_action("a1", "h1", *RED_5)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(3, 6, 4, 5))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")

    def test_colour_choice_scoring_beats_list_order(self):
        hand = [("red", "number", 1), ("red", "number", 2), ("blue", "number", 3)]
        obs = make_obs(
            phase="CHOOSE_INITIAL_COLOR", hand=hand, history=HIST_BASIC[:2],
            active_color=None,
            top={"color": None, "kind": "wild", "value": None},
            hand_sizes=(3, 7, 7, 7),
            legal=[{"action_id": "a0", "type": "choose_color", "color": "blue"},
                   {"action_id": "a1", "type": "choose_color", "color": "red"}])
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_after_draw_answers_legally_and_deterministically(self):
        hand = [BLUE_1, (None, "wild", None)]
        obs = make_obs(
            phase="AFTER_DRAW", hand=hand, history=HIST_BASIC,
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 8, 7, 7), drawn_ref="h1",
            legal=[{"action_id": "a0", "type": "keep"},
                   play_action("a1", "h1", None, "wild", None, chosen="red")])
        first, _ = select_action(obs, None)
        second, _ = select_action(obs, {"stale": [1, 2, 3]})
        self.assertIn(first, ("a0", "a1"))
        self.assertEqual(first, second)

    def test_stateless_across_checkpoints(self):
        obs = turn_obs([RED_5, BLUE_1],
                       [play_action("a0", "h0", *RED_5)],
                       active_color="red", top=dict(TOP_RED_9))
        self.assertEqual(select_action(obs, None)[0],
                         select_action(obs, {"count": 99})[0])


class FollowupTest(unittest.TestCase):
    def test_exact_counts_with_wd4_restriction(self):
        remaining = [("red", "number", 5), (None, "wild_draw_four", None)]
        # Active red present -> WD4 not playable; only the red 5 follows.
        self.assertEqual(
            count_followup(remaining, ("red", "number", 9), "red"), 1)
        # No red in hand -> WD4 becomes playable.
        self.assertEqual(
            count_followup([("blue", "number", 1), (None, "wild_draw_four", None)],
                           ("red", "number", 9), "red"), 1)


class RobustnessTest(unittest.TestCase):
    def test_corrupt_history_still_answers_legally(self):
        obs = turn_obs([RED_5], [play_action("a0", "h0", *RED_5)],
                       active_color="green",  # disagrees with replayed blue
                       top={"color": "green", "kind": "number", "value": 1})
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")

    def test_empty_legal_raises(self):
        obs = make_obs(legal=[])
        with self.assertRaises(RuntimeError):
            select_action(obs, None)


if __name__ == "__main__":
    unittest.main()
