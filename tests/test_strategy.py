"""Strategy tests: finish, danger response, scoring, ties, robustness."""

import importlib
import sys
import unittest
from pathlib import Path
from typing import Any, ClassVar, cast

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
RED_REVERSE: Face = ("red", "reverse", None)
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


class GuaranteedFinishTest(unittest.TestCase):
    """Turn-preserving chains that force a finish on later turns."""

    TWO_PLAYERS: ClassVar[dict[str, Any]] = {"hand_sizes": (2, 2, 7, 7),
                                             "finished_order": [2, 3]}

    def test_skip_then_reverse_finishes(self) -> None:
        """Skip returns the turn, so the held Reverse guarantees the finish."""
        obs = turn_obs(
            [RED_SKIP, RED_REVERSE],
            [fixtures.play_action("a0", "h0", RED_SKIP),
             fixtures.play_action("a1", "h1", RED_REVERSE)],
            active_color="red", top=dict(TOP_RED_9), **self.TWO_PLAYERS)
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")

    def test_longer_skip_chain_finishes(self) -> None:
        """Two Skips then Reverse is a three-move guaranteed finish."""
        obs = turn_obs(
            [RED_SKIP, RED_SKIP, RED_REVERSE],
            [fixtures.play_action("a0", "h0", RED_SKIP),
             fixtures.play_action("a1", "h1", RED_SKIP),
             fixtures.play_action("a2", "h2", RED_REVERSE)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(3, 2, 7, 7), finished_order=[2, 3])
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")

    def test_no_chain_with_three_seats_live(self) -> None:
        """A Skip does not return the turn when a third seat is unfinished."""
        obs = turn_obs(
            [RED_SKIP, RED_REVERSE],
            [fixtures.play_action("a0", "h0", RED_SKIP),
             fixtures.play_action("a1", "h1", RED_REVERSE)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 2, 2, 7), finished_order=[3])
        ctx = strategy._build_context(obs)
        skip = {"type": "play",
                "card": {"color": "red", "kind": "skip", "value": None}}
        self.assertFalse(strategy._action_guarantees_finish(ctx, skip, 2))


class PlayableDrawTest(unittest.TestCase):
    """A playable coloured draw is spent rather than kept."""

    def test_playable_coloured_draw_is_played(self) -> None:
        """Playing the drawn red 7 beats keeping it as a future option."""
        red_7: Face = ("red", "number", 7)
        obs = fixtures.make_obs(
            phase="AFTER_DRAW", hand=[RED_5, red_7],
            history=HIST_BASIC, active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 8, 7, 7), drawn_ref="h1",
            legal=[{"action_id": "a0", "type": "keep"},
                   fixtures.play_action("a1", "h1", red_7)])
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")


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


class StackingTest(unittest.TestCase):
    """The benchmark recognises and prefers an available penalty stack."""

    def test_stack_beats_accepting_accumulated_penalty(self) -> None:
        """A Draw Two / WD4 response is selected over the penalty draw."""
        pending_history = HIST_BASIC + [
            {"type": "play", "turn_number": 3, "seat": 1,
             "hand_sizes": [6, 7, 7, 7],
             "card": {"color": "blue", "kind": "draw_two", "value": None},
             "active_color": "blue", "pending_penalty": 2,
             "draw_pile_size": 78, "discard_pile_size": 2},
        ]
        obs = fixtures.make_obs(
            phase="TURN",
            hand=[("green", "draw_two", None), (None, "wild_draw_four", None),
                  BLUE_1],
            history=pending_history,
            active_color="blue",
            top={"color": "blue", "kind": "draw_two", "value": None},
            hand_sizes=(3, 7, 7, 7),
            legal=[
                {"action_id": "a0", "type": "draw"},
                fixtures.play_action("a1", "h0", ("green", "draw_two", None)),
                fixtures.play_action("a2", "h1", (None, "wild_draw_four", None),
                                     chosen="yellow"),
            ])
        aid, _ = select_action(obs, None)
        self.assertIn(aid, ("a1", "a2"))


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


class ConsequencesTest(unittest.TestCase):
    """Engine turn-order effects per played kind."""

    def _ctx(self, **overrides: Any) -> Any:
        obs = turn_obs([RED_5], [fixtures.play_action("a0", "h0", RED_5)],
                       **overrides)
        return strategy._build_context(obs)

    def test_reverse_denies_old_next_moves_new_next(self) -> None:
        """Reverse denies seat 1 and moves seat 3 (seat 0, dir +1)."""
        cons = strategy._consequences(self._ctx(), "reverse")
        self.assertEqual((cons.denied, cons.next_to_move,
                          cons.new_direction, cons.penalized), (1, 3, -1, None))

    def test_skip_denies_next_moves_seat_after(self) -> None:
        """Skip denies seat 1; seat 2 moves next."""
        cons = strategy._consequences(self._ctx(), "skip")
        self.assertEqual((cons.denied, cons.next_to_move,
                          cons.new_direction, cons.penalized), (1, 2, 1, None))

    def test_draw_two_buries_recipient(self) -> None:
        """Draw Two penalises seat 1; seat 2 moves next."""
        cons = strategy._consequences(self._ctx(), "draw_two")
        self.assertEqual((cons.penalized, cons.next_to_move), (1, 2))

    def test_skip_skips_finished_seats(self) -> None:
        """A finished seat 1 means Skip denies seat 2."""
        cons = strategy._consequences(
            self._ctx(finished_order=[1]), "skip")
        self.assertEqual((cons.denied, cons.next_to_move), (2, 3))


class LandingTest(unittest.TestCase):
    """Attacks count only when they land on the one-card seat."""

    def test_skip_handing_win_to_second_seat_avoided(self) -> None:
        """Skipping into a one-card seat 2 loses to a plain play."""
        obs = turn_obs(
            [RED_5, RED_SKIP],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_SKIP)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 6, 1, 6))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")

    def test_reverse_denying_one_card_next_wins(self) -> None:
        """Reversing away from a one-card seat 1 beats handing it the turn."""
        obs = turn_obs(
            [RED_5, RED_REVERSE],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_REVERSE)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 1, 6, 6))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")

    def test_reverse_handing_win_to_far_seat_avoided(self) -> None:
        """Reversing into a one-card seat 3 loses to a plain play."""
        obs = turn_obs(
            [RED_5, RED_REVERSE],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_REVERSE)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 6, 6, 1))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")


class WildCostTest(unittest.TestCase):
    """Hand-size-scaled Wild costs."""

    def test_tiers(self) -> None:
        """Full price at 5+, half at 4, quarter at 3 or fewer."""
        self.assertEqual(strategy._wild_cost("wild", 6), 1.5)
        self.assertEqual(strategy._wild_cost("wild", 5), 1.5)
        self.assertEqual(strategy._wild_cost("wild", 4), 0.75)
        self.assertEqual(strategy._wild_cost("wild", 3), 0.375)
        self.assertEqual(strategy._wild_cost("wild_draw_four", 2), 0.25)
        self.assertEqual(strategy._wild_cost("number", 6), 0.0)


class DrawnWildKeepTest(unittest.TestCase):
    """Drawn lone Wild kept with a big hand, played otherwise."""

    def _ctx(self, hand: list[Face], drawn_ref: str = "h4",
             **overrides: Any) -> Any:
        obs = turn_obs(hand, [], phase="AFTER_DRAW", drawn_ref=drawn_ref,
                       **overrides)
        return strategy._build_context(obs)

    def test_keep_extra_only_for_lone_drawn_wild_big_hand(self) -> None:
        """Bonus fires for the drawn Wild; not for spares or small hands."""
        hand: list[Face] = [RED_5, RED_5, RED_5, RED_5,
                            (None, "wild", None)]
        ctx = self._ctx(hand)
        action = fixtures.play_action("a1", "h4", (None, "wild", None),
                                      chosen="red")
        remaining = [RED_5, RED_5, RED_5, RED_5]
        self.assertEqual(
            strategy._drawn_wild_keep_extra(ctx, action, remaining), 1.0)
        # Spare Wild in hand: no bonus.
        self.assertEqual(
            strategy._drawn_wild_keep_extra(
                ctx, action, remaining + [(None, "wild", None)]), 0.0)
        # Small hand: no bonus.
        small = self._ctx([(None, "wild", None), RED_5], drawn_ref="h0")
        small_action = fixtures.play_action("a1", "h0", (None, "wild", None),
                                            chosen="red")
        self.assertEqual(
            strategy._drawn_wild_keep_extra(small, small_action, [RED_5]),
            0.0)

    def test_big_hand_keeps_lone_drawn_wild(self) -> None:
        """AFTER_DRAW with 5 cards keeps the drawn lone Wild."""
        hand: list[Face] = [("red", "number", 1), ("red", "number", 2),
                            ("red", "number", 3), ("red", "number", 4),
                            (None, "wild", None)]
        obs = turn_obs(
            hand,
            [{"action_id": "a0", "type": "keep"},
             fixtures.play_action("a1", "h4", (None, "wild", None),
                                  chosen="red")],
            phase="AFTER_DRAW", active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(5, 6, 4, 5), drawn_ref="h4")
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")


class BlockThreeTest(unittest.TestCase):
    """Must-draw pressure covers all three opponents with decay."""

    def test_decay_weights_and_finished_truncation(self) -> None:
        """block_from = m1 + 0.5*m2 + 0.25*m3; finished seats skipped."""
        obs = turn_obs([RED_5, BLUE_1],
                       [fixtures.play_action("a0", "h0", RED_5)],
                       active_color="red", top=dict(TOP_RED_9),
                       hand_sizes=(2, 8, 7, 7))
        ctx = strategy._build_context(obs)
        color, top = "red", ("red", "number", 9)
        m1 = ctx.must_draw(1, color, top)
        m2 = ctx.must_draw(2, color, top)
        m3 = ctx.must_draw(3, color, top)
        self.assertAlmostEqual(ctx.block_from(color, top, 1, 1),
                               m1 + 0.5 * m2 + 0.25 * m3)
        self.assertAlmostEqual(ctx.block_score(color, top),
                               ctx.block_from(color, top, 1, 1))
        obs_fin = turn_obs([RED_5, BLUE_1],
                           [fixtures.play_action("a0", "h0", RED_5)],
                           active_color="red", top=dict(TOP_RED_9),
                           hand_sizes=(2, 8, 7, 7), finished_order=[2])
        ctx_fin = strategy._build_context(obs_fin)
        self.assertAlmostEqual(
            ctx_fin.block_score(color, top),
            ctx_fin.must_draw(1, color, top)
            + 0.5 * ctx_fin.must_draw(3, color, top))


class TwoCardDefenseTest(unittest.TestCase):
    """Defence scales with estimated finish risk, not fixed tiers."""

    def _ctx(self, hand_sizes: Any = (2, 2, 6, 6), **overrides: Any) -> Any:
        obs = turn_obs([RED_5, RED_SKIP],
                       [fixtures.play_action("a0", "h0", RED_5),
                        fixtures.play_action("a1", "h1", RED_SKIP)],
                       active_color="red", top=dict(TOP_RED_9),
                       hand_sizes=hand_sizes, **overrides)
        return strategy._build_context(obs)

    def test_victim_bonus_scales_with_finish_risk(self) -> None:
        """Full weight at one card, scaled by risk factor at two, zero else."""
        ctx_one = self._ctx(hand_sizes=(2, 1, 6, 6))
        one = strategy._danger_delta(
            ctx_one, "skip", strategy._consequences(ctx_one, "skip"),
            "red", RED_SKIP)
        self.assertAlmostEqual(
            one, strategy.DANGER_SKIP
            * ctx_one.finish_risk(1, "red", RED_SKIP))
        ctx_two = self._ctx(hand_sizes=(2, 2, 6, 6))
        two = strategy._danger_delta(
            ctx_two, "skip", strategy._consequences(ctx_two, "skip"),
            "red", RED_SKIP)
        self.assertAlmostEqual(
            two, strategy.DANGER_SKIP
            * ctx_two.finish_risk(1, "red", RED_SKIP))
        ctx_big = self._ctx(hand_sizes=(2, 6, 6, 6))
        self.assertEqual(
            strategy._danger_delta(
                ctx_big, "skip", strategy._consequences(ctx_big, "skip"),
                "red", RED_SKIP),
            0.0)

    def test_dead_one_card_threat_earns_no_denial_bonus(self) -> None:
        """A history-proven unplayable last card is not worth attacking."""
        ctx = self._ctx(hand_sizes=(2, 1, 6, 6))
        belief = ctx.beliefs.seats[1]
        belief.has_constraint = True
        belief.constraint_color = "red"
        belief.constraint_kind = "skip"
        belief.constraint_value = None
        belief.hand_before = 1
        belief.plays_after = 0
        belief.auto_kept = 0
        delta = strategy._danger_delta(
            ctx, "skip", strategy._consequences(ctx, "skip"),
            "red", RED_SKIP)
        self.assertEqual(delta, 0.0)

    def test_draw_two_penalty_value_is_separate(self) -> None:
        """A forced draw still scores even when the victim is no threat."""
        ctx = self._ctx(hand_sizes=(2, 6, 6, 6))
        delta = strategy._danger_delta(
            ctx, "draw_two", strategy._consequences(ctx, "draw_two"),
            "red", RED_DRAW_TWO)
        self.assertEqual(delta, strategy.PENALTY_PER_CARD * 2)

    def test_two_player_reverse_earns_no_denial_bonus(self) -> None:
        """Reverse hands the same opponent the next move, so no exploit."""
        ctx = self._ctx(hand_sizes=(2, 1, 7, 7), finished_order=[2, 3])
        cons = strategy._consequences(ctx, "reverse")
        self.assertEqual(cons.denied, cons.next_to_move)
        delta = strategy._danger_delta(ctx, "reverse", cons, "red",
                                       RED_REVERSE)
        self.assertLessEqual(delta, 0.0)

    def test_skip_on_two_card_next_preferred(self) -> None:
        """Skipping a two-card seat 1 beats a plain play."""
        obs = turn_obs(
            [RED_5, RED_SKIP],
            [fixtures.play_action("a0", "h0", RED_5),
             fixtures.play_action("a1", "h1", RED_SKIP)],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 2, 6, 6))
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")


class SetupTest(unittest.TestCase):
    """Two-card hands prefer plays that set up the finish."""

    def test_leaving_wild_beats_spending_it(self) -> None:
        """With 2 cards, keep the Wild last instead of spending it."""
        red_7: Face = ("red", "number", 7)
        hand: list[Face] = [red_7, (None, "wild", None)]
        obs = turn_obs(
            hand,
            [fixtures.play_action("a0", "h0", red_7),
             fixtures.play_action("a1", "h1", (None, "wild", None),
                                  chosen="green")],
            active_color="red", top=dict(TOP_RED_9),
            hand_sizes=(2, 6, 6, 6))
        # a0 leaves the Wild (always playable next turn); a1 strands the
        # red 7 in a green context and pays the Wild cost.
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a0")


class LookaheadTest(unittest.TestCase):
    """The state reached on our next turn, when the context survives."""

    def test_chain_length_follows_preserved_context(self) -> None:
        """A Skip keeps the turn, so the Reverse behind it still counts."""
        red_skip: Face = ("red", "skip", None)
        green_skip: Face = ("green", "skip", None)
        green_reverse: Face = ("green", "reverse", None)
        hand = [green_skip, green_reverse]
        position = strategy._Position(tuple(hand), red_skip, "red", 1,
                                      {2, 3}, 0)
        chained = strategy._chain_length(position, 3)
        single = count_followup(hand, red_skip, "red")
        self.assertEqual(chained, 2)
        self.assertEqual(single, 1)

    def test_initial_colour_values_best_enabled_play(self) -> None:
        """The initial colour picks the colour of the best play next turn."""
        hand: list[Face] = [("green", "number", 1), ("blue", "number", 1),
                            ("blue", "number", 2)]
        obs = fixtures.make_obs(
            phase="CHOOSE_INITIAL_COLOR", hand=hand, history=HIST_BASIC[:2],
            active_color=None,
            top={"color": None, "kind": "wild", "value": None},
            hand_sizes=(3, 7, 7, 7),
            legal=[{"action_id": "a0", "type": "choose_color", "color": "green"},
                   {"action_id": "a1", "type": "choose_color", "color": "blue"}])
        aid, _ = select_action(obs, None)
        self.assertEqual(aid, "a1")


class PersistenceTest(unittest.TestCase):
    """Absence info survives context changes."""

    def test_restricted_split(self) -> None:
        """Old colour, old number, and Wilds are excluded; rest counted."""
        from collections import Counter
        pool: Counter[Face] = Counter({
            ("red", "number", 5): 2, ("blue", "number", 5): 3,
            ("blue", "number", 9): 1, (None, "wild", None): 2,
            ("red", "number", 7): 1, ("green", "number", 7): 2,
            ("blue", "skip", None): 2,
        })
        total, plays = strategy.prob.count_restricted_faces(
            pool, ("red", "number", 7), "blue", ("blue", "number", 9))
        self.assertEqual(total, 3 + 1 + 2)
        self.assertEqual(plays, 3 + 1 + 2)

    def test_stale_constraint_beats_no_constraint(self) -> None:
        """Covered cards lacking the hot colour draw more often."""
        from collections import Counter
        pool: Counter[Face] = Counter({("blue", "number", 9): 4,
                                      ("red", "number", 5): 40,
                                      ("yellow", "number", 5): 40,
                                      ("green", "number", 3): 6})
        counts = strategy.prob.count_pool_faces(
            pool, "blue", ("blue", "number", 9))
        restr = strategy.prob.count_restricted_faces(
            pool, ("blue", "number", 5), "blue", ("blue", "number", 9))
        stale = strategy.prob.prob_must_draw(5, 5, 90, counts, False, restr)
        free = strategy.prob.prob_must_draw(5, 0, 90, counts, False)
        self.assertGreater(stale, free)

    def test_impossible_restricted_plays_defers_to_free(self) -> None:
        """Zero restricted plays leaves only the conserved free-sample term."""
        stale = strategy.prob.prob_can_play(5, 3, 90, (20, 4), False,
                                            (50, 0))
        free = strategy.prob.prob_can_play(5, 3, 90, (20, 4), True)
        self.assertAlmostEqual(stale, free)


class FollowupTest(unittest.TestCase):
    """Exact follow-up counting."""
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
