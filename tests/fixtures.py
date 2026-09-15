"""Deterministic fixtures for benchmark-agent tests (no engine needed)."""

from __future__ import annotations

from typing import Any

from uno_benchmark.cards import Face

DISCARD_BLUE_2: dict[str, Any] = {"color": "blue", "kind": "number", "value": 2}
DISCARD_RED_3: dict[str, Any] = {"color": "red", "kind": "number", "value": 3}

HIST_BASIC: list[dict[str, Any]] = [
    {"type": "game_start", "turn_number": 0, "seat": None,
     "hand_sizes": [7, 7, 7, 7], "draw_pile_size": 79, "selected_starter": 0,
     "initial_discard": dict(DISCARD_BLUE_2)},
    {"type": "initial_discard", "turn_number": 0, "seat": None,
     "card": dict(DISCARD_BLUE_2), "hand_sizes": [7, 7, 7, 7]},
    {"type": "play", "turn_number": 1, "seat": 0, "hand_sizes": [6, 7, 7, 7],
     "card": {"color": "blue", "kind": "number", "value": 5},
     "active_color": "blue", "draw_pile_size": 79, "discard_pile_size": 2},
    {"type": "draw", "turn_number": 2, "seat": 1, "hand_sizes": [6, 8, 7, 7],
     "drawn": 1, "draw_pile_size": 78, "discard_pile_size": 2},
    {"type": "keep_auto", "turn_number": 2, "seat": 1,
     "hand_sizes": [6, 8, 7, 7], "draw_pile_size": 78, "discard_pile_size": 2},
]

HIST_RECYCLE: list[dict[str, Any]] = [
    {"type": "game_start", "turn_number": 0, "seat": None,
     "hand_sizes": [7, 7, 7, 7], "draw_pile_size": 79, "selected_starter": 0,
     "initial_discard": dict(DISCARD_RED_3)},
    {"type": "initial_discard", "turn_number": 0, "seat": None,
     "card": dict(DISCARD_RED_3), "hand_sizes": [7, 7, 7, 7]},
    {"type": "play", "turn_number": 1, "seat": 0, "hand_sizes": [6, 7, 7, 7],
     "card": {"color": "red", "kind": "number", "value": 5},
     "active_color": "red", "draw_pile_size": 79, "discard_pile_size": 2},
    {"type": "play", "turn_number": 2, "seat": 1, "hand_sizes": [6, 6, 7, 7],
     "card": {"color": "red", "kind": "number", "value": 7},
     "active_color": "red", "draw_pile_size": 79, "discard_pile_size": 3},
    # The draw pile ran out; the engine recycled. Public sizes show it:
    # discard collapses to the top card while the draw pile refills.
    {"type": "draw", "turn_number": 3, "seat": 2, "hand_sizes": [6, 6, 8, 7],
     "drawn": 1, "draw_pile_size": 1, "discard_pile_size": 1},
    {"type": "keep_auto", "turn_number": 3, "seat": 2,
     "hand_sizes": [6, 6, 8, 7], "draw_pile_size": 1, "discard_pile_size": 1},
]

HIST_PENALTY_VS_DRAW: list[dict[str, Any]] = [
    {"type": "game_start", "turn_number": 0, "seat": None,
     "hand_sizes": [7, 7, 7, 7], "draw_pile_size": 79, "selected_starter": 0,
     "initial_discard": dict(DISCARD_RED_3)},
    {"type": "initial_discard", "turn_number": 0, "seat": None,
     "card": dict(DISCARD_RED_3), "hand_sizes": [7, 7, 7, 7]},
    {"type": "play", "turn_number": 1, "seat": 0, "hand_sizes": [6, 7, 7, 7],
     "card": {"color": "red", "kind": "draw_two", "value": None},
     "active_color": "red", "draw_pile_size": 79, "discard_pile_size": 2},
    {"type": "penalty_draw", "turn_number": 1, "seat": 1,
     "hand_sizes": [6, 9, 7, 7], "count": 2, "cause": "draw_two", "from": 0,
     "draw_pile_size": 77, "discard_pile_size": 2},
    {"type": "draw", "turn_number": 2, "seat": 2, "hand_sizes": [6, 9, 8, 7],
     "drawn": 1, "draw_pile_size": 76, "discard_pile_size": 2},
    {"type": "keep_auto", "turn_number": 2, "seat": 2,
     "hand_sizes": [6, 9, 8, 7], "draw_pile_size": 76, "discard_pile_size": 2},
]

HIST_FROM_DRAW: list[dict[str, Any]] = [
    {"type": "game_start", "turn_number": 0, "seat": None,
     "hand_sizes": [7, 7, 7, 7], "draw_pile_size": 79, "selected_starter": 0,
     "initial_discard": dict(DISCARD_BLUE_2)},
    {"type": "initial_discard", "turn_number": 0, "seat": None,
     "card": dict(DISCARD_BLUE_2), "hand_sizes": [7, 7, 7, 7]},
    {"type": "draw", "turn_number": 1, "seat": 1, "hand_sizes": [7, 8, 7, 7],
     "drawn": 1, "draw_pile_size": 78, "discard_pile_size": 1},
    {"type": "play", "turn_number": 1, "seat": 1, "hand_sizes": [7, 7, 7, 7],
     "card": {"color": "blue", "kind": "number", "value": 9},
     "active_color": "blue", "from_draw": True,
     "draw_pile_size": 78, "discard_pile_size": 2},
    {"type": "play", "turn_number": 2, "seat": 1, "hand_sizes": [7, 6, 7, 7],
     "card": {"color": "blue", "kind": "number", "value": 4},
     "active_color": "blue", "draw_pile_size": 78, "discard_pile_size": 3},
]

_DEFAULT_OBS: dict[str, Any] = {
    "seat": 0, "phase": "TURN", "direction": 1, "active_color": "red",
    "hand": (), "hand_sizes": (7, 7, 7, 7),
    "top": {"color": "red", "kind": "number", "value": 9},
    "draw_pile": 60, "discard_pile": 12, "history": (),
    "finished_order": (), "drawn_ref": None, "legal": (),
}


def make_obs(**fields: Any) -> dict[str, Any]:
    """Build a deterministic observation, overriding any default field.

    Recognised overrides: ``seat``, ``phase``, ``direction``,
    ``active_color``, ``hand``, ``hand_sizes``, ``top``, ``draw_pile``,
    ``discard_pile``, ``history``, ``finished_order``, ``drawn_ref`` and
    ``legal``.
    """
    opts = dict(_DEFAULT_OBS)
    opts.update(fields)
    hand_view = [{"card_ref": f"h{i}", "color": color, "kind": kind,
                  "value": value}
                 for i, (color, kind, value) in enumerate(opts["hand"])]
    top = opts["top"] or {"color": "red", "kind": "number", "value": 9}
    return {
        "seat": opts["seat"], "phase": opts["phase"], "turn_number": 7,
        "turns_completed": 6, "direction": opts["direction"],
        "active_color": opts["active_color"], "hand": hand_view,
        "hand_sizes": list(opts["hand_sizes"]),
        "top_discard": dict(top),
        "draw_pile_size": opts["draw_pile"],
        "discard_pile_size": opts["discard_pile"],
        "history": list(opts["history"]), "private_events": [],
        "drawn_card_ref": opts["drawn_ref"],
        "legal_actions": list(opts["legal"]),
        "finished_order": list(opts["finished_order"]), "is_finished": False,
    }


def play_action(action_id: str, ref: str, face: Face,
                chosen: str | None = None) -> dict[str, Any]:
    """Build a ``play`` legal-action entry for ``(color, kind, value)``."""
    color, kind, value = face
    entry: dict[str, Any] = {
        "action_id": action_id, "type": "play", "card_ref": ref,
        "card": {"color": color, "kind": kind, "value": value},
    }
    if chosen is not None:
        entry["color"] = chosen
    return entry
