"""Deterministic fixtures for benchmark-agent tests (no engine needed)."""

DISCARD_BLUE_2 = {"color": "blue", "kind": "number", "value": 2}
DISCARD_RED_3 = {"color": "red", "kind": "number", "value": 3}

HIST_BASIC = [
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

HIST_RECYCLE = [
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

HIST_PENALTY_VS_DRAW = [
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

HIST_FROM_DRAW = [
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


def make_obs(seat=0, phase="TURN", hand=(), legal=(), history=(),
             active_color="red", top=None, hand_sizes=(7, 7, 7, 7),
             direction=1, finished_order=(), draw_pile=60, discard_pile=12,
             drawn_ref=None):
    hand_view = []
    for i, (color, kind, value) in enumerate(hand):
        hand_view.append({"card_ref": f"h{i}", "color": color, "kind": kind,
                          "value": value})
    return {
        "seat": seat, "phase": phase, "turn_number": 7, "turns_completed": 6,
        "direction": direction, "active_color": active_color,
        "hand": hand_view, "hand_sizes": list(hand_sizes),
        "top_discard": dict(top) if top else {"color": "red", "kind": "number",
                                              "value": 9},
        "draw_pile_size": draw_pile, "discard_pile_size": discard_pile,
        "history": list(history), "private_events": [],
        "drawn_card_ref": drawn_ref, "legal_actions": list(legal),
        "finished_order": list(finished_order), "is_finished": False,
    }


def play_action(action_id, ref, color, kind, value, chosen=None):
    entry = {"action_id": action_id, "type": "play", "card_ref": ref,
             "card": {"color": color, "kind": kind, "value": value}}
    if chosen is not None:
        entry["color"] = chosen
    return entry
