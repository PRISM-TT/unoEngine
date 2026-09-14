"""The 108-card Triad UNO v1 deck as face multisets (standard library only).

A face is a ``(color, kind, value)`` tuple. ``color`` is one of
red/yellow/green/blue (None for wilds), ``kind`` is number/skip/reverse/
draw_two/wild/wild_draw_four, and ``value`` is 0..9 for numbers (None
otherwise). Faces carry no identities: everything here is public knowledge.
"""

from __future__ import annotations

from collections import Counter

COLORS = ("red", "yellow", "green", "blue")
NUMBER = "number"
SKIP = "skip"
REVERSE = "reverse"
DRAW_TWO = "draw_two"
WILD = "wild"
WILD_DRAW_FOUR = "wild_draw_four"
COLOURED_ACTIONS = (SKIP, REVERSE, DRAW_TWO)


def build_deck_faces() -> list[tuple]:
    """All 108 faces with canonical multiplicities."""
    faces: list[tuple] = []
    for color in COLORS:
        faces.append((color, NUMBER, 0))
        for value in range(1, 10):
            faces.extend([(color, NUMBER, value)] * 2)
        for kind in COLOURED_ACTIONS:
            faces.extend([(color, kind, None)] * 2)
    faces.extend([(None, WILD, None)] * 4)
    faces.extend([(None, WILD_DRAW_FOUR, None)] * 4)
    assert len(faces) == 108
    return faces


DECK_COUNTER: Counter = Counter(build_deck_faces())


def face_of(card: dict) -> tuple:
    """Normalize an observation card dict to a face tuple."""
    return (card.get("color"), card.get("kind"), card.get("value"))


def is_playable_face(face: tuple, top: tuple, active_color,
                     hand_has_active_color: bool) -> bool:
    """Exact single-card legality for a known face (mirrors the event rules).

    ``hand_has_active_color`` is needed only for the Wild Draw Four colour
    restriction and is exact when the full hand is known (our own follow-up
    scoring), or an estimate input otherwise.
    """
    color, kind, value = face
    if kind == WILD:
        return True
    if kind == WILD_DRAW_FOUR:
        return not hand_has_active_color
    if active_color is not None and color == active_color:
        return True
    if kind == NUMBER and top[1] == NUMBER and value == top[2]:
        return True
    return kind in COLOURED_ACTIONS and top[1] == kind
