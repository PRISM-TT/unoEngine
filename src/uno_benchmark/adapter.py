"""Newline-JSON lifecycle adapter for the benchmark agent (stdlib only).

Identical contract to the participant adapter: initialize -> ready, act ->
action with request-id echo, checkpoint bound enforcement, terminal done,
stdout protocol-only with stderr diagnostics. The benchmark keeps no process
memory between decisions -- every choice is rebuilt from public history --
so a restart is indistinguishable from a normal decision.

Optional ``on_initialize`` / ``on_game_over`` hooks mirror the participant
adapter so the reference agents under ``examples/`` run unchanged.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from uno_benchmark import protocol

SelectAction = Callable[[dict[str, Any], Any], tuple[str, Any]]
InitializeHook = Callable[[str, int, dict[str, Any]], Any]
GameOverHook = Callable[[dict[str, Any], dict[str, Any], Any], None]


def log(*parts: object) -> None:
    """Write diagnostics to stderr. Never print() to stdout: it is protocol-only."""
    print(*parts, file=sys.stderr, flush=True)


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(protocol.dumps_line(msg) + "\n")
    sys.stdout.flush()


def _handle_initialize(msg: dict[str, Any],
                       on_initialize: InitializeHook | None) -> Any:
    state = (on_initialize(msg["game_id"], msg["seat"], msg.get("config", {}))
             if on_initialize is not None else None)
    if state is not None and not protocol.is_checkpoint_ok(state):
        log("benchmark: initial checkpoint oversized; sending null")
        state = None
    _send(protocol.build_ready(msg["request_id"], state))
    return state


def _handle_act(msg: dict[str, Any], select_action: SelectAction,
                checkpoint: Any = None) -> Any:
    action_id, new_state = select_action(
        msg["observation"], msg.get("agent_state"))
    if not isinstance(action_id, str):
        log("benchmark: select_action must return a string action_id")
        sys.exit(1)
    if new_state is not None and not protocol.is_checkpoint_ok(new_state):
        log("benchmark: checkpoint exceeds 1 MiB; failing this response")
        sys.exit(1)
    _send(protocol.build_action(msg["request_id"], action_id, new_state))
    return checkpoint if new_state is None else new_state


def _handle_game_over(msg: dict[str, Any],
                      on_game_over: GameOverHook | None,
                      checkpoint: Any = None) -> None:
    if on_game_over is not None:
        on_game_over(msg["outcome"], msg.get("final_observation", {}),
                     checkpoint)
    _send(protocol.build_done(msg["request_id"]))


def run_agent(select_action: SelectAction,
              on_initialize: InitializeHook | None = None,
              on_game_over: GameOverHook | None = None) -> None:
    """Run the agent loop until ``game_over``.

    ``select_action(observation, agent_state)`` must return
    ``(action_id, new_state)`` where ``action_id`` is one of the current
    request's legal actions and ``new_state`` is a JSON value of at most
    1 MiB (or ``None`` to keep the previous checkpoint). ``on_initialize``
    may return an initial checkpoint; ``on_game_over`` is a terminal hook.

    Exceptions from the hooks are not swallowed: the process prints the
    traceback to stderr and exits non-zero so the organizer can restart it.
    """
    checkpoint: Any = None
    for raw in iter(lambda: sys.stdin.buffer.readline(protocol.MAX_PROTOCOL_LINE + 2), b""):
        if len(raw) > protocol.MAX_PROTOCOL_LINE + 1:
            raise ValueError("organizer line exceeds protocol limit")
        line = raw.strip()
        if not line:
            continue
        msg, parse_error = protocol.parse_line(line)
        if parse_error is not None:
            log(f"benchmark: ignoring non-JSON input line: {parse_error}")
            continue
        if msg is None:
            continue
        err = protocol.validate_organizer_message(msg)
        if err is not None:
            log(f"benchmark: invalid organizer message: {err}")
            continue
        mtype = msg["type"]
        if mtype == "initialize":
            checkpoint = _handle_initialize(msg, on_initialize)
        elif mtype == "act":
            checkpoint = _handle_act(msg, select_action, checkpoint)
        elif mtype == "game_over":
            _handle_game_over(msg, on_game_over, checkpoint)
            return
