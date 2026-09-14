"""Newline-JSON lifecycle adapter for the benchmark agent (stdlib only).

Identical contract to the participant adapter: initialize -> ready, act ->
action with request-id echo, checkpoint bound enforcement, terminal done,
stdout protocol-only with stderr diagnostics. The benchmark keeps no process
memory between decisions -- every choice is rebuilt from public history --
so a restart is indistinguishable from a normal decision.
"""

from __future__ import annotations

import json
import sys
import traceback

from uno_benchmark import protocol


def log(*parts) -> None:
    print(*parts, file=sys.stderr, flush=True)


def _send(msg: dict) -> None:
    sys.stdout.write(protocol.dumps_line(msg) + "\n")
    sys.stdout.flush()


def run_agent(select_action) -> None:
    stdin = sys.stdin
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            log("benchmark: ignoring non-JSON input line")
            continue
        err = protocol.validate_organizer_message(msg)
        if err is not None:
            log(f"benchmark: invalid organizer message: {err}")
            continue
        mtype = msg["type"]
        if mtype == "initialize":
            _send(protocol.build_ready(msg["request_id"], None))
        elif mtype == "act":
            try:
                action_id, new_state = select_action(
                    msg["observation"], msg.get("agent_state"))
            except Exception:  # noqa: BLE001 - crash loudly; organizer falls back
                traceback.print_exc(file=sys.stderr)
                sys.exit(1)
            if not isinstance(action_id, str):
                log("benchmark: select_action must return a string action_id")
                sys.exit(1)
            if new_state is not None and not protocol.is_checkpoint_ok(new_state):
                log("benchmark: checkpoint exceeds 1 MiB; failing this response")
                sys.exit(1)
            _send(protocol.build_action(msg["request_id"], action_id, new_state))
        elif mtype == "game_over":
            _send(protocol.build_done(msg["request_id"]))
            return
