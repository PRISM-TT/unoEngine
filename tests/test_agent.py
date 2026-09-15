"""Agent lifecycle: the benchmark answers the full protocol from history alone."""

import contextlib
import importlib
import json
import queue
import subprocess
import sys
import threading
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

_ROOT = Path(__file__).resolve().parent.parent
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

fixtures = importlib.import_module("tests.fixtures")

HIST_BASIC = fixtures.HIST_BASIC
ROOT = _ROOT
AGENT = [sys.executable, str(ROOT / "src" / "benchmark_agent.py")]


class Session:
    """One benchmark-agent process plus a background stdout reader."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        """Wrap a started agent process and its reader thread."""
        self.proc = proc
        self._queue: queue.Queue[str | None] = queue.Queue()
        self.lines: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        """Forward agent stdout lines into the reply queue."""
        stdout = self.proc.stdout
        if stdout is None:
            self._queue.put(None)
            return
        try:
            for raw in stdout:
                self.lines.append(raw)
                self._queue.put(raw)
        except (OSError, ValueError):
            pass
        finally:
            self._queue.put(None)

    def send(self, msg: dict[str, Any]) -> None:
        """Send one JSON message to the agent."""
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def recv(self, timeout: float = 15.0) -> dict[str, Any]:
        """Receive one protocol JSON reply from the agent."""
        try:
            raw = self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise AssertionError("timed out waiting for agent reply") from exc
        assert raw is not None, "agent closed stdout"
        return cast(dict[str, Any], json.loads(raw))

    def kill(self) -> None:
        """Close agent pipes and terminate the process."""
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except (OSError, ValueError):
                pass
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)


@contextlib.contextmanager
def open_session() -> Iterator[Session]:
    """Start a benchmark-agent process and yield a live Session."""
    proc = subprocess.Popen(
        AGENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, bufsize=1, cwd=str(ROOT))
    session = Session(proc)
    try:
        yield session
    finally:
        session.kill()


def turn_act(request_id: str, agent_state: Any = None) -> dict[str, Any]:
    """Build a fixture ``act`` message for a TURN decision."""
    hand = [("red", "number", 5), ("blue", "number", 1), (None, "wild", None)]
    legal = [fixtures.play_action("a0", "h0", ("red", "number", 5)),
             fixtures.play_action("a1", "h2", (None, "wild", None),
                                  chosen="red")]
    return {"type": "act", "protocol_version": "1.0", "request_id": request_id,
            "game_id": "g", "observation": fixtures.make_obs(
                hand=hand, legal=legal, history=HIST_BASIC,
                active_color="red",
                top={"color": "red", "kind": "number", "value": 9},
                hand_sizes=(3, 8, 7, 7)),
            "agent_state": agent_state}


class AgentLifecycleTest(unittest.TestCase):
    """Full lifecycle including a mid-game restart."""

    def test_full_lifecycle_with_restart(self) -> None:
        """Handshake, restart, stateless replays and terminal ack."""
        with contextlib.ExitStack() as stack:
            session = stack.enter_context(open_session())
            session.send({"type": "initialize", "protocol_version": "1.0",
                          "request_id": "g-d0", "game_id": "g", "seat": 0,
                          "ruleset": "triad-uno-v1",
                          "config": {"max_turns": 1000}})
            ready = session.recv()
            self.assertEqual((ready["type"], ready["request_id"]),
                             ("ready", "g-d0"))

            session.send(turn_act("g-d1", {"stale": "checkpoint"}))
            first = session.recv()
            self.assertEqual(first["request_id"], "g-d1")
            self.assertIn(first["action_id"], ("a0", "a1"))

            # Malformed input: no stdout reply, session survives.
            assert session.proc.stdin is not None
            session.proc.stdin.write("garbage line\n")
            session.proc.stdin.flush()
            session.send(turn_act("g-d2"))
            second = session.recv()
            self.assertEqual(second["request_id"], "g-d2")
            self.assertIn(second["action_id"], ("a0", "a1"))

            # Restart: fresh process, checkpoint + history only.
            session.kill()
            session = stack.enter_context(open_session())
            session.send({"type": "initialize", "protocol_version": "1.0",
                          "request_id": "g-d0", "game_id": "g", "seat": 0,
                          "ruleset": "triad-uno-v1",
                          "config": {"max_turns": 1000}})
            session.recv()
            session.send(turn_act("g-d3"))
            third = session.recv()
            self.assertIn(third["action_id"], ("a0", "a1"))
            # Stateless: the same observation decides identically.
            session.send(turn_act("g-d4"))
            fourth = session.recv()
            self.assertEqual(third["action_id"], fourth["action_id"])

            session.send({"type": "game_over", "protocol_version": "1.0",
                          "request_id": "g-d9", "game_id": "g",
                          "outcome": {"placements": [0, 1, 2, 3],
                                      "is_draw": False, "unfinished": [],
                                      "reason": "all_placed"},
                          "final_observation": {}})
            done = session.recv()
            self.assertEqual((done["type"], done["request_id"]),
                             ("done", "g-d9"))
            self.assertEqual(session.proc.wait(timeout=10), 0)

            for raw in session.lines:
                msg = json.loads(raw)
                self.assertIn(msg["type"], ("ready", "action", "done"))


if __name__ == "__main__":
    unittest.main()
