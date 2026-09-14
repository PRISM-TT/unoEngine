"""Agent lifecycle: the benchmark answers the full protocol from history alone."""

import json
import queue
import subprocess
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures  # noqa: E402  (path parity when run directly)
from fixtures import HIST_BASIC, make_obs, play_action  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
AGENT = [sys.executable, str(ROOT / "src" / "benchmark_agent.py")]


class Session:
    def __init__(self):
        self.proc = subprocess.Popen(
            AGENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, cwd=str(ROOT))
        self._queue: queue.Queue = queue.Queue()
        self.lines: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for raw in self.proc.stdout:
                self.lines.append(raw)
                self._queue.put(raw)
        except (OSError, ValueError):
            pass
        finally:
            self._queue.put(None)

    def send(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def recv(self, timeout=15.0):
        raw = self._queue.get(timeout=timeout)
        assert raw is not None, "agent closed stdout"
        return json.loads(raw)

    def kill(self):
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)


def turn_act(request_id, agent_state=None):
    hand = [("red", "number", 5), ("blue", "number", 1), (None, "wild", None)]
    legal = [play_action("a0", "h0", "red", "number", 5),
             play_action("a1", "h2", None, "wild", None, chosen="red")]
    return {"type": "act", "protocol_version": "1.0", "request_id": request_id,
            "game_id": "g", "observation": make_obs(
                hand=hand, legal=legal, history=HIST_BASIC,
                active_color="red",
                top={"color": "red", "kind": "number", "value": 9},
                hand_sizes=(3, 8, 7, 7)),
            "agent_state": agent_state}


class AgentLifecycleTest(unittest.TestCase):
    def test_full_lifecycle_with_restart(self):
        session = Session()
        try:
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
            session.proc.stdin.write("garbage line\n")
            session.proc.stdin.flush()
            session.send(turn_act("g-d2"))
            second = session.recv()
            self.assertEqual(second["request_id"], "g-d2")
            self.assertIn(second["action_id"], ("a0", "a1"))

            # Restart: fresh process, checkpoint + history only.
            session.kill()
            session = Session()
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
        finally:
            session.kill()


if __name__ == "__main__":
    unittest.main()
