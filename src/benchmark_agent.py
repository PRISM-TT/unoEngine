#!/usr/bin/env python3
"""unoEngine benchmark agent entrypoint (standard library only).

Usage:
    python src/benchmark_agent.py    # speaks newline-JSON on stdin/stdout

No ML, no network, no organizer-repository imports. Every decision rebuilds
its beliefs from the full public history, so restarts are lossless by
construction. See STRATEGY.md for the documented heuristic.
"""

import importlib
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

_adapter = importlib.import_module("uno_benchmark.adapter")
_strategy = importlib.import_module("uno_benchmark.strategy")

run_agent = _adapter.run_agent
select_action = _strategy.select_action


if __name__ == "__main__":
    run_agent(select_action)
