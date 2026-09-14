#!/usr/bin/env python3
"""unoEngine benchmark agent entrypoint (standard library only).

Usage:
    python src/benchmark_agent.py    # speaks newline-JSON on stdin/stdout

No ML, no network, no organizer-repository imports. Every decision rebuilds
its beliefs from the full public history, so restarts are lossless by
construction. See STRATEGY.md for the documented heuristic.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from uno_benchmark.adapter import run_agent  # noqa: E402
from uno_benchmark.strategy import select_action  # noqa: E402


if __name__ == "__main__":
    run_agent(select_action)
