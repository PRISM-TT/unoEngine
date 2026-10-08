#!/usr/bin/env python3
"""Organizer benchmark harness: measure a candidate submission against the
benchmark agent (or baselines) in four-game rotation blocks.

Each block reuses one seeded setup across four cyclic seat rotations of the
candidate; every game starts fresh agents. The candidate and the benchmark
run as subprocesses through the same newline-JSON protocol; random /
heuristic / mixed opponents run in-process from the UNO checkout.

Usage:
    python3 tools/benchmark.py --uno /path/to/UNO --candidate /path/to/agent \\
        --opponents benchmark --seed 1 --blocks 25 --report reports/run.json

Report JSON contains seeds, revisions, commands, configuration, per-game
results, and block-level uncertainty. Standard library only (the bundled local evaluator; --uno optionally overrides it -- the
benchmark *agent* itself never imports it).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
ENGINE_ROOT = HERE.parent.parent
BENCHMARK_AGENT = ENGINE_ROOT / "src" / "benchmark_agent.py"

POINTS = {1: 5.0, 2: 3.0, 3: 2.0, 4: 1.0}
DRAW_POINTS = 2.75


@dataclass
class BenchOptions:
    """Options shared across every rotation of a benchmark run."""

    opponents: str
    seed: int
    blocks: int
    timeout: float
    init_timeout: float
    max_turns: int


@dataclass
class _BenchContext:
    """Everything one benchmark run needs to play a single rotation."""

    runner: Any
    config: Any
    candidate_root: Path
    candidate_cmd: list[str]
    benchmark_cmd: list[str]
    options: BenchOptions


def find_uno_checkout(explicit: str | None = None) -> Path:
    """Locate the UNO checkout to run opponents from."""
    if explicit:
        cand = Path(explicit)
        if (cand / "src" / "triad_uno" / "protocol.py").exists():
            return cand
        raise SystemExit(f"--uno {explicit} is not a UNO checkout")
    bundled = ENGINE_ROOT / "local_evaluator"
    if (bundled / "src" / "triad_uno" / "protocol.py").exists():
        return bundled
    raise SystemExit("bundled evaluator missing; refresh it or pass --uno /path/to/UNO")


def git_sha(path: Path) -> str | None:
    """Return the HEAD commit of ``path``, or None when it is not a repo."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path,
                             capture_output=True, text=True, timeout=10,
                             check=False)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha(path: Path) -> str:
    """Return a ``sha256:`` digest of one file's bytes."""
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return "sha256:" + h.hexdigest()


def package_sha(package_dir: Path) -> str:
    """Hash every source file in the agent package (sorted for stability)."""
    h = hashlib.sha256()
    for path in sorted(Path(package_dir).glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return "sha256:" + h.hexdigest()


def load_candidate(candidate_dir: str) -> tuple[Path, dict[str, Any], list[str]]:
    """Load and validate a candidate's manifest, returning its command."""
    root = Path(candidate_dir).resolve()
    manifest_path = root / "submission.json"
    if not manifest_path.is_file():
        raise SystemExit(f"candidate {root} has no submission.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"candidate submission.json is not JSON: {exc}") from exc
    if manifest.get("game") != "triad-uno-v1":
        raise SystemExit("candidate manifest game must be triad-uno-v1")
    if manifest.get("protocol_version") != "1.0":
        raise SystemExit("candidate manifest protocol_version must be 1.0")
    entrypoint = manifest.get("entrypoint")
    if (not isinstance(entrypoint, list) or not entrypoint
            or not all(isinstance(x, str) for x in entrypoint)):
        raise SystemExit("candidate manifest entrypoint must be a string array")
    cmd = list(entrypoint)
    if cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable
    # Resolve relative file targets against the candidate directory so the
    # command runs from anywhere (mirrors WORKDIR-relative container runs).
    resolved = [cmd[0]]
    for arg in cmd[1:]:
        target = root / arg
        resolved.append(str(target) if target.exists() else arg)
    entry_target = root / entrypoint[1] if len(entrypoint) > 1 else None
    if entry_target is not None and not entry_target.exists():
        raise SystemExit(f"candidate entrypoint target missing: {entrypoint[1]}")
    return root, manifest, resolved


def baseline_for(kind: str, seat: int, rotation: int,
                 game_seed: int) -> Any:
    """Build one in-process baseline opponent for a seat."""
    baselines = importlib.import_module("triad_uno.baselines")
    if kind == "random":
        return baselines.RandomAgent(game_seed * 10 + seat)
    if kind == "heuristic":
        return baselines.HeuristicAgent(game_seed * 10 + seat)
    if kind == "mixed":
        cls = (baselines.RandomAgent if (seat + rotation) % 2 == 0
               else baselines.HeuristicAgent)
        return cls(game_seed * 10 + seat)
    raise ValueError(f"unknown opponent kind {kind!r}")


def _candidate_points(outcome: Any, seat: int) -> tuple[int | None, float]:
    """Placement and points for the candidate seat in one outcome."""
    placements = outcome["placements"]
    if outcome["is_draw"]:
        return None, DRAW_POINTS
    placement = placements.index(seat) + 1
    return placement, POINTS[placement]


def _build_commands(ctx: _BenchContext, candidate_seat: int,
                    block_seed: int, rotation: int
                    ) -> tuple[dict[int, list[str]], dict[int, Any]]:
    """Build the agent commands and in-process baselines for one rotation."""
    agent_cmds: dict[int, list[str]] = {candidate_seat: ctx.candidate_cmd}
    baselines: dict[int, Any] = {}
    for seat in range(4):
        if seat == candidate_seat:
            continue
        if ctx.options.opponents == "benchmark":
            agent_cmds[seat] = ctx.benchmark_cmd
        else:
            baselines[seat] = baseline_for(ctx.options.opponents, seat,
                                           rotation, block_seed)
    return agent_cmds, baselines


def _run_rotation(ctx: _BenchContext, block: int, rotation: int
                  ) -> tuple[dict[str, Any], float]:
    """Play one game and return its report record plus candidate points."""
    block_seed = ctx.options.seed + block
    candidate_seat = rotation  # cyclic seat rotation, same setup
    game_id = f"bench-b{block}-r{rotation}"
    agent_cmds, baselines = _build_commands(ctx, candidate_seat, block_seed,
                                            rotation)
    _, info = ctx.runner(
        block_seed, agent_cmds, baselines, ctx.config,
        timeout=ctx.options.timeout, init_timeout=ctx.options.init_timeout,
        game_id=game_id,
        agent_cwds={s: (str(ctx.candidate_root) if s == candidate_seat
                        else str(ENGINE_ROOT)) for s in agent_cmds})
    placement, points = _candidate_points(info["outcome"], candidate_seat)
    cand_lat = info["latencies"].get(candidate_seat, [])
    cand_faults = [f for f in info["faults"] if f["seat"] == candidate_seat]
    record = {
        "block": block, "rotation": rotation, "game_id": game_id,
        "seed": block_seed, "candidate_seat": candidate_seat,
        "opponents": ctx.options.opponents,
        "placements": info["outcome"]["placements"],
        "is_draw": info["outcome"]["is_draw"],
        "candidate_placement": placement, "points": points,
        "turns": info["turns"],
        "fallbacks": info["fallbacks"].get(candidate_seat, 0),
        "restarts": info["restarts"].get(candidate_seat, 0),
        "faults": cand_faults,
        "latency_mean_ms": (statistics.fmean(cand_lat) * 1000
                            if cand_lat else 0.0),
        "latency_max_ms": (max(cand_lat) * 1000 if cand_lat else 0.0),
        "decisions": info["decisions"].get(candidate_seat, 0),
    }
    return record, points


def _build_context(uno: Path, candidate_dir: str, options: BenchOptions
                   ) -> tuple[_BenchContext, Path, dict[str, Any], list[str]]:
    """Import the UNO engine and prepare a run context for one candidate."""
    sys.path.insert(0, str(uno / "src"))
    engine = importlib.import_module("triad_uno.engine")
    local_runner = importlib.import_module("triad_uno.local_runner")
    candidate_root, manifest, candidate_cmd = load_candidate(candidate_dir)
    ctx = _BenchContext(
        runner=local_runner.run_protocol_game,
        config=engine.GameConfig(max_turns=options.max_turns),
        candidate_root=candidate_root,
        candidate_cmd=candidate_cmd,
        benchmark_cmd=[sys.executable, str(BENCHMARK_AGENT)],
        options=options,
    )
    return ctx, candidate_root, manifest, candidate_cmd


def run_benchmark(uno: Path, candidate_dir: str, options: BenchOptions) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], Path, dict[str, Any],
        list[str]]:
    """Run all blocks and return games, blocks, candidate info and command."""
    ctx, candidate_root, manifest, candidate_cmd = _build_context(
        uno, candidate_dir, options)
    games_out: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    for block in range(options.blocks):
        block_points: list[float] = []
        for rotation in range(4):
            record, points = _run_rotation(ctx, block, rotation)
            games_out.append(record)
            block_points.append(points)
            print(f"  block {block} rotation {rotation} "
                  f"(seat {record['candidate_seat']}): "
                  f"placement={record['candidate_placement']} "
                  f"points={points} turns={record['turns']} "
                  f"fb={record['fallbacks']} rs={record['restarts']} "
                  f"faults={len(record['faults'])}", flush=True)
        block_rows.append({"block": block, "seed": options.seed + block,
                           "mean_points": statistics.fmean(block_points)})
    return games_out, block_rows, candidate_root, manifest, candidate_cmd


def summarize(games_out: list[dict[str, Any]],
              block_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-game results into block-level and overall summary."""
    points = [g["points"] for g in games_out]
    placement_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    draws = 0
    for game in games_out:
        if game["is_draw"]:
            draws += 1
        else:
            placement_counts[game["candidate_placement"]] += 1
    block_means = [b["mean_points"] for b in block_rows]
    lat_all = [g["latency_mean_ms"] for g in games_out]
    return {
        "games": len(games_out),
        "blocks": len(block_rows),
        "placement_counts": placement_counts,
        "draws": draws,
        "mean_points": statistics.fmean(points) if points else 0.0,
        "block_mean_points": statistics.fmean(block_means) if block_means else 0.0,
        "block_stdev_points": (statistics.stdev(block_means)
                               if len(block_means) > 1 else 0.0),
        "block_sem_points": ((statistics.stdev(block_means)
                              / (len(block_means) ** 0.5))
                             if len(block_means) > 1 else 0.0),
        "latency_mean_ms": statistics.fmean(lat_all) if lat_all else 0.0,
        "latency_max_ms": max((g["latency_max_ms"] for g in games_out),
                              default=0.0),
        "total_fallbacks": sum(g["fallbacks"] for g in games_out),
        "total_restarts": sum(g["restarts"] for g in games_out),
        "total_faults": sum(len(g["faults"]) for g in games_out),
    }


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the benchmark, and write the report."""
    ap = argparse.ArgumentParser(description="unoEngine organizer benchmark")
    ap.add_argument("--uno", default=None, help="optional UNO checkout override (default: bundled evaluator)")
    ap.add_argument("--candidate", required=True,
                    help="candidate submission directory (submission.json + src/)")
    ap.add_argument("--opponents",
                    choices=["benchmark", "random", "heuristic", "mixed"],
                    default="benchmark")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=25)
    ap.add_argument("--report", default=None,
                    help="JSON report destination (default reports/...)")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--init-timeout", type=float, default=20.0)
    ap.add_argument("--max-turns", type=int, default=1000)
    args = ap.parse_args(argv)

    uno = find_uno_checkout(args.uno)
    print(f"benchmark: uno={uno} candidate={args.candidate} "
          f"opponents={args.opponents} seed={args.seed} blocks={args.blocks}")
    started = time.time()
    options = BenchOptions(
        opponents=args.opponents, seed=args.seed, blocks=args.blocks,
        timeout=args.timeout, init_timeout=args.init_timeout,
        max_turns=args.max_turns)
    games_out, block_rows, candidate_root, manifest, candidate_cmd = (
        run_benchmark(uno, args.candidate, options))
    summary = summarize(games_out, block_rows)
    report = {
        "tool": "unoEngine benchmark",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - started,
        "revisions": {
            "uno_checkout": str(uno),
            "uno_git_sha": git_sha(uno) if uno != ENGINE_ROOT / "local_evaluator" else None,
            "local_evaluator": (json.loads((uno / "VENDOR.json").read_text())
                                if (uno / "VENDOR.json").exists() else None),
            "benchmark_agent_sha256": file_sha(BENCHMARK_AGENT),
            "benchmark_package_sha256": package_sha(ENGINE_ROOT / "src" / "uno_benchmark"),
            "candidate_git_sha": git_sha(candidate_root),
        },
        "commands": {
            "candidate": candidate_cmd,
            "benchmark": [sys.executable, str(BENCHMARK_AGENT)],
        },
        "candidate": {"directory": str(candidate_root), "manifest": manifest},
        "configuration": {
            "opponents": args.opponents, "seed": args.seed,
            "blocks": args.blocks, "games_per_block": 4,
            "timeout_s": args.timeout, "init_timeout_s": args.init_timeout,
            "max_turns": args.max_turns,
            "scoring": {"points": [5, 3, 2, 1], "draw": DRAW_POINTS},
        },
        "summary": summary,
        "blocks": block_rows,
        "games": games_out,
    }
    dest = Path(args.report) if args.report else (
        ENGINE_ROOT / "reports" /
        f"benchmark-{args.opponents}-seed{args.seed}-b{args.blocks}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"benchmark: {summary['games']} games, "
          f"mean_points={summary['mean_points']:.3f} "
          f"(block sem={summary['block_sem_points']:.3f}), "
          f"draws={summary['draws']}, fallbacks={summary['total_fallbacks']}, "
          f"faults={summary['total_faults']}")
    print(f"benchmark: report -> {dest}")
    return (0 if summary["total_fallbacks"] == 0
            and summary["total_faults"] == 0 else 2)


if __name__ == "__main__":
    raise SystemExit(main())
