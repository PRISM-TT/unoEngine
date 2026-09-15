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
results, and block-level uncertainty. Standard library only (plus the UNO
checkout supplied via --uno, which is an organizer tool dependency -- the
benchmark *agent* itself never imports it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ENGINE_ROOT = HERE.parent.parent
BENCHMARK_AGENT = ENGINE_ROOT / "src" / "benchmark_agent.py"

POINTS = {1: 5.0, 2: 3.0, 3: 2.0, 4: 1.0}
DRAW_POINTS = 2.75


def find_uno_checkout(explicit=None):
    if explicit:
        cand = Path(explicit)
        if (cand / "src" / "triad_uno" / "protocol.py").exists():
            return cand
        raise SystemExit(f"--uno {explicit} is not a UNO checkout")
    env = os.environ.get("UNO_CHECKOUT")
    if env and (Path(env) / "src" / "triad_uno" / "protocol.py").exists():
        return Path(env)
    sibling = ENGINE_ROOT.parent / "UNO"
    if (sibling / "src" / "triad_uno" / "protocol.py").exists():
        return sibling
    raise SystemExit("no UNO checkout found; pass --uno /path/to/UNO")


def git_sha(path):
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return "sha256:" + h.hexdigest()


def package_sha(package_dir):
    """Hash every source file in the agent package (sorted for stability)."""
    h = hashlib.sha256()
    for path in sorted(Path(package_dir).glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return "sha256:" + h.hexdigest()


def load_candidate(candidate_dir):
    root = Path(candidate_dir).resolve()
    manifest_path = root / "submission.json"
    if not manifest_path.is_file():
        raise SystemExit(f"candidate {root} has no submission.json")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as exc:
        raise SystemExit(f"candidate submission.json is not JSON: {exc}")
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
        target = (root / arg)
        resolved.append(str(target) if target.exists() else arg)
    entry_target = root / entrypoint[1] if len(entrypoint) > 1 else None
    if entry_target is not None and not entry_target.exists():
        raise SystemExit(f"candidate entrypoint target missing: {entrypoint[1]}")
    return root, manifest, resolved


def baseline_for(kind, seat, rotation, game_seed):
    from triad_uno.baselines import HeuristicAgent, RandomAgent
    if kind == "random":
        return RandomAgent(game_seed * 10 + seat)
    if kind == "heuristic":
        return HeuristicAgent(game_seed * 10 + seat)
    if kind == "mixed":
        cls = RandomAgent if (seat + rotation) % 2 == 0 else HeuristicAgent
        return cls(game_seed * 10 + seat)
    raise ValueError(f"unknown opponent kind {kind!r}")


def run_benchmark(uno, candidate_dir, opponents, seed, blocks, report_path,
                  timeout, init_timeout, max_turns):
    sys.path.insert(0, str(uno / "src"))
    from triad_uno.engine import GameConfig
    from triad_uno.local_runner import run_protocol_game

    candidate_root, manifest, candidate_cmd = load_candidate(candidate_dir)
    benchmark_cmd = [sys.executable, str(BENCHMARK_AGENT)]
    config = GameConfig(max_turns=max_turns)
    games_out = []
    block_rows = []

    for block in range(blocks):
        block_seed = seed + block
        block_points = []
        for rotation in range(4):
            candidate_seat = rotation  # cyclic seat rotation, same setup
            game_id = f"bench-b{block}-r{rotation}"
            agent_cmds = {candidate_seat: candidate_cmd}
            baselines = {}
            if opponents == "benchmark":
                for s in range(4):
                    if s != candidate_seat:
                        agent_cmds[s] = benchmark_cmd
            else:
                for s in range(4):
                    if s != candidate_seat:
                        baselines[s] = baseline_for(opponents, s, rotation,
                                                    block_seed)
            _, info = run_protocol_game(
                block_seed, agent_cmds, baselines, config, timeout=timeout,
                init_timeout=init_timeout, game_id=game_id,
                agent_cwds={s: (str(candidate_root) if s == candidate_seat
                                else str(ENGINE_ROOT))
                            for s in agent_cmds})
            outcome = info["outcome"]
            placements = outcome["placements"]
            if outcome["is_draw"]:
                placement, points = None, DRAW_POINTS
            else:
                placement = placements.index(candidate_seat) + 1
                points = POINTS[placement]
            # Candidate-only fault/fallback/restart accounting.
            cand_faults = [f for f in info["faults"]
                           if f["seat"] == candidate_seat]
            cand_fb = info["fallbacks"].get(candidate_seat, 0)
            cand_rs = info["restarts"].get(candidate_seat, 0)
            cand_lat = info["latencies"].get(candidate_seat, [])
            games_out.append({
                "block": block, "rotation": rotation, "game_id": game_id,
                "seed": block_seed, "candidate_seat": candidate_seat,
                "opponents": opponents, "placements": placements,
                "is_draw": outcome["is_draw"],
                "candidate_placement": placement, "points": points,
                "turns": info["turns"], "fallbacks": cand_fb,
                "restarts": cand_rs, "faults": cand_faults,
                "latency_mean_ms": (statistics.fmean(cand_lat) * 1000
                                    if cand_lat else 0.0),
                "latency_max_ms": (max(cand_lat) * 1000 if cand_lat else 0.0),
                "decisions": info["decisions"].get(candidate_seat, 0),
            })
            block_points.append(points)
            print(f"  block {block} rotation {rotation} (seat {candidate_seat}): "
                  f"placement={placement} points={points} turns={info['turns']} "
                  f"fb={cand_fb} rs={cand_rs} faults={len(cand_faults)}", flush=True)
        block_rows.append({"block": block, "seed": block_seed,
                           "mean_points": statistics.fmean(block_points)})

    return games_out, block_rows, candidate_root, manifest, candidate_cmd


def summarize(games_out, block_rows):
    points = [g["points"] for g in games_out]
    placement_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    draws = 0
    for g in games_out:
        if g["is_draw"]:
            draws += 1
        else:
            placement_counts[g["candidate_placement"]] += 1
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
        "block_sem_points": ((statistics.stdev(block_means) / (len(block_means) ** 0.5))
                             if len(block_means) > 1 else 0.0),
        "latency_mean_ms": statistics.fmean(lat_all) if lat_all else 0.0,
        "latency_max_ms": max((g["latency_max_ms"] for g in games_out),
                              default=0.0),
        "total_fallbacks": sum(g["fallbacks"] for g in games_out),
        "total_restarts": sum(g["restarts"] for g in games_out),
        "total_faults": sum(len(g["faults"]) for g in games_out),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="unoEngine organizer benchmark")
    ap.add_argument("--uno", default=None, help="UNO engine checkout path")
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
    games_out, block_rows, candidate_root, manifest, candidate_cmd = run_benchmark(
        uno, args.candidate, args.opponents, args.seed, args.blocks,
        args.report, args.timeout, args.init_timeout, args.max_turns)
    summary = summarize(games_out, block_rows)
    report = {
        "tool": "unoEngine benchmark",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - started,
        "revisions": {
            "uno_checkout": str(uno),
            "uno_git_sha": git_sha(uno),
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
    dest.write_text(json.dumps(report, indent=2))
    print(f"benchmark: {summary['games']} games, mean_points={summary['mean_points']:.3f} "
          f"(block sem={summary['block_sem_points']:.3f}), draws={summary['draws']}, "
          f"fallbacks={summary['total_fallbacks']}, faults={summary['total_faults']}")
    print(f"benchmark: report -> {dest}")
    return 0 if summary["total_fallbacks"] == 0 and summary["total_faults"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
