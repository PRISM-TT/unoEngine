# Published measurements

How to reproduce every number below: run the listed command from this
repository with the UNO checkout at revision
`b7f4fac17c2846beb64d4aa496fd7eb55a962019`. Full per-game data, seeds,
commands, and configuration live in `reports/*.json`. Points use the event
scale (5/3/2/1, draw 2.75); par over four symmetric seats is 2.75.
Uncertainty is the standard error across rotation blocks (blocks share one
setup, so blocks -- not games -- are the independent unit).

## Benchmark vs random opponents (100 rotation blocks, 400 games)

```sh
python3 tools/benchmark.py --uno /path/to/UNO --candidate . \
    --opponents random --seed 1 --blocks 100 \
    --report reports/bench-vs-random.json
```

| Measure | Value |
|---|---|
| Games / blocks | 400 / 100 |
| Candidate placements (1st/2nd/3rd/4th) | 140 / 95 / 104 / 61 |
| Draws | 0 |
| Mean points | 3.135 (block SEM 0.076) |
| Candidate fallbacks / faults / restarts | 0 / 0 / 0 |
| Candidate latency mean / max | 0.23 ms / 2.2 ms |

## Benchmark vs heuristic opponents (100 rotation blocks, 400 games)

```sh
python3 tools/benchmark.py --uno /path/to/UNO --candidate . \
    --opponents heuristic --seed 1 --blocks 100 \
    --report reports/bench-vs-heuristic.json
```

| Measure | Value |
|---|---|
| Games / blocks | 400 / 100 |
| Candidate placements (1st/2nd/3rd/4th) | 98 / 103 / 101 / 98 |
| Draws | 0 |
| Mean points | 2.748 (block SEM 0.069) |
| Candidate fallbacks / faults / restarts | 0 / 0 / 0 |
| Candidate latency mean / max | 0.20 ms / 1.4 ms |

## SDK starter vs three benchmark instances (25 blocks, 100 games)

```sh
python3 tools/benchmark.py --uno /path/to/UNO --candidate /path/to/unoSDK \
    --opponents benchmark --seed 1 --blocks 25 \
    --report reports/bench-sdk-vs-benchmark.json
```

| Measure | Value |
|---|---|
| Games / blocks | 100 / 25 |
| Candidate placements (1st/2nd/3rd/4th) | 25 / 20 / 33 / 22 |
| Draws | 0 |
| Mean points | 2.730 (block SEM 0.141) |
| Candidate fallbacks / faults / restarts | 0 / 0 / 0 |
| Candidate latency mean / max | 0.19 ms / 2.0 ms |

## Reading these numbers

- The harness itself is the result: 900 games across the three runs with
  zero candidate faults, zero fallbacks, and zero restarts, in every seat,
  through the same subprocess protocol evaluation uses.
- Against the existing heuristic baseline the benchmark scores at par
  (2.748 ± 0.069 vs par 2.75) -- the intended calibration for a reference
  opponent: it punishes weak play (see the random-baseline run) without
  pretending to be optimal. No strength advantage over any opponent is
  asserted beyond the reported means and standard errors.
- Docker image builds and containerized games are outstanding: the Docker
  daemon in this environment cannot currently build images (disk pressure),
  so container execution is unverified here. See the acceptance notes in the
  task record.
