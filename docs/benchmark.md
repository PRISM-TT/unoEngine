# Organizer benchmark: command, reports, and packaging

`tools/benchmark.py` measures a candidate submission in four-game rotation
blocks. It needs a UNO engine checkout (organizer tooling dependency -- the
benchmark agent itself never imports it).

## Command

```sh
python3 tools/benchmark.py --uno /path/to/UNO --candidate /path/to/agent \
    --opponents benchmark --seed 1 --blocks 25 --report reports/run.json
```

| Flag | Meaning (default) |
|---|---|
| `--uno` | UNO checkout path (else `$UNO_CHECKOUT`, else sibling `../UNO`) |
| `--candidate` | candidate submission directory (required): `submission.json` + `src/` |
| `--opponents` | `benchmark` (three benchmark instances), `random`, `heuristic`, `mixed` |
| `--seed` | first block seed (`1`); block `b` uses seed `seed + b` |
| `--blocks` | rotation blocks (`25`); each block = 4 games, one per candidate seat |
| `--report` | JSON destination (default `reports/benchmark-<opp>-seed<S>-b<N>.json`) |
| `--timeout` / `--init-timeout` / `--max-turns` | `5.0` / `20.0` / `1000` |

Defaults measure a candidate over **25 four-game blocks against three
benchmark instances**. Each block reuses its setup seed across the four
cyclic seat rotations of the candidate, and every game starts fresh agent
processes. The candidate and the benchmark run as subprocesses through the
same protocol; `random` / `heuristic` / `mixed` fill the other seats with
the checkout's in-process baselines (used to measure the benchmark itself).

The command resolves the candidate's manifest entrypoint (relative targets
against the candidate directory, `python` to the current interpreter) and
records it. Each subprocess runs with its submission directory as its
working directory, so relative configuration or weight paths resolve exactly
as they do inside the container (`WORKDIR /app`). Exit code is 0 when the
candidate caused zero fallbacks and zero faults, 2 otherwise. Measuring the benchmark itself:

```sh
python3 tools/benchmark.py --uno /path/to/UNO --candidate . \
    --opponents random --seed 1 --blocks 100 --report reports/bench-vs-random.json
python3 tools/benchmark.py --uno /path/to/UNO --candidate . \
    --opponents heuristic --seed 1 --blocks 100 --report reports/bench-vs-heuristic.json
```

## Report contents

- `summary`: games, placement distribution (candidate 1st/2nd/3rd/4th),
  mean `5/3/2/1` points, draws (2.75), latency mean/max, total faults /
  fallbacks / restarts, and block-level uncertainty (mean, stdev, and
  standard error of per-block mean points -- blocks share a setup, so
  uncertainty is measured across them, not across games).
- `blocks`: per-block seed and mean points.
- `games`: per-game seed, seats, placements, points, turns, candidate
  fallbacks/restarts/faults, latency, and decision counts.
- `revisions`: UNO checkout path + git SHA, benchmark agent file hash,
  candidate git SHA (when the candidate directory is a checkout).
- `commands`, `candidate` manifest, and full `configuration`.

## Organizer packaging (URL + SHA to runnable submission)

Participants submit a repository URL plus a full commit SHA. Package it for
the existing submission pipeline without any automatic GitHub ingestion:

1. `git clone <url> submission && cd submission`.
2. `git checkout <full-sha>` (detached HEAD; fails closed on mismatch).
3. `git status --porcelain` must be empty -- the tree must equal the commit.
4. Verify the required files at the archive root: `submission.json`,
   `Dockerfile`, `src/`, dependency declaration, `README.md`,
   `provenance.md` (plus `weights/` when declared).
5. Validate the manifest (game `triad-uno-v1`, protocol `1.0`, entrypoint
   argv with an in-archive target, execution `cpu|gpu`, language).
6. Zip/tar the tree excluding `.git/` and submit the archive through the
   existing pipeline (safe extraction, manifest checks, disposable build,
   handshake, fixtures, baseline games with zero fallbacks, restart test,
   resource checks).

`tools/benchmark.py --candidate <dir>` accepts exactly such a checked-out
tree (or the benchmark repo itself via `--candidate .`) for pre-pipeline
strength measurement.
