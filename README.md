# Event runtime update (2026-10-11)

Images now follow the runtime 2 contract (UID 10000, exec ENTRYPOINT, resource/SDK labels). See [organizer RUNNING.md](../UNO/RUNNING.md). The walkthroughs below use four players/seven cards as defaults; the runtime supports configuration.

# unoEngine — private benchmark agent + organizer testing tools

Private organizer repository (not a participant entry). Two parts:

- **Benchmark agent** (`src/`): a Python submission-style agent for Triad
  UNO v1 (protocol 1.0) built on the standard library only -- no ML, no
  network, no organizer-repository imports at runtime. Public-history card
  counting with recycling, draw-inference absence tracking, hypergeometric
  opponent estimates, and a fixed deterministic heuristic. Strategy:
  `STRATEGY.md`. Entrypoint: `python src/benchmark_agent.py`.
- **Organizer tools** (`tools/`): `benchmark.py` measures a candidate
  submission in four-game rotation blocks against the benchmark (default 25
  blocks vs three benchmark instances) or against random / heuristic / mixed
  baselines. Needs a UNO engine checkout via `--uno`. See
  `docs/benchmark.md`.
- **Example agents** (`examples/`): reference protocol agents (counter,
  heuristic, random, torch, node) using the hook API; benchmark any of them
  as a candidate with `tools/benchmark.py`.

Layout: `submission.json`, `Dockerfile`, `requirements.txt`, `provenance.md`
(package the agent exactly like a participant submission); `tests/` (run
with `python3 -m unittest discover -s tests`); `docs/` (benchmark command,
training, organizer packaging, published measurements); `examples/`
(reference agents); `reports/` (generated JSON).

## Bundled local evaluator

Run `python3 tools/local_match.py --games 3` for protocol self-play without
a separate evaluator checkout. See [local testing](docs/local-testing.md) for
baselines, training, validation and snapshot provenance.
