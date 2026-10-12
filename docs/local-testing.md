# Local testing and self-play

The bundled `local_evaluator/` contains the authoritative UNO rules,
filtered observations, simulator, simple opponents and protocol runner. Python
3.11+ is sufficient; no evaluator checkout, server or third-party package is needed.
Run these commands from this repository's root:

```sh
python3 tools/local_match.py --games 3
python3 tools/local_match.py --baseline-only --games 10
python3 tools/local_match.py --candidate /path/to/submission --games 3
python3 tools/local_match.py --games 3 --report reports/local.json
python3 tools/local_match.py --restart-test --games 3
python3 tools/local_match.py --players 5 --initial-hand-size 6 --games 3
```

Default matches launch an independent instance of the candidate in every seat;
this is full-game self-play through the submission protocol. `--baseline-only`
runs heuristic opponents in process for fast simulation. `--cmd` overrides the
candidate manifest's entrypoint, including other languages. Relative files and
weights resolve from the candidate directory. `--seed`, `--max-turns` and
`--timeout` control the run. Any fault or fallback returns exit status 2; status
0 means the protocol run passed, including games ending at the turn cap. This
checks correctness, not competitive strength. Local subprocesses are trusted
code and do not enforce Docker, RAM, CPU, GPU or production network restrictions.
Validate your container separately before submission.

UNO supports 2–10 players and configurable initial hands, with one fixed deck.
The player/hand configuration is validated before subprocesses start. There is
no UNO deck-count option. Docker event scoring and resource admission are defined
by the organizer's RUNNING.md, rather than this trusted local test tool.

For training, expose the bundled package from the repository root:

```sh
export PYTHONPATH="$PWD/local_evaluator/src"
```

Use `triad_uno.simulator.run_game` with four agents implementing
`select(observation) -> action_id`.
The simulator uses the same transition and observation code as evaluation.
Use only the filtered observation in your policy; full simulator state is for
local training/debugging. Submitted agents must run without `local_evaluator`.
The directory is outside `src/` and is not copied by the submission Dockerfile.

`local_evaluator/VENDOR.json` pins the upstream revision and source/bundle hashes.
Organizers can refresh and verify the allowlisted snapshot with:

```sh
python3 tools/vendor_local_evaluator.py /path/to/UNO
python3 tools/vendor_local_evaluator.py /path/to/UNO --check
python3 -m unittest discover -s tests -p test_local_evaluator.py
```

Refresh both the SDK and its derived benchmark repo from the same clean upstream
revision. Do not hand-edit bundled rules. The snapshot excludes organizer portal,
submission storage, scheduling and deployment modules. Shared transport retains
its upstream cleanup behavior; the local tool uses subprocesses only.
