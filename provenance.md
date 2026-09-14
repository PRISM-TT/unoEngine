# Provenance (benchmark agent)

- Owner: event organizers (private benchmark, not a participant entry)
- Repository: private organizer repository `unoEngine`
- Language / framework: Python (standard library only)
- Third-party libraries: none
- Pretrained models / weights: none
- External data: none
- Vendored organizer components: `src/uno_benchmark/protocol.py` from the
  UNO engine checkout recorded in `src/uno_benchmark/VENDOR.json`
  (protocol 1.0, wire helpers only; no engine/game-logic code is copied --
  all beliefs are reconstructed from public observations).
- Strategy: documented in `STRATEGY.md`; fixed deterministic heuristic, no
  learning, no per-game state.
