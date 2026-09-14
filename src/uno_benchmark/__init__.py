"""unoEngine benchmark agent (standard library only).

Public-history card counting, finite-population opponent estimates, and a
fixed deterministic heuristic for Triad UNO v1. No ML, no network, no
organizer-repository imports at agent runtime.

- ``cards``: the 108-card face multiset.
- ``knowledge``: belief reconstruction from the full public history.
- ``probabilities``: hypergeometric opponent play/draw estimates.
- ``strategy``: ``select_action(observation, agent_state)``.
- ``adapter``: the newline-JSON lifecycle loop.
- ``protocol``: vendored wire helpers.
"""
