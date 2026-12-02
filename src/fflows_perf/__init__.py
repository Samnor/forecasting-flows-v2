"""Performance track: the best forecaster we know how to build now, without replication limits.

``fflows`` is the Nov 2026 study (the V1 replication and the round 1-2 models). Its results,
checkpoints and docs depend on that code staying as it is, so it is frozen: bug fixes only.
This package is where the foundations may change. The rules that keep the two apart:

- ``fflows`` never imports from ``fflows_perf``.
- ``fflows_perf`` imports only the shared, model-free parts of ``fflows``: ``data``,
  ``metrics``, ``stats``, ``postprocess`` and ``profiling``. Model and training code is its own,
  so changing it here cannot change a study result.
- ``tests/test_perf.py`` enforces both.

What differs from the study models, and the evidence for each choice: docs/perf-track.md.
"""

__version__ = "0.1.0"
