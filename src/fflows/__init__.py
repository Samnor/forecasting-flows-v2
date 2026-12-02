"""fflows: conditioned-flow probabilistic forecasting, V2.

This package is the Nov 2026 study: the V1 replication and the round 1-2 models. The results in
docs/results-2026-11.md and the saved checkpoints depend on its model and training code, so
that code is frozen (bug fixes only). New modelling work goes in ``fflows_perf``, which may
import ``data``, ``metrics``, ``stats``, ``postprocess`` and ``profiling`` from here and nothing
else. This package never imports ``fflows_perf``.
"""

__version__ = "0.1.0"
