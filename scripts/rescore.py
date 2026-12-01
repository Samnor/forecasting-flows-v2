"""Re-score saved forecasts with a post-processing step, without retraining.

    python scripts/rescore.py runs/rerun10 --out runs/rerun10_clip0 --clip-min 0

For each run directory with ``forecasts.npz`` it writes ``<out>/<run>/results.json`` holding the
original config (plus ``postprocess``), the recomputed ``metrics`` and ``per_window`` scores, so
``scripts/compare.py`` and ``scripts/summarize.py`` work on the output unchanged. Samples are not
copied. ``--clip-min 0`` clips samples at zero: Solar power and electricity load cannot be
negative, and about half of the Solar test steps are night, where the target is exactly 0.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fflows.metrics import METRICS_VERSION, aggregate_windows, per_window_scores


def rescore(job):
    run, out, clip_min = job
    r = json.loads((run / "results.json").read_text())
    z = np.load(run / "forecasts.npz")
    samples = z["samples"]
    if clip_min is not None:
        samples = np.maximum(samples, clip_min)
    pw = per_window_scores(list(z["targets"]), list(samples), list(z["scales"]))
    res = {"config": {**r["config"], "postprocess": {"clip_min": clip_min}},
           "metrics": aggregate_windows(pw), "metrics_version": METRICS_VERSION, "per_window": pw,
           "source": str(run)}
    d = out / run.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(res, indent=1))
    return run.name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--clip-min", type=float)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    out = Path(a.out)
    jobs = [(f.parent, out, a.clip_min) for d in a.dirs for f in sorted(Path(d).glob("*/forecasts.npz"))]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, name in enumerate(ex.map(rescore, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name}", flush=True)


if __name__ == "__main__":
    main()
