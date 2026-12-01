"""Re-score saved forecasts with a post-processing step, without retraining.

    python scripts/rescore.py runs/rerun10 --out runs/rerun10_clip0 --clip-min 0

For each run directory with ``forecasts.npz`` it writes ``<out>/<run>/results.json`` holding the
original config (plus ``postprocess``), the recomputed ``metrics`` and ``per_window`` scores, so
``scripts/compare.py`` and ``scripts/summarize.py`` work on the output unchanged. Samples are not
copied. ``--clip-min 0`` clips samples at zero: Solar power and electricity load cannot be
negative, and about half of the Solar test steps are night, where the target is exactly 0.
``--zero-gate-days 7`` applies ``fflows.postprocess.zero_gate`` (structural zeros from each test
window's history; the dataset is loaded to get it). ``--tag-suffix`` renames the tag so that
original and re-scored runs can be compared in one ``compare.py`` spec.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fflows.data import load_dataset
from fflows.metrics import METRICS_VERSION, aggregate_windows, per_window_scores
from fflows.postprocess import apply_zero_gate, zero_gate

_DATA = {}


def gates(dataset: str, days: int) -> list[np.ndarray]:
    """Zero-gate masks [H, N] for each test window of a dataset (cached per process)."""
    if (dataset, days) not in _DATA:
        ds = load_dataset(dataset)
        _DATA[dataset, days] = [zero_gate(w[: -ds.horizon], ds.horizon, ds.periods[0], days)
                                for w in ds.test_windows], [w[-ds.horizon :] for w in ds.test_windows]
    return _DATA[dataset, days]


def rescore(job):
    run, out, clip_min, gate_days, suffix = job
    r = json.loads((run / "results.json").read_text())
    z = np.load(run / "forecasts.npz")
    samples, targets = z["samples"], z["targets"]
    post = {"clip_min": clip_min, "zero_gate_days": gate_days}
    if gate_days:
        masks, truth = gates(r["config"]["dataset"], gate_days)
        assert all(np.allclose(t, y) for t, y in zip(targets, truth)), "saved targets differ"
        samples = np.stack([apply_zero_gate(s, m) for s, m in zip(samples, masks)])
        post["gated_cells"] = float(np.mean(masks))
        post["gated_nonzero_truth"] = int(sum((m & (y != 0)).sum() for m, y in zip(masks, truth)))
        post["zero_truth_gated"] = float(sum((m & (y == 0)).sum() for m, y in zip(masks, truth))
                                         / max(1, sum((y == 0).sum() for y in truth)))
    if clip_min is not None:
        samples = np.maximum(samples, clip_min)
    pw = per_window_scores(list(targets), list(samples), list(z["scales"]))
    tag = (r["config"].get("tag") or r["config"]["backbone"]) + suffix
    res = {"config": {**r["config"], "tag": tag, "postprocess": post},
           "metrics": aggregate_windows(pw), "metrics_version": METRICS_VERSION, "per_window": pw,
           "failed": r.get("failed", False), "exploded": r.get("exploded", False),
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
    p.add_argument("--zero-gate-days", type=int, default=0)
    p.add_argument("--tag-suffix", default="")
    p.add_argument("--dataset", help="only runs of this dataset")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    out = Path(a.out)
    jobs = [(f.parent, out, a.clip_min, a.zero_gate_days, a.tag_suffix)
            for d in a.dirs for f in sorted(Path(d).glob("*/forecasts.npz"))
            if not a.dataset or f.parent.name.startswith(a.dataset + "_")]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, name in enumerate(ex.map(rescore, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name}", flush=True)


if __name__ == "__main__":
    main()
