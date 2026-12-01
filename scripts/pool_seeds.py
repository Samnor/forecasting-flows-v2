"""Seed pooling and calibration summary from saved forecasts (improvements review §4, item 1).

    python scripts/pool_seeds.py runs/rerun10 --out results/pooled.md

For every (dataset, model) whose runs saved ``forecasts.npz``:
- **mean of seeds**: the metrics of each seed's own forecast, averaged over seeds (what the
  10-seed tables report);
- **pooled**: one forecast made of S / k samples from each of the k seeds (samples within a run
  are i.i.d., so the first S / k are a random subset), scored as a single S-sample forecast.
  CRPS and the energy score are convex in the forecast distribution, so for those the mixture
  scores no worse than the average seed in expectation; the variogram score has no such
  guarantee.
- pooled-forecast calibration: 50% / 90% coverage for each cell and for the across-series
  sum, and the pooled PIT histogram of the sum.
Seeds with non-finite samples are left out of the pool and counted. ``--clip-min 0`` clips the
samples at zero, and ``--zero-gate-days 7`` applies the zero gate, before scoring (see ``scripts/rescore.py``); per-seed means then come from the
re-scored copies when ``--seed-dirs`` points at them.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fflows.metrics import aggregate_windows, per_window_scores, pit_histograms
from fflows.postprocess import apply_zero_gate, dataset_zero_gates

SHOW = ["crps_sum", "crps_marginal", "energy_score", "energy_score_path", "variogram_score",
        "variogram_temporal"]


def load(dirs):
    groups = defaultdict(list)
    for d in dirs:
        for f in sorted(Path(d).glob("*/forecasts.npz")):
            r = json.loads((f.parent / "results.json").read_text())
            c = r["config"]
            groups[(c["dataset"], c.get("tag") or c["backbone"])].append((r, f))
    return groups


def pool(group, clip_min=None, seed_metrics=None, gate_days=0):
    finite = [(r, np.load(f)) for r, f in group]
    finite = [(r, z) for r, z in finite if np.isfinite(z["samples"]).all()]
    k = len(finite)
    S = finite[0][1]["samples"].shape[1]
    per = S // k
    samples = np.concatenate([z["samples"][:, :per] for _, z in finite], axis=1)  # [W, k*per, H, N]
    if gate_days:
        masks, _ = dataset_zero_gates(group[0][0]["config"]["dataset"], gate_days)
        samples = np.stack([apply_zero_gate(s, m) for s, m in zip(samples, masks)])
    if clip_min is not None:
        samples = np.maximum(samples, clip_min)
    z0 = finite[0][1]
    pw = per_window_scores(list(z0["targets"]), list(samples), list(z0["scales"]))
    seeds = [(seed_metrics or {}).get(Path(f).parent.name, r["metrics"]) for r, f in group
             if any(r is q for q, _ in finite)]
    return {"k": k, "excluded": len(group) - k, "samples": samples.shape[1],
            "pooled": aggregate_windows(pw), "pit": pit_histograms(pw),
            "seed_mean": {m: float(np.mean([s[m] for s in seeds])) for m in seeds[0]},
            "seed_sd": {m: float(np.std([s[m] for s in seeds], ddof=1)) for m in seeds[0]}}


def markdown(res):
    lines = []
    for ds in sorted({d for d, _ in res}):
        lines += [f"### {ds}", "", "Mean of seeds → pooled forecast (lower is better).", "",
                  "| model | seeds | " + " | ".join(SHOW) + " |", "|---|---|" + "---|" * len(SHOW)]
        for (d, m), r in sorted(res.items()):
            if d != ds:
                continue
            cells = [f"{r['seed_mean'][k]:.4g} → **{r['pooled'][k]:.4g}**" for k in SHOW]
            lines.append(f"| {m} | {r['k']} ({r['samples']} samples) | " + " | ".join(cells) + " |")
        lines += ["", ("Calibration of the pooled forecast (nominal 0.50 / 0.90), and the PIT "
                  "histogram of the sum in 10 bins (uniform = 0.10 each):"), "",
                  "| model | coverage, cells | coverage, sum | PIT of the sum |", "|---|---|---|---|"]
        for (d, m), r in sorted(res.items()):
            if d != ds:
                continue
            p = r["pooled"]
            lines.append(f"| {m} | {p['coverage_marginal_50']:.2f} / {p['coverage_marginal_90']:.2f} "
                         f"| {p['coverage_sum_50']:.2f} / {p['coverage_sum_90']:.2f} "
                         f"| {' '.join(f'{x:.2f}' for x in r['pit']['sum'])} |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out")
    p.add_argument("--clip-min", type=float)
    p.add_argument("--zero-gate-days", type=int, default=0)
    p.add_argument("--dataset", help="only this dataset")
    p.add_argument("--seed-dirs", nargs="*", default=[],
                   help="re-scored copies (scripts/rescore.py) to take per-seed metrics from")
    a = p.parse_args()
    seed_metrics = {f.parent.name: json.loads(f.read_text())["metrics"]
                    for d in a.seed_dirs for f in Path(d).glob("*/results.json")}
    res = {key: pool(g, a.clip_min, seed_metrics, a.zero_gate_days) for key, g in load(a.dirs).items()
           if not a.dataset or key[0] == a.dataset}
    md = markdown(res)
    print(md)
    if a.out:
        Path(a.out).write_text(md + "\n")
        Path(a.out).with_suffix(".json").write_text(
            json.dumps({f"{d}/{m}": r for (d, m), r in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    main()
