"""Aggregate runs/<grid>/*/results.json into a markdown table (mean ± s.e. over seeds, median,
and failure counts), grouped by dataset and model tag.

    python scripts/summarize.py runs/v1_exp1 runs/v2 --out results/summary.md

A run counts as *failed* if training/forecasting produced NaN/inf, or if any forecast sample
exploded beyond 100x the largest value in its window (V1 counted NaN/inf outputs).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ["crps_sum", "crps_marginal", "energy_score", "variogram_score"]


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("*/results.json")):
            r = json.loads(f.read_text())
            c = r["config"]
            rows.append({
                "grid": Path(d).name, "dataset": c["dataset"], "model": (c.get("tag") or c["backbone"])
                + (f" L{c['num_layers']}" if Path(d).name == "v1_exp2" else ""),
                "seed": c["seed"], "device": r.get("device", "?"), "failed": r["failed"] or bool(r.get("exploded")),
                "nan": r["failed"], "train_s": r["train"]["seconds"],
                "eval_s": r.get("eval", {}).get("seconds"), "params": r["num_params"],
                "act_mb": ((r.get("memory") or {}).get("activation_bytes") or np.nan) / 2**20,
                **{m: (r.get("metrics") or {}).get(m, np.nan) for m in METRICS},
            })
    return rows


def fmt(xs, digits=4):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if len(xs) == 0:
        return "–"
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}"
    return f"{xs.mean():.{digits}f} ± {xs.std(ddof=1) / np.sqrt(len(xs)):.{digits}f}"


def _mean(xs):
    xs = [x for x in xs if np.isfinite(x)]
    return f"{np.mean(xs):.4f}" if xs else "–"


def boot_ci(xs, reps=10000, seed=0):
    """Percentile bootstrap 95% CI of the mean over seeds (non-finite values dropped)."""
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if len(xs) < 2:
        return "–"
    rng = np.random.default_rng(seed)
    means = xs[rng.integers(0, len(xs), (reps, len(xs)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"[{lo:.4f}, {hi:.4f}]"


def wilson(k, n, z=1.96):
    """Wilson 95% interval for a failure rate k/n."""
    if n == 0:
        return "–"
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z / (1 + z * z / n) * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n))
    return f"{max(0, c - h):.0%}–{min(1, c + h):.0%}"


def confirm_table(rows, dataset, min_runs=10):
    """Headline table for models with >= min_runs seeds: bootstrap CIs and failure-rate CIs."""
    groups = defaultdict(list)
    for r in rows:
        if r["dataset"] == dataset:
            groups[r["model"]].append(r)
    lines = [f"### {dataset} (models with ≥{min_runs} seeds)", "",
             ("| model | runs | failed (95% CI) | CRPS-sum all runs, mean [95% CI] "
             "| CRPS-sum ok runs, mean [95% CI] | median | energy (ok) | variogram (ok) |"),
             "|---|---|---|---|---|---|---|---|"]
    for model, rs in sorted(groups.items()):
        if len(rs) < min_runs:
            continue
        ok = [r for r in rs if not r["failed"]]
        k = sum(r["failed"] for r in rs)
        cs, cok = [r["crps_sum"] for r in rs], [r["crps_sum"] for r in ok]
        lines.append(
            f"| {model} | {len(rs)} | {k} ({wilson(k, len(rs))}) "
            f"| {_mean(cs)} {boot_ci(cs)} | {_mean(cok)} {boot_ci(cok)} "
            f"| {np.nanmedian(cs):.4f} | {fmt([r['energy_score'] for r in ok], 3)} "
            f"| {fmt([r['variogram_score'] for r in ok], 4)} |")
    return "\n".join(lines)


def table(rows, dataset):
    groups = defaultdict(list)
    for r in rows:
        if r["dataset"] == dataset:
            groups[(r["grid"], r["model"])].append(r)
    lines = [f"### {dataset}", "",
             ("| grid | model | runs | failed | CRPS-sum (all) | CRPS-sum (ok runs) | median CRPS-sum "
              "| CRPS marginal (ok) | energy (ok) | variogram (ok) | act. MB | train s | device |"),
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (grid, model), rs in sorted(groups.items()):
        ok = [r for r in rs if not r["failed"]]
        cs = [r["crps_sum"] for r in rs]
        lines.append(
            f"| {grid} | {model} | {len(rs)} | {sum(r['failed'] for r in rs)} | {fmt(cs)} "
            f"| {fmt([r['crps_sum'] for r in ok])} | {np.nanmedian(cs):.4f} "
            f"| {fmt([r['crps_marginal'] for r in ok])} | {fmt([r['energy_score'] for r in ok], 3)} "
            f"| {fmt([r['variogram_score'] for r in ok], 4)} | {np.nanmean([r['act_mb'] for r in rs]):.0f} "
            f"| {np.mean([r['train_s'] for r in rs]):.0f} "
            f"| {'/'.join(sorted({r['device'] for r in rs}))} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out")
    a = p.parse_args()
    rows = load(a.dirs)
    dsets = sorted({r["dataset"] for r in rows})
    md = "\n\n".join([*(confirm_table(rows, ds) for ds in dsets), *(table(rows, ds) for ds in dsets)])
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md + "\n")
        (Path(a.out).with_suffix(".json")).write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
