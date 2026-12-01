"""Pre-declared model comparisons with multiplicity control (improvements review §2.2).

    python scripts/compare.py --spec results/comparisons.json \
        --dirs runs/v1_exp1 runs/v2 runs/v3 --out results/comparisons.md

The spec is a JSON list of comparisons, each
    {"dataset": ..., "a": tag, "b": tag, "metric": ..., "test": "superiority" | "equivalence",
     "margin": float (equivalence only), "note": optional}
All metrics are lower-is-better. Per comparison it reports:
- seed means, a bootstrap 95% CI of the difference and P(A better);
- an exact two-sided permutation p-value on seed means, Holm-adjusted over all superiority
  comparisons in the spec (one family);
- for equivalence comparisons, a permutation TOST p-value for |difference| < margin;
- the minimum detectable difference at 80% power, and interquartile means;
- when every run has per-window scores (runs from 1 Dec 2026), the window-paired two-way
  bootstrap CI and the number of test windows A wins.
Runs whose metric is not finite (NaN/inf failures) are excluded and counted.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fflows.stats import boot_diff, holm, iqm, mde, permutation_test, tost, window_paired_bootstrap


def load(dirs):
    runs = defaultdict(list)
    for d in dirs:
        for f in sorted(Path(d).glob("*/results.json")):
            r = json.loads(f.read_text())
            c = r["config"]
            runs[(c["dataset"], c.get("tag") or c["backbone"])].append(r)
    return runs


def _values(rs, metric):
    vals = [(r.get("metrics") or {}).get(metric, np.nan) for r in rs]
    ok = [r for r, v in zip(rs, vals) if np.isfinite(v)]
    return np.array([v for v in vals if np.isfinite(v)]), ok, len(rs) - len(ok)


def compare(spec, runs, reps_window=2000):
    rows = []
    for c in spec:
        a, ra, xa = _values(runs[(c["dataset"], c["a"])], c["metric"])
        b, rb, xb = _values(runs[(c["dataset"], c["b"])], c["metric"])
        if len(a) < 2 or len(b) < 2:
            rows.append({**c, "error": f"too few runs ({len(a)} vs {len(b)})"})
            continue
        diff, lo, hi, p_better = boot_diff(a, b)
        row = {**c, "n_a": len(a), "n_b": len(b), "excluded": xa + xb,
               "mean_a": a.mean(), "mean_b": b.mean(), "iqm_a": iqm(a), "iqm_b": iqm(b),
               "diff": diff, "ci": (lo, hi), "p_better": p_better,
               "p_perm": permutation_test(a, b), "mde": mde(a, b)}
        if c.get("test") == "equivalence":
            row["p_tost"] = tost(a, b, c["margin"])
        if all("per_window" in r for r in ra + rb):
            pw = window_paired_bootstrap([r["per_window"] for r in ra], [r["per_window"] for r in rb],
                                         c["metric"], reps=reps_window)
            row["window"] = {"diff": pw[0], "ci": (pw[1], pw[2]), "p_better": pw[3],
                             "won": pw[4], "windows": pw[5]}
        rows.append(row)
    sup = [i for i, r in enumerate(rows) if "error" not in r and r.get("test", "superiority") == "superiority"]
    for i, p in zip(sup, holm([rows[i]["p_perm"] for i in sup])):
        rows[i]["p_holm"] = p
    return rows


def _f(x, d=4):
    return f"{x:.{d}g}" if abs(x) < 1e-3 else f"{x:.{d}f}"


def verdict(r, alpha=0.05):
    if r.get("test") == "equivalence":
        return (f"equivalent within ±{r['margin']:g}" if r["p_tost"] < alpha
                else f"not shown equivalent (±{r['margin']:g})")
    if r["p_holm"] < alpha:
        return "**A better**" if r["diff"] < 0 else "**B better**"
    return "unresolved"


def markdown(rows):
    lines = [("| # | dataset | metric | A | B | n | mean A | mean B | Δ = A − B [95% CI] | P(A better) "
             "| perm p | Holm p | TOST p | MDE (80%) | verdict | window-paired Δ [95% CI], wins |"),
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        if "error" in r:
            lines.append(f"| {i} | {r['dataset']} | {r['metric']} | {r['a']} | {r['b']} | {r['error']} "
                         "|  |  |  |  |  |  |  |  |  |  |")
            continue
        w = r.get("window")
        wtxt = (f"{_f(w['diff'])} [{_f(w['ci'][0])}, {_f(w['ci'][1])}], {w['won']}/{w['windows']}"
                if w else "– (no per-window scores)")
        cells = [i, r["dataset"], r["metric"], r["a"], r["b"], f"{r['n_a']}/{r['n_b']}",
                 _f(r["mean_a"]), _f(r["mean_b"]),
                 f"{_f(r['diff'])} [{_f(r['ci'][0])}, {_f(r['ci'][1])}]", f"{r['p_better']:.3f}",
                 f"{r['p_perm']:.4f}", f"{r['p_holm']:.4f}" if "p_holm" in r else "–",
                 f"{r['p_tost']:.4f}" if "p_tost" in r else "–", _f(r["mde"]), verdict(r), wtxt]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    n_sup = sum("p_holm" in r for r in rows)
    lines += ["", (f"Holm family: the {n_sup} superiority comparisons above. Excluded non-finite runs: "
              f"{sum(r.get('excluded', 0) for r in rows)}. Lower is better for every metric.")]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default="results/comparisons.json")
    p.add_argument("--dirs", nargs="+", default=["runs/v1_exp1", "runs/v2", "runs/v3"])
    p.add_argument("--out")
    p.add_argument("--window-reps", type=int, default=2000)
    a = p.parse_args()
    if a.out and Path(a.out).with_suffix(".json").resolve() == Path(a.spec).resolve():
        p.error("--out would overwrite the spec (it also writes <out>.json); choose another name")
    rows = compare(json.loads(Path(a.spec).read_text()), load(a.dirs), a.window_reps)
    md = markdown(rows)
    print(md)
    if a.out:
        Path(a.out).write_text(md + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
