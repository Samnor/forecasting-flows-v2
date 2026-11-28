"""Run a named grid of fflows-train configurations in parallel worker processes (resumable:
runs whose results.json exists are skipped).

    python scripts/run_grid.py v1_exp1 --workers 3
    python scripts/run_grid.py v1_exp1 --dry-run
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fflows.train import Config, run_name

# Model presets: V1 names -> fflows config overrides.
# LSTM hyper-parameters follow Salinas et al. 2019 (2 layers x 40 cells), as Rasul et al. did.
REFORMER = {"bucket_size": 12, "n_hashes": 4}
MODELS = {
    "lstm_maf": dict(backbone="lstm", d_model=40, num_layers=2),
    "tmaf": dict(backbone="transformer"),
    # RMAF: reversible layers + LSH attention (V1's Reformer-MAF)
    "rmaf": dict(backbone="reformer", backbone_kw=REFORMER),
    # V1's "LSH Transformer MAF": LSH attention, ordinary (non-reversible) residuals
    "lsh_tmaf": dict(backbone="reformer", backbone_kw={**REFORMER, "reverse_thres": 10**9}),
    # V1 Exp 2: reversible residuals with LSH switched off (full shared-QK attention)
    "rmaf_full": dict(backbone="reformer", backbone_kw={**REFORMER, "use_full_attn": True}),
}


def grid(name: str) -> list[Config]:
    out = []
    if name == "v1_exp1":  # V1 Table 3: CRPS-sum benchmark
        for ds, m, seed in itertools.product(["solar", "electricity"],
                                             ["lstm_maf", "tmaf", "rmaf", "lsh_tmaf"], range(5)):
            out.append(Config(dataset=ds, seed=seed, tag=m, out="runs/v1_exp1", **MODELS[m]))
    elif name == "v1_exp2":  # V1 Table 5: layer count x reversibility, fixed epochs, Electricity
        for m, layers, seed in itertools.product(["tmaf", "rmaf_full"], [3, 6], range(5)):
            out.append(Config(dataset="electricity", seed=seed, tag=m, epochs=20,
                              out="runs/v1_exp2", **{**MODELS[m], "num_layers": layers}))
    else:
        raise SystemExit(f"unknown grid {name!r}")
    return out


def _cli_args(cfg: Config) -> list[str]:
    args = []
    for k, v in vars(cfg).items():
        flag = f"--{k.replace('_', '-')}"
        if isinstance(v, dict):
            args += [flag, json.dumps(v)]
        elif isinstance(v, list):
            args += [flag, *map(str, v)]
        else:
            args += [flag, str(v)]
    return args


def _run_one(cfg: Config) -> str:
    d = Path(cfg.out) / run_name(cfg)
    if (d / "results.json").exists():
        return f"skip {d.name}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "fflows.train", *_cli_args(cfg)]
    with open(d / "log.txt", "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    return f"{'ok  ' if rc == 0 else f'FAIL({rc})'} {d.name}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("grid")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    cfgs = grid(a.grid)
    if a.dry_run:
        for c in cfgs:
            print(run_name(c))
        print(len(cfgs), "runs")
        return
    with ThreadPoolExecutor(a.workers) as ex:
        for i, msg in enumerate(ex.map(_run_one, cfgs), 1):
            print(f"[{i}/{len(cfgs)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
