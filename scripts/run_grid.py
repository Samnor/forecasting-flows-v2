"""Run a named grid of fflows-train configurations in parallel worker processes (resumable:
runs whose results.json exists are skipped).

    python scripts/run_grid.py v1_exp1 --workers 3
    python scripts/run_grid.py v1_exp1 --dry-run
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from fflows.train import Config, run_name

# Model presets: V1 names -> fflows config overrides.
# LSTM hyper-parameters follow Salinas et al. 2019 (2 layers x 40 cells), as Rasul et al. did.
REFORMER = {"bucket_size": 12, "n_hashes": 4}
MODELS = {
    "lstm_maf": {"backbone": "lstm", "d_model": 40, "num_layers": 2},
    "tmaf": {"backbone": "transformer"},
    # RMAF: reversible layers + LSH attention (V1's Reformer-MAF)
    "rmaf": {"backbone": "reformer", "backbone_kw": REFORMER},
    # V1's "LSH Transformer MAF": LSH attention, ordinary (non-reversible) residuals
    "lsh_tmaf": {"backbone": "reformer", "backbone_kw": {**REFORMER, "reverse_thres": 10**9}},
    # V1 Exp 2: reversible residuals with LSH switched off (full shared-QK attention)
    "rmaf_full": {"backbone": "reformer", "backbone_kw": {**REFORMER, "use_full_attn": True}},
    # ---- V2 candidates ----
    "tmaf_jit": {"backbone": "transformer", "jitter": 0.05},  # MAF + dequantisation noise
    "tmaf_fm": {"backbone": "transformer", "head": "flow_matching"},
    "ssd_fm": {"backbone": "ssd", "num_heads": 4, "head": "flow_matching"},
    "tmaf_fm_c168": {"backbone": "transformer", "head": "flow_matching", "context": 168},
    "ssd_fm_c168": {"backbone": "ssd", "num_heads": 4, "head": "flow_matching", "context": 168},
    "tmaf_fm_asinh": {"backbone": "transformer", "head": "flow_matching", "transform": "asinh"},
    "ssd_fm_asinh": {"backbone": "ssd", "num_heads": 4, "head": "flow_matching", "transform": "asinh"},
    "tmaf_asinh": {"backbone": "transformer", "transform": "asinh"},  # MAF in asinh space
    # ---- V2 round 2: energy-score head, whole-horizon series-token models ----
    "tmaf_es": {"backbone": "transformer", "head": "energy"},
    "hz_fm": {"backbone": "series", "head": "flow_matching", "d_model": 64, "num_heads": 4},
    "hz_fm_asinh": {"backbone": "series", "head": "flow_matching", "d_model": 64, "num_heads": 4,
                    "transform": "asinh"},
    "hz_es": {"backbone": "series", "head": "energy", "d_model": 64, "num_heads": 4},
    # ---- E4: whole-horizon models on top of cached Chronos-2 quantiles (scripts/cache_chronos.py)
    "hz_fm_asinh_c2": {"backbone": "series", "head": "flow_matching", "d_model": 64, "num_heads": 4,
                       "transform": "asinh", "chronos_cache": "data/chronos2/{dataset}_c2048.npz"},
    "hz_es_asinh_c2": {"backbone": "series", "head": "energy", "d_model": 64, "num_heads": 4,
                       "transform": "asinh", "chronos_cache": "data/chronos2/{dataset}_c2048.npz"},
}


def _preset(name: str, dataset: str) -> dict:
    return {k: v.format(dataset=dataset) if isinstance(v, str) and "{dataset}" in v else v
            for k, v in MODELS[name].items()}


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
    elif name == "v2":  # new heads / backbones / longer context
        for ds, m, seed in itertools.product(
                ["solar", "electricity"],
                ["tmaf_jit", "tmaf_fm", "ssd_fm", "tmaf_fm_c168", "ssd_fm_c168"], range(3)):
            out.append(Config(dataset=ds, seed=seed, tag=m, out="runs/v2", **MODELS[m]))
    elif name == "v2b":  # asinh-stabilised variants (after v2 showed FM failing on Electricity)
        for ds, m, seed in itertools.product(["solar", "electricity"],
                                             ["tmaf_fm_asinh", "ssd_fm_asinh", "tmaf_asinh"], range(3)):
            out.append(Config(dataset=ds, seed=seed, tag=m, out="runs/v2", **MODELS[m]))
    elif name == "confirm10":  # extend the best models to 10 seeds (earlier seeds are reused)
        for ds, m, d in [("solar", "tmaf_fm", "runs/v2"), ("solar", "tmaf_fm_asinh", "runs/v2"),
                         ("solar", "tmaf_jit", "runs/v2"), ("solar", "ssd_fm", "runs/v2"),
                         ("electricity", "tmaf", "runs/v1_exp1"),
                         ("electricity", "tmaf_jit", "runs/v2")]:
            for seed in range(10):
                out.append(Config(dataset=ds, seed=seed, tag=m, out=d, **MODELS[m]))
    elif name == "v3":  # energy-score head and whole-horizon models, first pass
        for ds, m, seed in itertools.product(["solar", "electricity"],
                                             ["tmaf_es", "hz_fm", "hz_fm_asinh", "hz_es"], range(3)):
            out.append(Config(dataset=ds, seed=seed, tag=m, out="runs/v3", **MODELS[m]))
    elif name == "confirm10_v3":  # v3 winners to 10 seeds (seeds 0-2 reused from v3)
        for ds, m, seed in itertools.product(["solar", "electricity"], ["tmaf_es", "hz_fm_asinh"],
                                             range(10)):
            out.append(Config(dataset=ds, seed=seed, tag=m, out="runs/v3", **MODELS[m]))
    elif name == "rerun10":  # every 10-seed model again, with samples + per-window scores (metrics v2)
        for ds, m in [("solar", "tmaf_es"), ("solar", "tmaf_fm"), ("solar", "tmaf_fm_asinh"),
                      ("solar", "ssd_fm"), ("solar", "tmaf_jit"), ("solar", "hz_fm_asinh"),
                      ("electricity", "hz_fm_asinh"), ("electricity", "tmaf_es"),
                      ("electricity", "tmaf"), ("electricity", "tmaf_jit")]:
            for seed in range(10):
                out.append(Config(dataset=ds, seed=seed, tag=m, out="runs/rerun10", **MODELS[m]))
    elif name == "e4":  # Chronos-2 marginals + learned joint distribution, 10 seeds
        for ds, m, seed in itertools.product(["solar", "electricity"],
                                             ["hz_fm_asinh_c2", "hz_es_asinh_c2"], range(10)):
            out.append(Config(dataset=ds, seed=seed, tag=m, out="runs/e4", **_preset(m, ds)))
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


def _run_one(cfg: Config, device: str | None = None, threads: int | None = None) -> str:
    """Run one config unless done or claimed. Claiming is an atomic O_EXCL create of
    <run>/claim, so several pools (e.g. an MPS pool and a CPU pool) can share a grid.
    A run whose log.txt exists without a claim was started by an older runner: also skipped.
    Delete <run>/claim and log.txt to retry a crashed run."""
    d = Path(cfg.out) / run_name(cfg)
    if (d / "results.json").exists():
        return f"skip {d.name}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / "log.txt").exists() and not (d / "claim").exists():
        return f"busy {d.name}"
    try:
        os.close(os.open(d / "claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return f"busy {d.name}"
    args = _cli_args(cfg if device is None else replace(cfg, device=device))
    env = dict(os.environ)
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    with open(d / "log.txt", "w") as log:
        rc = subprocess.call([sys.executable, "-m", "fflows.train", *args], stdout=log,
                             stderr=subprocess.STDOUT, env=env)
    return f"{'ok  ' if rc == 0 else f'FAIL({rc})'} {d.name}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("grids", nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", help="override device for this pool (e.g. cpu)")
    p.add_argument("--threads", type=int, help="OMP/torch threads per run (CPU pools)")
    p.add_argument("--reverse", action="store_true", help="take runs from the end of the grid")
    p.add_argument("--only", nargs="+", help="keep only runs whose tag is one of these")
    p.add_argument("--datasets", nargs="+", help="keep only runs on these datasets")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    cfgs = [c for name in a.grids for c in grid(name)]
    if a.only:
        cfgs = [c for c in cfgs if c.tag in a.only]
    if a.datasets:
        cfgs = [c for c in cfgs if c.dataset in a.datasets]
    if a.reverse:
        cfgs = cfgs[::-1]
    if a.dry_run:
        for c in cfgs:
            print(run_name(c))
        print(len(cfgs), "runs")
        return
    with ThreadPoolExecutor(a.workers) as ex:
        runs = ex.map(lambda c: _run_one(c, a.device, a.threads), cfgs)
        for i, msg in enumerate(runs, 1):
            print(f"[{i}/{len(cfgs)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
