"""Train + evaluate one configuration; writes results.json to the run directory.

    fflows-train --dataset synthetic --backbone transformer --head maf --epochs 2
    fflows-train --dataset electricity --backbone gated_deltanet --head flow_matching --seed 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .data import WindowSampler, eval_batch, load_dataset
from .metrics import all_metrics
from .model import FlowForecaster
from .profiling import measure, pick_device


@dataclass
class Config:
    dataset: str = "synthetic"
    backbone: str = "transformer"
    head: str = "maf"
    context: int = 48  # V1 conditioning range; E1 sweeps this up to 10^4+
    d_model: int = 128
    num_layers: int = 3
    num_heads: int = 4
    epochs: int = 20
    batches_per_epoch: int = 100
    batch_size: int = 32
    lr: float = 1e-3
    grad_clip: float = 1.0  # V1 had no clipping and lost many runs to NaN/inf
    num_samples: int = 100
    seed: int = 0
    device: str = "auto"
    out: str = "runs"


def _git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001  (optional tooling; never fail a run over it)
        return None


def run(cfg: Config) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device(cfg.device)
    ds = load_dataset(cfg.dataset)
    model = FlowForecaster(ds.num_series, ds.num_time_features, cfg.backbone, cfg.head,
                           cfg.d_model, cfg.num_layers, cfg.num_heads).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sampler = WindowSampler(ds.train, cfg.context, ds.horizon, ds.periods)
    gen = torch.Generator().manual_seed(cfg.seed)

    result: dict = {"config": asdict(cfg), "git": _git_rev(), "device": str(device),
                    "num_params": sum(p.numel() for p in model.parameters()), "failed": False}
    history = []
    with measure(device) as train_stats:
        for epoch in range(cfg.epochs):
            model.train()
            losses = []
            for _ in range(cfg.batches_per_epoch):
                loss = model.loss(sampler.sample(cfg.batch_size, gen).to(device))
                if not torch.isfinite(loss):
                    result["failed"] = True
                    result["failure"] = f"non-finite loss at epoch {epoch}"
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                losses.append(loss.item())
            if result["failed"]:
                break
            history.append(float(np.mean(losses)))
            print(f"epoch {epoch:3d}  loss {history[-1]:.4f}", flush=True)
    result["train"] = {**train_stats, "loss_history": history}

    if not result["failed"]:
        model.eval()
        targets, samples = [], []
        with measure(device) as eval_stats:
            for w in ds.test_windows:
                b = eval_batch(w, cfg.context, ds.horizon, ds.periods).to(device)
                s = model.sample(b, cfg.num_samples)[0].float().cpu().numpy()  # [S, H, N]
                samples.append(s)
                targets.append(b.future[0].cpu().numpy())
        if not all(np.isfinite(s).all() for s in samples):
            result["failed"] = True
            result["failure"] = "non-finite forecast samples"
        else:
            result["metrics"] = all_metrics(targets, samples)
        result["eval"] = eval_stats

    run_dir = Path(cfg.out) / f"{cfg.dataset}_{cfg.backbone}_{cfg.head}_c{cfg.context}_s{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps({k: result.get(k) for k in ("metrics", "failed")}, default=float))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for name, default in asdict(Config()).items():
        p.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    run(Config(**vars(p.parse_args(argv))))


if __name__ == "__main__":
    main()
