"""Train + evaluate one configuration; writes results.json to the run directory.

    fflows-train --dataset synthetic --backbone transformer --head maf --epochs 2
    fflows-train --dataset electricity --backbone reformer --backbone-kw '{"use_full_attn": true}'

Defaults follow Rasul et al. (2020) App. D / pytorch-ts TransformerTempFlow: context 24,
lags [1, 24, 168], d_model 32, 8 heads, 3 layers, dropout 0.1, MAF(3 blocks, hidden 100),
batch 64 x 100 batches/epoch, lr 1e-3, 100 forecast samples.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import CachedOriginSampler, WindowSampler, eval_batch, load_dataset
from .horizon import HorizonForecaster
from .metrics import METRICS_VERSION, aggregate_windows, history_scales, per_window_scores
from .model import FlowForecaster
from .postprocess import apply_zero_gate, zero_gate
from .profiling import measure, pick_device, train_step_memory


@dataclass
class Config:
    dataset: str = "synthetic"
    backbone: str = "transformer"
    head: str = "maf"
    context: int = 24
    lags: list = field(default_factory=lambda: [1, 24, 168])
    d_model: int = 32
    num_layers: int = 3
    num_heads: int = 8
    backbone_kw: dict = field(default_factory=dict)
    head_kw: dict = field(default_factory=dict)
    jitter: float = 0.0  # training-target dequantisation noise (scaled units); 0 = Rasul et al.
    transform: str = "none"  # "asinh": variance-stabilise scaled values (V2)
    epochs: int = 40
    batches_per_epoch: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    grad_clip: float = 1.0  # V1 had no clipping and lost many runs to NaN/inf
    num_samples: int = 100
    seed: int = 0
    device: str = "auto"
    out: str = "runs"
    tag: str = ""
    save_samples: bool = True  # forecasts.npz: samples, targets and scales of every test window
    save_checkpoint: bool = True  # model.pt: final weights
    chronos_cache: str = ""  # E4: npz from scripts/cache_chronos.py; series backbone only
    zero_gate_days: int = 0  # >0: structural zeros from the history (fflows.postprocess); 0 = off


def _git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001  (optional tooling; never fail a run over it)
        return None


def load_chronos_cache(cfg: Config, ds) -> dict | None:
    if not cfg.chronos_cache:
        return None
    if cfg.backbone != "series":
        raise ValueError("chronos_cache needs the whole-horizon model (backbone 'series')")
    z = np.load(cfg.chronos_cache)
    if z["train_q"].shape[-1] != ds.num_series or len(z["test_q"]) != len(ds.test_windows):
        raise ValueError(f"{cfg.chronos_cache} does not match dataset {cfg.dataset!r}")
    return {k: z[k] for k in ("train_origins", "train_q", "test_q", "levels")}


def build_model(cfg: Config, ds) -> FlowForecaster | HorizonForecaster:
    if cfg.backbone == "series":  # whole-horizon series-token model (fflows.horizon)
        nq = len(np.load(cfg.chronos_cache)["levels"]) if cfg.chronos_cache else 0
        return HorizonForecaster(ds.num_series, ds.num_time_features, getattr(ds, "horizon", 24),
                                 cfg.head, cfg.d_model, cfg.num_layers, cfg.num_heads, cfg.context,
                                 tuple(cfg.lags), transform=cfg.transform, extra_quantiles=nq,
                                 **cfg.head_kw)
    return FlowForecaster(ds.num_series, ds.num_time_features, cfg.backbone, cfg.head,
                          cfg.d_model, cfg.num_layers, cfg.num_heads, cfg.context, tuple(cfg.lags),
                          backbone_kw=cfg.backbone_kw, head_kw=cfg.head_kw, jitter=cfg.jitter,
                          transform=cfg.transform)


def run_name(cfg: Config) -> str:
    base = f"{cfg.dataset}_{cfg.backbone}_{cfg.head}_c{cfg.context}_l{cfg.num_layers}"
    return f"{base}{'_' + cfg.tag if cfg.tag else ''}_s{cfg.seed}"


def run(cfg: Config) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device(cfg.device)
    ds = load_dataset(cfg.dataset)
    model = build_model(cfg, ds).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    cache = load_chronos_cache(cfg, ds)
    if cache is None:
        sampler = WindowSampler(ds.train, model.past_len, ds.horizon, ds.periods, ds.train_offset)
    else:  # E4: train only at origins with a cached Chronos-2 forecast
        sampler = CachedOriginSampler(ds.train, model.past_len, ds.horizon, ds.periods,
                                      cache["train_origins"], cache["train_q"], ds.train_offset)
    gen = torch.Generator().manual_seed(cfg.seed)

    result: dict = {"config": asdict(cfg), "git": _git_rev(), "device": str(device),
                    "num_params": sum(p.numel() for p in model.parameters()), "failed": False}
    result["memory"] = train_step_memory(model, sampler.sample(cfg.batch_size, gen).to(device), device)
    history = []
    t0 = time.perf_counter()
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
        if epoch % 5 == 0 or epoch == cfg.epochs - 1:
            print(f"epoch {epoch:3d}  loss {history[-1]:.4f}  {time.perf_counter() - t0:.0f}s",
                  flush=True)
    result["train"] = {"seconds": time.perf_counter() - t0, "loss_history": history}
    run_dir = Path(cfg.out) / run_name(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_checkpoint:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, run_dir / "model.pt")

    if not result["failed"]:
        model.eval()
        targets, samples = [], []
        with measure(device) as eval_stats:
            for i, w in enumerate(ds.test_windows):
                b = eval_batch(w, model.past_len, ds.horizon, ds.periods, ds.test_offset(i),
                               None if cache is None else cache["test_q"][i])
                s = model.sample(b.to(device), cfg.num_samples)[0].float().cpu().numpy()
                if cfg.zero_gate_days > 0:
                    gate = zero_gate(w[: -ds.horizon], ds.horizon, ds.periods[0], cfg.zero_gate_days)
                    s = apply_zero_gate(s, gate)
                samples.append(s)  # [S, H, N]
                targets.append(b.future[0].numpy())
        # V1 counted runs with NaN/inf forecasts as failures; we also count forecasts that
        # explode (beyond 100x the largest value seen in the window) and still report metrics.
        limit = [100 * np.abs(w).max() + 1 for w in ds.test_windows]
        if not all(np.isfinite(s).all() for s in samples):
            result["failed"] = True
            result["failure"] = "non-finite forecast samples"
        scales = [history_scales(w, ds.horizon) for w in ds.test_windows]
        if not result["failed"]:
            result["exploded"] = bool(any(np.abs(s).max() > lim for s, lim in zip(samples, limit)))
            # per-window pieces (for paired / window-resampled statistics) and their aggregate,
            # which equals fflows.metrics.all_metrics
            result["per_window"] = per_window_scores(targets, samples, scales)
            result["metrics"] = aggregate_windows(result["per_window"])
            result["metrics_version"] = METRICS_VERSION
        result["eval"] = eval_stats
        if cfg.save_samples:  # kept even for failed runs, for diagnosis
            np.savez_compressed(run_dir / "forecasts.npz", samples=np.stack(samples).astype(np.float32),
                                targets=np.stack(targets).astype(np.float32),
                                scales=np.stack(scales).astype(np.float32))
    (run_dir / "results.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps({"run": run_name(cfg), "metrics": result.get("metrics"),
                      "failed": result["failed"], "memory": result["memory"]}, default=float))
    return result


def _str2bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes"):
        return True
    if v.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for name, default in asdict(Config()).items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(default, bool):  # before int: bool is an int subclass
            p.add_argument(flag, type=_str2bool, default=default)
        elif isinstance(default, dict):
            p.add_argument(flag, type=json.loads, default=default, help="JSON object")
        elif isinstance(default, list):
            p.add_argument(flag, type=int, nargs="+", default=default)
        else:
            p.add_argument(flag, type=type(default), default=default)
    run(Config(**vars(p.parse_args(argv))))


if __name__ == "__main__":
    main()
