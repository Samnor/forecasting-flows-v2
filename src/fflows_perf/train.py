"""Train and evaluate one performance-track configuration; writes results.json.

    fflows-perf-train --dataset synthetic --epochs 4 --batches-per-epoch 10 --members 2
    fflows-perf-train --dataset electricity --head flow_matching

One run trains ``members`` networks that differ only in their seed. For each one:

1. the last ``val_windows * horizon`` training steps are held out (``fflows_perf.splits``);
2. scales are fitted on the rest (``fflows_perf.scaling``);
3. training uses AdamW, warm-up and cosine decay, gradient clipping and weight averaging
   (``fflows_perf.recipe``);
4. every ``eval_every`` epochs the averaged weights are scored on the validation windows, and
   the best ones are kept; training stops after ``patience`` evaluations without improvement.

The test windows are forecast once, at the end, with the kept weights. The result holds each
member's scores and the pooled forecast's scores. The pooled forecast is the model.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from fflows.data import WindowSampler, eval_batch, load_dataset
from fflows.metrics import (
    METRICS_VERSION,
    aggregate_windows,
    crps_marginal,
    crps_sum,
    energy_score_path,
    history_scales,
    per_window_scores,
)
from fflows.postprocess import apply_zero_gate, zero_gate
from fflows.profiling import pick_device

from .ensemble import pool
from .model import JointForecaster
from .recipe import EMA, param_groups, warmup_cosine
from .scaling import fit_scaling
from .splits import tail_validation

SELECT_ON = ("crps_sum", "crps_marginal", "energy_score_path")


@dataclass
class Config:
    dataset: str = "synthetic"
    # model
    head: str = "flow_matching"
    context: int = 168
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    transform: str = "asinh"
    steps: int = 32  # flow-matching midpoint steps at sampling time
    m: int = 4  # draws per target for the energy-score loss
    clamp_margin: float = 1.0  # sample bound beyond the training range, model space; <0 = off
    # ensemble and recipe
    members: int = 5
    epochs: int = 100
    batches_per_epoch: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    # validation
    val_windows: int = 7
    eval_every: int = 5
    patience: int = 4  # evaluations without improvement before stopping; 0 = never stop early
    select_on: str = "crps_sum"
    num_val_samples: int = 32
    # evaluation
    num_samples: int = 100  # per member
    zero_gate_days: int = 7  # structural zeros from the history (fflows.postprocess); 0 = off
    seed: int = 0
    device: str = "auto"
    out: str = "runs/perf"
    tag: str = ""
    save_samples: bool = True  # forecasts.npz: every member's samples, targets and scales
    save_checkpoint: bool = True  # member_<k>.pt: the kept (averaged) weights


def _git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001  (optional tooling; never fail a run over it)
        return None


def run_name(cfg: Config) -> str:
    base = f"{cfg.dataset}_{cfg.head}_c{cfg.context}_d{cfg.d_model}_l{cfg.num_layers}_k{cfg.members}"
    return f"{base}{'_' + cfg.tag if cfg.tag else ''}_s{cfg.seed}"


def build_model(cfg: Config, ds) -> JointForecaster:
    return JointForecaster(ds.num_series, ds.num_time_features, ds.horizon, cfg.head, cfg.d_model,
                           cfg.num_layers, cfg.num_heads, cfg.context, cfg.dropout, cfg.transform,
                           cfg.steps, cfg.m,
                           clamp_margin=cfg.clamp_margin if cfg.clamp_margin >= 0 else None)


def forecast_windows(model: JointForecaster, windows, offsets, ds, num_samples: int, device,
                     gate_days: int, seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Samples [S, H, N] and targets [H, N] for each window. The noise depends only on ``seed``."""
    gen = torch.Generator().manual_seed(seed)
    samples, targets = [], []
    for w, off in zip(windows, offsets):
        b = eval_batch(w, model.past_len, ds.horizon, ds.periods, off)
        s = model.sample(b.to(device), num_samples, generator=gen)[0].float().cpu().numpy()
        if gate_days > 0:
            s = apply_zero_gate(s, zero_gate(w[: -ds.horizon], ds.horizon, ds.periods[0], gate_days))
        samples.append(s)
        targets.append(b.future[0].numpy())
    return samples, targets


def selection_score(name: str, targets, samples, windows, horizon: int) -> float:
    if name == "crps_sum":
        return crps_sum(targets, samples)
    if name == "crps_marginal":
        return crps_marginal(targets, samples)
    if name == "energy_score_path":
        return energy_score_path(targets, samples, [history_scales(w, horizon) for w in windows])
    raise ValueError(f"unknown selection metric {name!r}; choose from {SELECT_ON}")


def train_member(cfg: Config, ds, fit: np.ndarray, val_windows, scale, y_lim, seed: int,
                 device) -> tuple[JointForecaster, dict]:
    """Train one network and return it holding its best validation weights, plus a log."""
    torch.manual_seed(seed)
    model = build_model(cfg, ds)
    model.set_scaling(scale, y_lim)
    model.to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr)
    total = cfg.epochs * cfg.batches_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: warmup_cosine(step, total, cfg.warmup_steps))
    ema = EMA(model, cfg.ema_decay)
    sampler = WindowSampler(fit, model.past_len, ds.horizon, ds.periods, ds.train_offset)
    gen = torch.Generator().manual_seed(seed)
    val_offsets = [ds.train_offset] * len(val_windows)

    log: dict = {"seed": seed, "failed": False, "loss_history": [], "val_history": []}
    best_score, best_state, stale = float("inf"), None, 0
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        for _ in range(cfg.batches_per_epoch):
            loss = model.loss(sampler.sample(cfg.batch_size, gen).to(device))
            if not torch.isfinite(loss):
                log.update(failed=True, failure=f"non-finite loss at epoch {epoch}")
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            ema.update(model)
            losses.append(loss.item())
        if log["failed"]:
            break
        log["loss_history"].append(float(np.mean(losses)))
        last = epoch == cfg.epochs - 1
        if (epoch + 1) % cfg.eval_every and not last:
            continue
        model.eval()
        with ema.applied(model):
            samples, targets = forecast_windows(model, val_windows, val_offsets, ds,
                                                cfg.num_val_samples, device, cfg.zero_gate_days,
                                                seed)
        ok = all(np.isfinite(s).all() for s in samples)
        score = (selection_score(cfg.select_on, targets, samples, val_windows, ds.horizon)
                 if ok else float("inf"))
        log["val_history"].append({"epoch": epoch + 1, cfg.select_on: score})
        print(f"seed {seed}  epoch {epoch + 1:3d}  loss {log['loss_history'][-1]:.4f}  "
              f"val {cfg.select_on} {score:.4f}  {time.perf_counter() - t0:.0f}s", flush=True)
        if score < best_score:
            best_score, best_state, stale = score, ema.state_dict(), 0
            log["best_epoch"] = epoch + 1
        else:
            stale += 1
            if cfg.patience > 0 and stale >= cfg.patience:
                log["stopped_early"] = True
                break
    log["seconds"] = time.perf_counter() - t0
    if best_state is None:
        if not log["failed"]:
            log.update(failed=True, failure="no finite validation forecast")
    else:
        model.load_state_dict(best_state)
        log["best_val"] = best_score
    model.eval()
    return model, log


def run(cfg: Config) -> dict:
    if cfg.select_on not in SELECT_ON:
        raise ValueError(f"unknown selection metric {cfg.select_on!r}; choose from {SELECT_ON}")
    if cfg.members < 1:
        raise ValueError("members must be at least 1")
    device = pick_device(cfg.device)
    ds = load_dataset(cfg.dataset)
    fit, val_windows = tail_validation(ds.train, ds.horizon, cfg.val_windows)
    scale, y_lim = fit_scaling(fit, cfg.transform)
    run_dir = Path(cfg.out) / run_name(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)

    result: dict = {"track": "perf", "config": asdict(cfg), "git": _git_rev(),
                    "device": str(device), "metrics_version": METRICS_VERSION, "members": []}
    scales = [history_scales(w, ds.horizon) for w in ds.test_windows]
    test_offsets = [ds.test_offset(i) for i in range(len(ds.test_windows))]
    limit = [100 * np.abs(w).max() + 1 for w in ds.test_windows]
    member_samples, targets = [], None
    for k in range(cfg.members):
        model, log = train_member(cfg, ds, fit, val_windows, scale, y_lim, cfg.seed + k, device)
        result.setdefault("num_params", sum(p.numel() for p in model.parameters()))
        if cfg.save_checkpoint and not log["failed"]:
            torch.save({n: v.detach().cpu() for n, v in model.state_dict().items()},
                       run_dir / f"member_{k}.pt")
        if not log["failed"]:
            # A different noise stream from validation, and from the other members.
            samples, targets = forecast_windows(model, ds.test_windows, test_offsets, ds,
                                                cfg.num_samples, device, cfg.zero_gate_days,
                                                10_000 + cfg.seed + k)
            if all(np.isfinite(s).all() for s in samples):
                log["exploded"] = bool(any(np.abs(s).max() > lim
                                           for s, lim in zip(samples, limit)))
                log["per_window"] = per_window_scores(targets, samples, scales)
                log["metrics"] = aggregate_windows(log["per_window"])
                member_samples.append(samples)
            else:
                log.update(failed=True, failure="non-finite forecast samples")
        result["members"].append(log)

    result["failed"] = not member_samples
    if member_samples:
        # Pool window by window: [K][W] of [S, H, N] -> [W] of [K * S, H, N]
        pooled = [pool([m[w] for m in member_samples]) for w in range(len(ds.test_windows))]
        pw = per_window_scores(targets, pooled, scales)
        result["pooled"] = {"num_members": len(member_samples), "per_window": pw,
                            "metrics": aggregate_windows(pw)}
        if cfg.save_samples:
            np.savez_compressed(
                run_dir / "forecasts.npz",
                samples=np.asarray(member_samples, dtype=np.float32),  # [K, W, S, H, N]
                targets=np.stack(targets).astype(np.float32),
                scales=np.stack(scales).astype(np.float32))
    (run_dir / "results.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps({"run": run_name(cfg), "failed": result["failed"],
                      "pooled": result.get("pooled", {}).get("metrics"),
                      "best_epochs": [m.get("best_epoch") for m in result["members"]]},
                     default=float))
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
        else:
            p.add_argument(flag, type=type(default), default=default)
    run(Config(**vars(p.parse_args(argv))))


if __name__ == "__main__":
    main()
