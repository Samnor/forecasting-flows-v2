"""Memory / speed sweeps (V1 Exp 2 and 3, extended). No training or datasets needed: memory and
speed don't depend on the values, only on shapes (N series, batch, context, layers).

    # V1 Exp 3 (context length x LSH), extended past V1's 192:
    python scripts/memory_sweep.py --models tmaf rmaf lsh_tmaf rmaf_full ssd lstm_maf \
        --contexts 24 48 96 144 192 768 3072 --out results/memory_context.csv
    # V1 Exp 2 (layer count x reversibility):
    python scripts/memory_sweep.py --models tmaf rmaf_full --layers 3 4 5 6 8 12 \
        --contexts 24 --out results/memory_layers.csv

Per configuration it records, for one training step on random data of the Electricity shape:
- activation_bytes / sampled_peak_bytes for the full model (backbone + MAF head) and for the
  backbone alone (allocator-based; see fflows.profiling.train_step_memory),
- median train-step seconds and median seconds for one full-window forward (one forecast step).
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from run_grid import MODELS

from fflows.data import Batch
from fflows.profiling import _sync, pick_device, train_step_memory
from fflows.train import Config, build_model

MODELS = {**MODELS, "ssd": {"backbone": "ssd", "num_heads": 4}}


class _Shape:
    def __init__(self, n):
        self.num_series, self.num_time_features = n, 4


class _BackboneOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def loss(self, batch):
        z = torch.cat([batch.past, batch.future], dim=1)
        x, _ = self.m._inputs(z, self.m.scale_of(batch.past), batch.time_feat, z.shape[1])
        return self.m.backbone(x).square().mean()


def _median_time(fn, device, reps=3):
    ts = []
    for _ in range(reps):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def one(preset, context, layers, n, batch_size, device):
    torch.manual_seed(0)
    over = dict(MODELS[preset])
    if layers is not None:
        over["num_layers"] = layers
    cfg = replace(Config(context=context), **over)
    model = build_model(cfg, _Shape(n)).to(device)
    P, H = model.past_len, 24
    b = Batch(torch.rand(batch_size, P, n), torch.rand(batch_size, H, n),
              torch.rand(batch_size, P + H, 4)).to(device)
    opt = torch.optim.Adam(model.parameters())

    def step():
        opt.zero_grad(set_to_none=True)
        model.loss(b).backward()
        opt.step()

    step()  # warm-up
    row = {"num_params": sum(p.numel() for p in model.parameters())}
    row |= {f"full_{k}": v for k, v in train_step_memory(model, b, device).items()}
    row |= {f"backbone_{k}": v for k, v in train_step_memory(_BackboneOnly(model), b, device).items()}
    row["train_step_s"] = _median_time(step, device)
    model.eval()
    with torch.no_grad():
        x, _ = model._inputs(torch.cat([b.past, b.future], 1), model.scale_of(b.past), b.time_feat,
                             P + H)
        row["forward_s"] = _median_time(lambda: model.backbone(x), device)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["tmaf", "rmaf"])
    p.add_argument("--contexts", nargs="+", type=int, default=[24, 48, 96, 144, 192])
    p.add_argument("--layers", nargs="+", type=int, default=[None])
    p.add_argument("--num-series", type=int, default=370)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/memory_sweep.csv")
    a = p.parse_args()
    device = pick_device(a.device)
    rows = []
    for m in a.models:
        for layers in a.layers:
            for c in a.contexts:
                row = {"model": m, "context": c, "seq_len": c + 24, "device": str(device),
                       "layers": layers if layers is not None else MODELS[m].get("num_layers", 3)}
                try:
                    row |= one(m, c, layers, a.num_series, a.batch_size, device)
                except (ImportError, NotImplementedError) as e:
                    row["error"] = f"unavailable: {e}"
                except (torch.OutOfMemoryError, RuntimeError) as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                finally:
                    if device.type == "mps":
                        torch.mps.empty_cache()
                print({k: (round(v / 2**20, 1) if k.endswith("bytes") else v)
                       for k, v in row.items()}, flush=True)
                rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
