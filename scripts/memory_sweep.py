"""E1: peak memory and time per train step / forecast vs. context length, per backbone.

This is the experiment V1 could only run up to context 192. It uses random data (memory and
speed don't depend on values), so it needs no dataset download.

    python scripts/memory_sweep.py --backbones transformer lstm --contexts 48 192 768 3072
    python scripts/memory_sweep.py --backbones transformer gated_deltanet mamba2 reformer \
        --contexts 48 192 768 3072 12288 --num-series 370 --out results/e1_electricity_shape.csv

Peak memory is only reported on CUDA; on MPS/CPU you get timings only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from fflows.data import Batch
from fflows.model import FlowForecaster
from fflows.profiling import measure, pick_device


def one(backbone, head, context, horizon, num_series, batch_size, d_model, num_layers, device):
    torch.manual_seed(0)
    model = FlowForecaster(num_series, 4, backbone, head, d_model, num_layers).to(device)
    L = context + horizon
    b = Batch(torch.rand(batch_size, context, num_series), torch.rand(batch_size, horizon, num_series),
              torch.rand(batch_size, L, 4)).to(device)
    opt = torch.optim.AdamW(model.parameters())
    model.loss(b).backward()  # warm-up (kernel autotune, allocator)
    opt.zero_grad(set_to_none=True)
    with measure(device) as train:
        model.loss(b).backward()
        opt.step()
    model.eval()
    with torch.no_grad(), measure(device) as fwd:
        model.backbone(model._inputs(b.past, model.scale_of(b.past), b.time_feat[:, 1 : context + 1]))
    return {"train_" + k: v for k, v in train.items()} | {"encode_" + k: v for k, v in fwd.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbones", nargs="+", default=["transformer", "lstm"])
    p.add_argument("--head", default="maf")
    p.add_argument("--contexts", nargs="+", type=int, default=[48, 96, 192, 768, 3072])
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--num-series", type=int, default=370)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/e1_memory_sweep.csv")
    a = p.parse_args()
    device = pick_device(a.device)
    rows = []
    for bb in a.backbones:
        for c in a.contexts:
            row = {"backbone": bb, "head": a.head, "context": c, "device": str(device)}
            try:
                row |= one(bb, a.head, c, a.horizon, a.num_series, a.batch_size, a.d_model,
                           a.num_layers, device)
            except (ImportError, NotImplementedError) as e:
                row["error"] = f"unavailable: {e}"
            except torch.OutOfMemoryError:
                row["error"] = "OOM"
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            print(row, flush=True)
            rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
