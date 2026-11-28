"""Memory / time / energy measurement.

V1 sampled ``memory_allocated`` at hand-picked points inside each model, which isn't comparable
across architectures. V2 measures *peak* allocated memory over a whole train step or forecast
(CUDA), plus wall-clock and (if pynvml is available) GPU energy.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import torch


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _energy_mj(device: torch.device):
    if device.type != "cuda":
        return None
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(device.index or 0)
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(h)  # millijoules since driver load
    except Exception:  # noqa: BLE001  (optional tooling; never fail a run over it)
        return None


@contextmanager
def measure(device: torch.device):
    """Yields a dict filled on exit with seconds, peak_bytes (CUDA only), energy_j (CUDA+NVML).
    On MPS, peak isn't exposed; we report driver-allocated bytes at exit as a rough upper bound."""
    stats: dict = {}
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    e0 = _energy_mj(device)
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        _sync(device)
        stats["seconds"] = time.perf_counter() - t0
        if device.type == "cuda":
            stats["peak_bytes"] = torch.cuda.max_memory_allocated(device)
            stats["peak_bytes_above_baseline"] = stats["peak_bytes"] - base
        elif device.type == "mps":
            stats["mps_driver_bytes"] = torch.mps.driver_allocated_memory()
        e1 = _energy_mj(device)
        if e0 is not None and e1 is not None:
            stats["energy_j"] = (e1 - e0) / 1000.0


def _allocated(device: torch.device) -> int | None:
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device)
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return None


def train_step_memory(model: torch.nn.Module, batch, device: torch.device) -> dict:
    """Memory of one training step, measured from the allocator (works on CUDA and MPS, and
    for any mechanism, incl. reversible layers that stash tensors outside autograd):

    - activation_bytes: allocated after forward minus before = what's kept alive for backward.
    - sampled_peak_bytes: max allocation sampled after every module forward (also during
      reversible recomputation) and every parameter-grad accumulation. A lower bound on the
      true peak; on CUDA ``peak_bytes`` is the exact allocator peak.
    All relative to the allocation before the step (weights + optimizer state excluded).
    """
    if _allocated(device) is None:
        return {}
    model.train()
    model.zero_grad(set_to_none=True)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps":
        torch.mps.empty_cache()
    base = _allocated(device)
    peak = [base]
    sample = lambda *_: peak.append(_allocated(device))  # noqa: E731
    hooks = [m.register_forward_hook(sample) for m in model.modules()]
    hooks += [p.register_post_accumulate_grad_hook(sample)
              for p in model.parameters() if p.requires_grad]
    try:
        loss = model.loss(batch)
        _sync(device)
        activation = _allocated(device) - base
        loss.backward()
        _sync(device)
    finally:
        for h in hooks:
            h.remove()
    out = {"activation_bytes": activation, "sampled_peak_bytes": max(peak) - base}
    if device.type == "cuda":
        out["peak_bytes"] = torch.cuda.max_memory_allocated(device) - base
    model.zero_grad(set_to_none=True)
    return out
