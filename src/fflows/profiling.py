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
