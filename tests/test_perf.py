"""Tests for the performance track (``fflows_perf``) and for its isolation from the study."""

import ast
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch

from fflows.data import WindowSampler, eval_batch, make_synthetic
from fflows_perf.ensemble import pool
from fflows_perf.model import JointForecaster, energy_score_loss
from fflows_perf.recipe import EMA, param_groups, warmup_cosine
from fflows_perf.scaling import fit_scaling, from_model_space, to_model_space
from fflows_perf.splits import tail_validation
from fflows_perf.train import Config, run

SRC = Path(__file__).resolve().parents[1] / "src"
SHARED = {"data", "metrics", "stats", "postprocess", "profiling"}


# ---------- isolation ----------

def _imports(path: Path) -> set[str]:
    """Absolute module names a file imports (relative imports are resolved to its package)."""
    package = ".".join(path.relative_to(SRC).parts[:-1])
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package.split(".")[: len(package.split(".")) - node.level + 1] if node.level else []
            out.add(".".join(base + ([node.module] if node.module else [])))
    return out


def test_study_package_never_imports_the_performance_track():
    for path in (SRC / "fflows").rglob("*.py"):
        assert not any(m.split(".")[0] == "fflows_perf" for m in _imports(path)), path


def test_performance_track_uses_only_the_shared_parts_of_the_study():
    for path in (SRC / "fflows_perf").rglob("*.py"):
        for m in _imports(path):
            parts = m.split(".")
            if parts[0] == "fflows":
                assert len(parts) > 1 and parts[1] in SHARED, f"{path.name} imports {m}"


# ---------- scaling ----------

def test_global_scale_and_round_trip():
    rng = np.random.default_rng(0)
    train = np.abs(rng.normal(size=(500, 4))).astype(np.float32) * np.array([1, 10, 1000, 0])
    scale, y_lim = fit_scaling(train)
    assert np.allclose(scale[:3], np.abs(train[:, :3]).mean(0), rtol=1e-5)
    assert scale[3] == pytest.approx(np.median(scale[:3]))  # all-zero series: fallback, not 0
    z = torch.from_numpy(train)
    y = to_model_space(z, torch.from_numpy(scale), "asinh")
    assert torch.allclose(from_model_space(y, torch.from_numpy(scale), "asinh"), z, rtol=1e-4,
                          atol=1e-4)
    assert np.allclose(y.abs().max(0).values.numpy(), y_lim, rtol=1e-5)


def test_global_scale_does_not_depend_on_the_window():
    # A series that is near zero for a day, then normal: the window mean scale would be tiny.
    train = np.ones((400, 1), dtype=np.float32)
    train[200:224] = 1e-3
    scale, _ = fit_scaling(train)
    assert train.max() / scale[0] < 1.1  # against 1000x under a 24-step window scale


# ---------- validation split ----------

def test_tail_validation_holds_out_the_tail_without_overlap():
    train = np.arange(1000, dtype=np.float32)[:, None]
    fit, windows = tail_validation(train, horizon=24, num_windows=7)
    assert len(fit) == 1000 - 7 * 24 and len(windows) == 7
    assert [len(w) for w in windows] == [1000 - 24 * k for k in range(6, -1, -1)]
    first_target = windows[0][-24:]
    assert first_target[0, 0] == fit[-1, 0] + 1  # targets start right after the fit data
    assert windows[-1][-1, 0] == train[-1, 0]
    with pytest.raises(ValueError):
        tail_validation(train[:300], horizon=24, num_windows=7)


# ---------- recipe ----------

def test_warmup_cosine_shape():
    lr = [warmup_cosine(s, total=1000, warmup=100) for s in range(1000)]
    assert lr[0] == pytest.approx(0.01) and lr[99] == pytest.approx(1.0)
    assert all(a <= b + 1e-12 for a, b in pairwise(lr[:100]))  # rises
    assert all(a >= b - 1e-12 for a, b in pairwise(lr[100:]))  # then falls
    assert lr[-1] == pytest.approx(0.01, abs=1e-3)
    assert warmup_cosine(5, total=10, warmup=0) < 1.0


def test_ema_tracks_weights_and_restores_them():
    torch.manual_seed(0)
    net = torch.nn.Linear(3, 2)
    ema = EMA(net, decay=0.5)
    start = net.weight.detach().clone()
    with torch.no_grad():
        net.weight.add_(1.0)
    ema.update(net)  # warm-up decay at step 1 is 2/11
    d = 2 / 11
    assert torch.allclose(ema.shadow["weight"], d * start + (1 - d) * (start + 1))
    with ema.applied(net):
        assert torch.allclose(net.weight, ema.shadow["weight"])
    assert torch.allclose(net.weight, start + 1)  # training weights are back


def test_weight_decay_groups():
    m = JointForecaster(3, 4, horizon=6, d_model=16, num_layers=1, num_heads=2, context=12)
    decay, no_decay = param_groups(m, 0.01)
    assert decay["weight_decay"] == 0.01 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay["params"])
    assert any(p is m.series_emb for p in no_decay["params"])
    n = sum(p.numel() for g in (decay, no_decay) for p in g["params"])
    assert n == sum(p.numel() for p in m.parameters())


# ---------- model ----------

def _tiny(head, ds, **kw):
    m = JointForecaster(ds.num_series, ds.num_time_features, ds.horizon, head, d_model=16,
                        num_layers=1, num_heads=2, context=48, steps=4, **kw)
    m.set_scaling(*fit_scaling(ds.train))
    return m


@pytest.mark.parametrize("head", ["flow_matching", "energy"])
def test_model_loss_sample_and_no_future_leak(head):
    torch.manual_seed(0)
    ds = make_synthetic(num_series=4, length=600)
    m = _tiny(head, ds)
    b = WindowSampler(ds.train, m.past_len, ds.horizon, ds.periods).sample(
        8, torch.Generator().manual_seed(0))
    loss = m.loss(b)
    loss.backward()
    assert torch.isfinite(loss)
    m.eval()
    eb = eval_batch(ds.test_windows[0], m.past_len, ds.horizon, ds.periods)
    s1 = m.sample(eb, 3, generator=torch.Generator().manual_seed(1))
    assert s1.shape == (1, 3, ds.horizon, 4) and torch.isfinite(s1).all()
    eb.future += 100.0  # the target must not influence sampling
    assert torch.allclose(m.sample(eb, 3, generator=torch.Generator().manual_seed(1)), s1)


def test_forecast_scales_with_the_series():
    # With a fitted global scale, a series in other units gives the same forecast in those units.
    torch.manual_seed(0)
    ds = make_synthetic(num_series=3, length=600)
    m = _tiny("energy", ds).eval()
    eb = eval_batch(ds.test_windows[0], m.past_len, ds.horizon, ds.periods)
    s1 = m.sample(eb, 4, generator=torch.Generator().manual_seed(2))
    factor = torch.tensor([1.0, 1000.0, 0.01])
    m.scale.mul_(factor)
    eb.past *= factor
    s2 = m.sample(eb, 4, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(s2, s1 * factor, rtol=1e-3, atol=1e-5)


def test_samples_are_bounded_by_the_training_range():
    torch.manual_seed(0)
    ds = make_synthetic(num_series=3, length=600)
    m = _tiny("energy", ds, clamp_margin=0.5).eval()
    with torch.no_grad():  # make the generator output absurd values
        m.out[1].bias.fill_(50.0)
    eb = eval_batch(ds.test_windows[0], m.past_len, ds.horizon, ds.periods)
    s = m.sample(eb, 5)
    bound = torch.sinh(m.y_lim + 0.5) * m.scale
    assert torch.isfinite(s).all() and (s <= bound * (1 + 1e-5)).all()
    m.clamp_margin = None
    assert (m.sample(eb, 5) > bound).any()  # the bound was what held them


def test_energy_score_loss_prefers_the_right_dependence():
    torch.manual_seed(0)
    chol = torch.linalg.cholesky(torch.tensor([[1.0, 0.9], [0.9, 1.0]]))
    y = torch.randn(4000, 2) @ chol.T
    right = torch.randn(4000, 16, 2) @ chol.T
    indep = torch.randn(4000, 16, 2)
    assert energy_score_loss(right, y) < energy_score_loss(indep, y)


# ---------- ensemble and end to end ----------

def test_pool_is_the_equal_weight_mixture():
    a, b = np.zeros((10, 2, 3)), np.ones((10, 2, 3))
    p = pool([a, b])
    assert p.shape == (20, 2, 3) and p.mean() == pytest.approx(0.5)
    with pytest.raises(ValueError):
        pool([a, np.ones((5, 2, 3))])


def test_end_to_end_run(tmp_path):
    cfg = Config(dataset="synthetic", head="energy", context=48, d_model=16, num_layers=1,
                 num_heads=2, members=2, epochs=4, batches_per_epoch=5, batch_size=8,
                 warmup_steps=5, eval_every=2, num_val_samples=8, num_samples=10, device="cpu",
                 out=str(tmp_path))
    r = run(cfg)
    assert not r["failed"] and r["pooled"]["num_members"] == 2
    assert math.isfinite(r["pooled"]["metrics"]["crps_sum"])
    for member in r["members"]:
        assert member["best_epoch"] in (2, 4) and len(member["val_history"]) == 2
        assert math.isfinite(member["metrics"]["crps_sum"])
    assert r["members"][0]["seed"] != r["members"][1]["seed"]
    run_dir = next(tmp_path.iterdir())
    z = np.load(run_dir / "forecasts.npz")
    assert z["samples"].shape[:3] == (2, 7, 10)
    state = torch.load(run_dir / "member_0.pt")
    assert "scale" in state and "y_lim" in state  # a checkpoint carries its own scaling


def test_run_is_reproducible(tmp_path):
    kw = {"dataset": "synthetic", "context": 48, "d_model": 16, "num_layers": 1, "num_heads": 2,
          "members": 1, "epochs": 2, "batches_per_epoch": 3, "batch_size": 8, "warmup_steps": 2,
          "eval_every": 1, "steps": 2, "num_val_samples": 4, "num_samples": 6, "device": "cpu",
          "save_samples": False, "save_checkpoint": False}
    a = run(Config(out=str(tmp_path / "a"), **kw))
    b = run(Config(out=str(tmp_path / "b"), **kw))
    assert a["pooled"]["metrics"]["crps_sum"] == b["pooled"]["metrics"]["crps_sum"]
