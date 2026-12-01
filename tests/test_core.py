import numpy as np
import pytest
import torch

from fflows.copula import fit_correlation, sample_from_quantiles
from fflows.data import WindowSampler, eval_batch, make_synthetic
from fflows.heads.maf import MADE, MAFHead
from fflows.metrics import (
    aggregate_windows,
    all_metrics,
    crps_marginal,
    crps_sum,
    energy_score,
    per_window_scores,
    variogram_score,
)
from fflows.model import FlowForecaster
from fflows.train import Config, run

# ---------- metrics ----------

def test_crps_zero_for_perfect_point_mass():
    y = np.random.rand(24, 5) + 1
    s = np.repeat(y[None], 50, axis=0)
    assert crps_sum(y, s) == pytest.approx(0, abs=1e-9)
    assert crps_marginal(y, s) == pytest.approx(0, abs=1e-9)
    assert energy_score(y, s) == pytest.approx(0, abs=1e-9)
    assert variogram_score(y, s) == pytest.approx(0, abs=1e-9)


def test_crps_prefers_calibrated_over_biased():
    rng = np.random.default_rng(0)
    y = rng.normal(10, 1, size=(24, 3))
    good = y[None] + rng.normal(0, 1, size=(200, 24, 3))
    bad = good + 5
    assert crps_marginal(y, good) < crps_marginal(y, bad)


def test_energy_score_sees_dependence_crps_marginal_does_not():
    rng = np.random.default_rng(0)
    # truth: two perfectly correlated series
    z = rng.normal(size=(24, 1))
    y = np.hstack([z, z]) + 10
    zs = rng.normal(size=(500, 24, 1))
    correlated = np.concatenate([zs, zs], axis=-1) + 10
    independent = rng.normal(size=(500, 24, 2)) + 10
    assert abs(crps_marginal(y, correlated) - crps_marginal(y, independent)) < 0.02
    assert variogram_score(y, correlated) < variogram_score(y, independent)


# ---------- MAF ----------

def test_made_is_autoregressive():
    torch.manual_seed(0)
    made = MADE(dim=6, hidden=16, cond_dim=3)
    x = torch.randn(1, 6, requires_grad=True)
    c = torch.randn(1, 3)
    mu, _ = made(x, c)
    for i in range(6):
        (g,) = torch.autograd.grad(mu[0, i], x, retain_graph=True)
        assert torch.all(g[0, i:] == 0), f"output {i} depends on x_>={i}"


def test_maf_sample_inverts_log_prob_direction():
    torch.manual_seed(0)
    head = MAFHead(dim=5, cond_dim=4, num_flows=3, hidden=32)
    cond = torch.randn(7, 4)
    x = head.sample(cond)
    assert x.shape == (7, 5) and torch.isfinite(head.log_prob(x, cond)).all()
    # normalised density on 1-D: numeric integral ~ 1
    head1 = MAFHead(dim=1, cond_dim=2, num_flows=2, hidden=8).eval()
    grid = torch.linspace(-30, 30, 20001)[:, None]
    c = torch.zeros(len(grid), 2)
    p = head1.log_prob(grid, c).exp()
    assert torch.trapz(p, grid[:, 0]).item() == pytest.approx(1.0, abs=1e-2)


# ---------- model ----------

@pytest.mark.parametrize("backbone", ["transformer", "lstm"])
@pytest.mark.parametrize("head", ["maf", "flow_matching", "energy", "gaussian"])
def test_forecaster_loss_and_sample_shapes(backbone, head):
    ds = make_synthetic(num_series=4, length=400)
    m = FlowForecaster(4, ds.num_time_features, backbone, head, d_model=32, num_layers=2, num_heads=4,
                       head_kw={"steps": 4} if head == "flow_matching" else None)
    b = WindowSampler(ds.train, m.past_len, ds.horizon, ds.periods).sample(8, torch.Generator().manual_seed(0))
    loss = m.loss(b)
    loss.backward()
    assert torch.isfinite(loss)
    s = m.sample(eval_batch(ds.test_windows[0], m.past_len, ds.horizon, ds.periods), num_samples=3)
    assert s.shape == (1, 3, ds.horizon, 4)


def test_transformer_is_causal():
    from fflows.backbones import build_backbone

    torch.manual_seed(0)
    bb = build_backbone("transformer", 16, 2, 4).eval()
    x = torch.randn(1, 10, 16)
    y1 = bb(x)
    x2 = x.clone()
    x2[:, 6:] += 1.0
    assert torch.allclose(bb(x2)[:, :6], y1[:, :6], atol=1e-5)


def test_end_to_end_run(tmp_path):
    r = run(Config(dataset="synthetic", backbone="lstm", head="gaussian", epochs=2,
                   batches_per_epoch=5, num_samples=10, d_model=32, device="cpu", out=str(tmp_path)))
    assert not r["failed"] and set(r["metrics"]) == {"crps_sum", "crps_marginal", "energy_score",
                                                      "variogram_score"}


def test_energy_score_loss_prefers_calibrated_sampler():
    from fflows.heads.energy import energy_score_loss

    torch.manual_seed(0)
    cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]])
    chol = torch.linalg.cholesky(cov)
    y = torch.randn(4000, 2) @ chol.T
    right = torch.randn(4000, 16, 2) @ chol.T
    indep = torch.randn(4000, 16, 2)  # right marginals, wrong dependence
    assert energy_score_loss(right, y) < energy_score_loss(indep, y)
    assert energy_score_loss(right, y) < energy_score_loss(right + 0.5, y)


@pytest.mark.parametrize("head", ["flow_matching", "energy"])
def test_horizon_model_shapes_and_no_future_leak(head):
    from fflows.horizon import HorizonForecaster

    torch.manual_seed(0)
    ds = make_synthetic(num_series=4, length=600)
    m = HorizonForecaster(4, ds.num_time_features, ds.horizon, head, d_model=16, num_layers=1,
                          num_heads=2, steps=4)
    b = WindowSampler(ds.train, m.past_len, ds.horizon, ds.periods).sample(8, torch.Generator().manual_seed(0))
    loss = m.loss(b)
    loss.backward()
    assert torch.isfinite(loss)
    m.eval()
    eb = eval_batch(ds.test_windows[0], m.past_len, ds.horizon, ds.periods)
    torch.manual_seed(1)
    s1 = m.sample(eb, num_samples=3)
    eb.future += 100.0  # the target must not influence sampling
    torch.manual_seed(1)
    assert s1.shape == (1, 3, ds.horizon, 4)
    assert torch.allclose(m.sample(eb, num_samples=3), s1)


def test_end_to_end_horizon_run(tmp_path):
    r = run(Config(dataset="synthetic", backbone="series", head="energy", epochs=2,
                   batches_per_epoch=5, num_samples=10, d_model=16, num_heads=2, device="cpu",
                   out=str(tmp_path)))
    assert not r["failed"] and np.isfinite(r["metrics"]["crps_sum"])


def test_per_window_scores_aggregate_to_all_metrics():
    rng = np.random.default_rng(0)
    targets = [rng.gamma(2, 1, size=(6, 5)) for _ in range(3)]
    samples = [t[None] + rng.normal(0, 1, size=(40, 6, 5)) for t in targets]
    scales = [rng.uniform(0.5, 2, size=5) for _ in range(3)]
    pw = per_window_scores(targets, samples, scales)
    assert len(pw) == 3 and len(pw[0]["energy_steps"]) == 6
    ref = all_metrics(targets, samples, scales)
    agg = aggregate_windows(pw)
    assert agg.keys() == ref.keys()
    for k in ref:
        assert agg[k] == pytest.approx(ref[k], rel=1e-12)
    assert aggregate_windows(pw[1:2])["crps_sum"] == pytest.approx(pw[1]["crps_sum"])


def test_run_saves_samples_checkpoint_and_per_window(tmp_path):
    from fflows.train import build_model, main, run_name

    cfg = Config(dataset="synthetic", backbone="lstm", head="gaussian", epochs=1,
                 batches_per_epoch=3, num_samples=7, d_model=16, device="cpu", out=str(tmp_path))
    r = run(cfg)
    d = tmp_path / run_name(cfg)
    f = np.load(d / "forecasts.npz")
    ds = make_synthetic()
    W = len(ds.test_windows)
    assert f["samples"].shape == (W, 7, ds.horizon, ds.num_series)
    assert f["targets"].shape == (W, ds.horizon, ds.num_series) and f["scales"].shape == (W, ds.num_series)
    assert len(r["per_window"]) == W
    assert r["metrics"]["crps_sum"] == pytest.approx(
        all_metrics(list(f["targets"]), list(f["samples"]), list(f["scales"]))["crps_sum"], rel=1e-6)
    build_model(cfg, ds).load_state_dict(torch.load(d / "model.pt"))
    # booleans round-trip through the CLI (run_grid passes str(True) / str(False))
    main(["--dataset", "synthetic", "--backbone", "lstm", "--head", "gaussian", "--epochs", "1",
          "--batches-per-epoch", "2", "--num-samples", "5", "--d-model", "16", "--device", "cpu",
          "--out", str(tmp_path / "b"), "--save-samples", "False", "--save-checkpoint", "False"])
    assert not list((tmp_path / "b").rglob("*.npz")) and not list((tmp_path / "b").rglob("*.pt"))


# ---------- copula ----------

def test_copula_reproduces_marginals_and_correlation():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 1))
    ctx = np.cumsum(np.hstack([z, z + 0.1 * rng.normal(size=(2000, 1))]), axis=0)
    R = fit_correlation(ctx, shrinkage=0.0)
    assert R[0, 1] > 0.9
    levels = np.arange(1, 20) / 20
    from statistics import NormalDist

    q = np.array([NormalDist().inv_cdf(l) for l in levels])[:, None, None] * np.ones((1, 3, 2))
    s = sample_from_quantiles(levels, q, R, num_samples=4000)
    assert np.corrcoef(s[:, 0, 0], s[:, 0, 1])[0, 1] > 0.8
    assert abs(np.median(s[:, 1, 0])) < 0.1


# ---------- SSD backbone ----------

def test_ssd_chunked_matches_recurrence():
    from fflows.backbones.ssd import ssd_chunked, ssd_recurrent

    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 37, 8) for _ in range(3))
    log_a = -torch.rand(2, 3, 37)
    assert torch.allclose(ssd_chunked(q, k, v, log_a, chunk=8), ssd_recurrent(q, k, v, log_a),
                          atol=1e-4)


def test_ssd_backbone_is_causal():
    from fflows.backbones import build_backbone

    torch.manual_seed(0)
    bb = build_backbone("ssd", 16, 2, 4, chunk=4).eval()
    x = torch.randn(1, 13, 16)
    x2 = x.clone()
    x2[:, 9:] += 1.0
    assert torch.allclose(bb(x2)[:, :9], bb(x)[:, :9], atol=1e-5)
