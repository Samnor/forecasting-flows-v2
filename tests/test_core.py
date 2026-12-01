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
    assert not r["failed"] and {"crps_sum", "crps_marginal", "energy_score", "variogram_score",
                                "energy_score_path", "variogram_temporal",
                                "coverage_sum_90"} <= set(r["metrics"])
    assert r["metrics_version"] == 2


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


def test_unbiased_energy_score_differs_by_the_diagonal_term():
    from fflows.metrics import _energy

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(30, 4)), rng.normal(size=4)
    S = len(x)
    t2u = np.mean([np.linalg.norm(x[i] - x[j]) for i in range(S) for j in range(S) if i != j])
    old = np.linalg.norm(x - y, axis=-1).mean() - 0.5 * np.sqrt(
        ((x[:, None] - x[None]) ** 2).sum(-1)).mean()  # metrics version 1
    assert _energy(x, y, unbiased=False) == pytest.approx(old)
    assert _energy(x, y) == pytest.approx(old - 0.5 * t2u / S)


def test_path_scores_see_temporal_dependence_per_step_scores_do_not():
    from fflows.metrics import energy_score_path, variogram_temporal

    rng = np.random.default_rng(0)
    H, N, S, W = 12, 3, 200, 40
    # each series is a constant level over the horizon: strong dependence across time only
    targets = [np.repeat(rng.normal(size=(1, N)), H, 0) for _ in range(W)]
    right = [np.repeat(rng.normal(size=(S, 1, N)), H, 1) for _ in range(W)]
    wrong = [rng.normal(size=(S, H, N)) for _ in range(W)]  # same marginals, no time dependence
    assert variogram_temporal(targets, right) < variogram_temporal(targets, wrong)
    assert energy_score_path(targets, right) < energy_score_path(targets, wrong)
    es_r, es_w = energy_score(targets, right), energy_score(targets, wrong)
    assert abs(es_r - es_w) < 0.05 * es_w  # per-step energy score can barely tell them apart


def test_calibration_of_a_correct_forecast_with_ties():
    from fflows.metrics import pit_histograms

    rng = np.random.default_rng(1)
    def draw(*shape):  # half exact zeros, like Solar at night
        return np.where(rng.uniform(size=shape) < 0.5, 0.0, rng.gamma(2, 1, size=shape))
    targets = [draw(24, 20) for _ in range(30)]
    samples = [draw(200, 24, 20) for _ in range(30)]
    pw = per_window_scores(targets, samples)
    # randomised PIT stays uniform despite the ties; interval coverage over-covers with ties
    # (the 5% quantile is an exact 0), which is why the PIT is reported too
    assert np.allclose(pit_histograms(pw)["marginal"], 0.1, atol=0.01)
    assert aggregate_windows(pw)["coverage_marginal_90"] > 0.9
    cont_t = [rng.gamma(2, 1, size=(24, 20)) for _ in range(30)]
    cont_s = [rng.gamma(2, 1, size=(200, 24, 20)) for _ in range(30)]
    m = aggregate_windows(per_window_scores(cont_t, cont_s))
    assert m["coverage_marginal_90"] == pytest.approx(0.9, abs=0.02)
    assert m["coverage_marginal_50"] == pytest.approx(0.5, abs=0.02)


def test_per_window_scores_aggregate_to_all_metrics():
    rng = np.random.default_rng(0)
    targets = [rng.gamma(2, 1, size=(6, 5)) for _ in range(3)]
    samples = [t[None] + rng.normal(0, 1, size=(40, 6, 5)) for t in targets]
    scales = [rng.uniform(0.5, 2, size=5) for _ in range(3)]
    pw = per_window_scores(targets, samples, scales)
    assert len(pw) == 3 and len(pw[0]["energy_steps"]) == 6
    agg = aggregate_windows(pw)
    ref = {"crps_sum": crps_sum(targets, samples), "crps_marginal": crps_marginal(targets, samples),
           "energy_score": energy_score(targets, samples, scales),
           "variogram_score": variogram_score(targets, samples, scales)}
    for k, v in ref.items():
        assert agg[k] == pytest.approx(v, rel=1e-12)
    assert all_metrics(targets, samples, scales) == agg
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


# ---------- statistics ----------

def test_permutation_test_exact_values():
    from fflows.stats import permutation_test

    # complete separation at 3 vs 3: only 2 of C(6,3) = 20 splits are as extreme (two-sided)
    assert permutation_test([1, 2, 3], [10, 11, 12]) == pytest.approx(2 / 20)
    assert permutation_test([1, 2, 3], [10, 11, 12], alternative="less") == pytest.approx(1 / 20)
    assert permutation_test([5, 5, 5], [5, 5, 5]) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=10), rng.normal(size=10)
    assert 0 < permutation_test(x, y) <= 1  # exact path at 10 vs 10 (184,756 splits)


def test_holm_matches_hand_computation():
    from fflows.stats import holm

    # sorted p = .01, .02, .04 with m = 3 -> .03, .04, .04 (monotone)
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_tost_detects_equivalence_and_its_absence():
    from fflows.stats import tost

    rng = np.random.default_rng(0)
    a, b = 10 + 0.01 * rng.normal(size=10), 10 + 0.01 * rng.normal(size=10)
    assert tost(a, b, margin=0.1) < 0.05
    assert tost(a, b + 1.0, margin=0.1) > 0.5


def test_window_paired_bootstrap_on_per_window_scores():
    from fflows.stats import window_paired_bootstrap

    rng = np.random.default_rng(0)
    targets = [rng.gamma(2, 1, size=(4, 3)) for _ in range(5)]

    def runs(bias):
        return [per_window_scores(targets, [t[None] + bias + rng.normal(0, 1, size=(30, 4, 3))
                                            for t in targets]) for _ in range(4)]
    good, bad = runs(0.0), runs(2.0)
    diff, _lo, hi, p_better, won, W = window_paired_bootstrap(good, bad, "crps_sum", reps=200)
    assert diff < 0 and hi < 0 and p_better > 0.95 and won == W == 5


# ---------- zero gate ----------

def test_zero_gate_uses_only_the_matching_past_hours():
    from fflows.postprocess import apply_zero_gate, zero_gate

    period, days, H = 24, 7, 24
    hist = np.ones((period * 10, 3))
    hist[3::period, 0] = 0  # series 0: zero at hour 3 every day
    hist[3::period, 1] = 0  # series 1: same, except 2 days ago
    hist[-2 * period + 3, 1] = 5.0
    hist[5::period, 2] = 0  # series 2: zero at hour 5, but only for the last 6 days
    hist[-7 * period + 5, 2] = 1.0
    m = zero_gate(hist, H, period, days)
    assert m.shape == (H, 3) and m.sum() == 1 and m[3, 0]
    # longer than one period: step 27 is hour 3 of the day after tomorrow, still from the past
    assert zero_gate(hist, 2 * period, period, days)[period + 3, 0]
    # not enough history -> no gating
    assert not zero_gate(hist[: 3 * period], H, period, days).any()
    s = np.random.default_rng(0).normal(size=(5, H, 3)).astype(np.float32)
    g = apply_zero_gate(s, m)
    assert (g[:, 3, 0] == 0).all() and np.array_equal(g[:, ~m], s[:, ~m]) and g.dtype == s.dtype


def test_paired_permutation_test_exact_values():
    from fflows.stats import paired_permutation_test

    a, b = np.arange(10.0), np.arange(10.0) + 1  # every seed better by 1: 2 of 2^10 flips as extreme
    assert paired_permutation_test(a, b) == pytest.approx(2 / 1024)
    assert paired_permutation_test(a, a) == pytest.approx(1.0)


def test_run_with_zero_gate(tmp_path):
    from fflows.train import run_name

    ds = make_synthetic()
    cfg = Config(dataset="synthetic", backbone="lstm", head="gaussian", epochs=1, batches_per_epoch=2,
                 num_samples=5, d_model=16, device="cpu", out=str(tmp_path), zero_gate_days=2)
    run(cfg)
    f = np.load(tmp_path / run_name(cfg) / "forecasts.npz")
    from fflows.postprocess import zero_gate
    for w, s in zip(ds.test_windows, f["samples"]):
        m = zero_gate(w[: -ds.horizon], ds.horizon, ds.periods[0], 2)
        assert (s[:, m] == 0).all()


# ---------- E4: Chronos-2 quantiles as inputs ----------

def _fake_cache(tmp_path, ds, Q=3, stride=5):
    T, H, N = ds.train.shape[0], ds.horizon, ds.num_series
    origins = np.arange(200, T - H + 1, stride)
    rng = np.random.default_rng(0)
    path = tmp_path / "cache.npz"
    np.savez(path, levels=np.linspace(0.1, 0.9, Q), train_origins=origins,
             train_q=rng.normal(size=(len(origins), Q, H, N)).astype(np.float32),
             test_q=rng.normal(size=(len(ds.test_windows), Q, H, N)).astype(np.float32))
    return path, origins


def test_cached_origin_sampler_aligns_windows_with_origins(tmp_path):
    from fflows.data import CachedOriginSampler

    ds = make_synthetic()
    path, origins = _fake_cache(tmp_path, ds)
    z = np.load(path)
    s = CachedOriginSampler(ds.train, 168, ds.horizon, ds.periods, origins, z["train_q"])
    b = s.sample(8, torch.Generator().manual_seed(0))
    for i in range(8):  # find the origin from the data and check the matching cached forecast
        o = next(o for o in origins if np.allclose(ds.train[o - 168 : o], b.past[i].numpy())
                 and np.allclose(ds.train[o : o + ds.horizon], b.future[i].numpy()))
        k = int(np.where(origins == o)[0][0])
        assert np.allclose(b.extra[i].numpy(), z["train_q"][k])


def test_horizon_model_uses_extra_quantiles_and_runs_end_to_end(tmp_path):
    from fflows.horizon import HorizonForecaster

    ds = make_synthetic()
    path, _ = _fake_cache(tmp_path, ds)
    m = HorizonForecaster(ds.num_series, ds.num_time_features, ds.horizon, extra_quantiles=3)
    b = eval_batch(ds.test_windows[0], m.past_len, ds.horizon, ds.periods,
                   extra=np.load(path)["test_q"][0])
    scale = m.scale_of(b.past)
    c1 = m._cond(b, scale)
    b.extra = b.extra + 1.0
    assert not torch.allclose(c1, m._cond(b, scale))
    with pytest.raises(ValueError):
        m._cond(type(b)(b.past, b.future, b.time_feat), scale)
    r = run(Config(dataset="synthetic", backbone="series", head="flow_matching", epochs=1,
                   batches_per_epoch=2, num_samples=4, d_model=16, num_heads=2, device="cpu",
                   out=str(tmp_path), chronos_cache=str(path), head_kw={"steps": 2}))
    assert np.isfinite(r["metrics"]["crps_sum"])
