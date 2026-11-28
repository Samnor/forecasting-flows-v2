# Results, Nov 2026: V1 replication and first V2 approaches

All runs were done on one Apple M5 Pro (MPS GPU + CPU, 48 GB), 28–29 Nov 2026. The code is
at the commit that adds this file. Raw per-run results are in `runs/` (git-ignored); the
aggregated tables are in [`results/summary.md`](../results/summary.md), with per-run rows in
`results/summary.json`. Lower is better for every metric.

**Headline**

1. **Zero-shot Chronos-2 beats everything, with no training.**
   - Electricity CRPS-sum is 0.0150, against 0.0207 for Rasul et al. and 0.025 for V1.
   - Solar CRPS-sum is 0.264, against 0.301 for Rasul et al. and 0.394 for V1.
   - Caveat: these datasets may be in Chronos-2's pretraining data (see §4).
2. **A faithful TMAF/RMAF replication is fragile.** Every run is counted here; V1 kept the best
   20 of 30.
   - Solar: the MAF collapses onto the night-time zeros and 18 of 20 runs explode.
   - Electricity: Transformer-MAF is stable at 0.032 ± 0.003. The Reformer variants explode in
     3–4 of 5 runs.
3. **Flow matching fixes Solar but not Electricity.**
   - Solar: a flow-matching head gives 0.314 ± 0.018 with no failures, close to Rasul et al.'s
     0.301.
   - Electricity: the same head reaches only 0.06–0.11, so the MAF remains the better trained
     head there.
4. **V1's memory conclusion reverses.** V1 found the Reformer used 7–8× more memory. Measured
   from the allocator over a whole training step, the reversible LSH Reformer keeps *less*
   activation memory than the Transformer. Its real cost is speed: it is about 3× slower per
   step (§3).

## 1. V1 Exp 1: CRPS-sum benchmark (replication)

Settings follow Rasul et al. (2021, App. D) and pytorch-ts TransformerTempFlow:
- Model: context 24, lags {1, 24, 168}, d_model 32, 8 heads, 3 layers, dropout 0.1.
- Flow: MAF with 3 blocks, hidden size 100, BatchNorm.
- Training: batch 64 × 100 batches × 40 epochs, lr 1e-3, 100 forecast samples, 7 rolling test
  windows.
- Every model has 5 seeds and all of them are reported. "Failed" means NaN/inf output, or
  samples beyond 100× the largest value in the window. V1 counted only NaN/inf.

| CRPS-sum | Solar | Electricity |
|---|---|---|
| Rasul et al. 2021, Transformer-MAF (20 runs, ± s.e.) | 0.301 ± 0.014 | 0.0207 ± 0.000 |
| Rasul et al. 2021, LSTM-MAF | 0.315 ± 0.023 | 0.0208 ± 0.000 |
| V1 (2022), Transformer-MAF (best 20 of 30, ± std) | 0.394 ± 0.036 | 0.025 ± 0.002 |
| V1 (2022), Reformer-MAF | 0.394 ± 0.036 | 0.025 ± 0.001 |
| V1 (2022), LSH-Transformer-MAF | 0.447 ± 0.032 | 0.030 ± 0.002 |
| V1 (2022), LSTM-MAF | 0.361 ± 0.029 | 0.024 ± 0.004 |
| **This replication**, Transformer-MAF | 1.08 ± 0.09 (**5/5 failed**) | **0.0324 ± 0.0033** (0/5) |
| Reformer-MAF (reversible + LSH) | 1.13 ± 0.14 (4/5) | 0.229 ± 0.144 (4/5); ok run 0.030 |
| LSH-Transformer-MAF | 1.30 ± 0.15 (5/5) | 0.221 ± 0.157 (3/5); median 0.060 |
| LSTM-MAF | 1.31 ± 0.17 (4/5) | 0.146 ± 0.075 (2/5); ok runs 0.038 ± 0.012 |

What happened, and why:

- **Solar failure: the flow collapses onto exact zeros.** Solar is 50% exact zeros (night). The
  training NLL keeps falling to about −4 nats per dimension, because the flow concentrates mass
  on those zeros.
  - Even *teacher-forced one-step* samples explode during the day: values of 400–800 in scaled
    units, where the truth is at most 26. So the cause is the MAF's sequential inverse
    extrapolating from sharp learned conditionals, not autoregressive feedback.
  - My MAF matches pytorch-ts structurally: same masks, BatchNorm bijections, sequential
    inverse, no clamp. The differences are ELU vs ReLU, the conditioning path, and the
    decoder-only backbone (§5).
  - Adding Gaussian jitter to the training targets (σ = 0.05 in scaled units) gives 0.384 on
    Solar, very close to V1's 0.394. That suggests pytorch-ts had some effective smoothing,
    though I can't pin down what.
- **Electricity failures: extreme scaled values.** One series reaches ~830× its 24-step context
  scale in the first test window. Mean scaling over 24 steps (GluonTS `MeanScaler`, as in Rasul
  et al.) lets a few series explode, and the autoregressive loop compounds it.
- **Run selection matters.** The best single runs are close to the published numbers:
  LSH-Transformer-MAF seed 3 gives 0.0206 and LSTM-MAF seed 0 gives 0.0232. With 3–4 of 5
  Reformer runs exploding, keeping the best 20 of 30 (V1) or reporting standard errors over
  surviving runs changes the picture a lot.
- **A sampling bug in my first version, fixed before the grid ran.** Right-padding the sequence
  for LSH sent every pad token to the same hash bucket. Real tokens in that bucket then had
  nothing valid to attend to, and samples exploded after one epoch. Sampling now always runs the
  backbone over the full fixed-length window, filling not-yet-sampled steps with the latest
  value. This is exactly equivalent for causal backbones: TMAF gives an identical CRPS-sum,
  0.042288, either way.

## 2. V1 Exp 2: layer count × reversibility (Electricity, 20 fixed epochs, 5 seeds)

| CRPS-sum | 3 layers | 6 layers |
|---|---|---|
| Transformer-MAF | 0.0329 ± 0.0031 (0/5 failed) | 0.0339 ± 0.0049 (1/5) |
| Reformer-MAF, full attention (reversible only) | 0.086 ± 0.046 (1/5) | 0.415 ± 0.239 (3/5); ok runs 0.0227 ± 0.0003 |

This reproduces V1 qualitatively: the Transformer is the stable one, and the reversible model
fails more often, increasingly so with depth. The two surviving 6-layer reversible runs are the
best trained Electricity results in this study (0.0227).

## 3. V1 Exp 2–3: memory and speed

MEMORY_SECTION

## 4. New approaches (V2)

### 4.1 Zero-shot foundation model: Chronos-2 (`amazon/chronos-2`, MPS)

- Context: 2048 steps. The model outputs 21 quantiles per series and step.
- Joint samples (100 per window) come from one of three couplings:
  - a Gaussian copula fitted to first differences of the last 168 context steps;
  - a *residual* copula: Chronos-2's own PIT errors from 14 backtest days inside each context,
    with 0.3 shrinkage;
  - independent sampling.

| CRPS-sum | Solar | Electricity |
|---|---|---|
| Seasonal naive + Gaussian copula | 0.411 | 0.0255 |
| Chronos-2, univariate + Gaussian copula | 0.270 | 0.0167 |
| Chronos-2, multivariate group + Gaussian copula | **0.264** | 0.0175 |
| Chronos-2, multivariate group + residual copula | 0.266 | 0.0155 |
| Chronos-2, multivariate group, independent | 0.351 | **0.0150** |

| Other metrics (multivariate group, residual copula) | Solar | Electricity |
|---|---|---|
| marginal CRPS | 0.298 | 0.040 |
| energy score | 2.96 | 2.42 |
| variogram score | 0.062 | 0.019 |

The trained models compare as follows:
- Marginal CRPS: best trained models are 0.396 on Solar (Transformer + flow matching) and 0.054
  on Electricity (TMAF + jitter).
- Energy score: best trained models are 3.87 on Solar and 10.7 on Electricity.

So Chronos-2 wins on every metric, on both datasets, without any training. Notes:
- **The copula matters for CRPS-sum on Solar.** The independent version is 0.351; with a copula
  it is 0.264. Solar series are strongly co-moving (weather), and that only shows up in the sum.
- **The plain Gaussian copula hurts on Electricity** (0.0175 vs 0.0150 independent). Correlations
  of raw first differences mostly encode the shared daily cycle, which the marginals already
  capture. The residual copula estimates correlation of the *errors* instead, and is near-best
  on both datasets. It is the default to use.
- **Contamination is likely.** Electricity and Solar, or close variants, are standard
  benchmarks and probably appear in Chronos-2's pretraining corpus. Chronos-2 is reported to
  train on part of GIFT-Eval's training data. Treat these numbers as an upper bound on
  zero-shot skill.
- **Cost:** 17–57 s per dataset for all 7 windows on MPS. The residual copula adds 14 backtest
  forecasts per window (4–17 min).

### 4.2 Trained models with 2026-style components (3 seeds each)

| CRPS-sum (failed runs) | Solar | Electricity |
|---|---|---|
| Transformer-MAF + jitter 0.05 | 0.384 ± 0.013 (0/3) | 0.0302 ± 0.0047 (1/3); ok runs 0.0265 |
| **Transformer + flow-matching head** | **0.314 ± 0.018** (0/3) | 0.108 ± 0.024 (0/3) |
| SSD (Mamba-2-style) + flow matching | 0.384 ± 0.060 (0/3) | 0.074 ± 0.002 (1/3) |
| Transformer + flow matching, context 168 | 0.443 ± 0.039 (0/3) | 0.057 ± 0.002 (0/3) |
| SSD + flow matching, context 168 | 0.373 ± 0.020 (0/3) | 0.059 ± 0.003 (0/3) |
| Transformer + flow matching, asinh | 0.404 ± 0.106 (0/3), median 0.300 | 0.060 ± 0.006 (0/3) |
| SSD + flow matching, asinh | 0.379 ± 0.041 (0/3) | ASINH_SSD_ELEC |
| Transformer-MAF, asinh | NaN (3/3) | NaN (ASINH_TMAF_ELEC) |

Findings:
- **Flow matching is the robust head on Solar.** It is stable on every seed, and 0.314 nearly
  matches Rasul et al.'s 0.301. It doesn't care about point masses: it regresses a velocity field
  instead of maximising a density that can collapse. Sampling is also cheap: 32 midpoint steps,
  i.e. 64 MLP evaluations per time step, against 3 × N sequential MADE passes for the MAF.
- **Flow matching underfits on Electricity**: marginal CRPS is about 0.24 against 0.06 for the
  MAF.
  - Longer context (168) and asinh-stabilised targets each roughly halve the error, to about
    0.06. Even so, the MAF stays well ahead.
  - The likely causes are the squared-error objective being dominated by a few extreme series,
    and a plain MLP velocity field over 370 dimensions being too weak. Likely next fixes: a
    per-series robust scale, a factorised or attention velocity field across series, and more
    training steps.
- **MAF + asinh is a dead end.** Training is fine, but sinh turns any large MAF sample into
  infinity at sampling time.
- **Pure-PyTorch SSD is competitive with the Transformer**, not better, at short context. It is
  verified against the exact recurrence in the tests. With context 168 on Solar, SSD (0.373)
  beats the Transformer (0.443).
- **Longer context hurt the Transformer on Solar** (0.314 → 0.443) and helped both backbones on
  Electricity. With only 7009 training steps on Solar, more context mostly means fewer distinct
  windows and more overfitting.

## 5. Caveats

- **Few seeds.** Exp 1 and 2 have 5 seeds and V2 has 3; Rasul et al. used 20. Many differences
  above are within noise. That's why failure counts and medians are reported alongside means.
- **Backbone shape differs.** Every backbone is decoder-only and causal, over context + horizon.
  TMAF and RMAF in Rasul et al. and V1 are encoder-decoder. Teacher-forced training is over all
  positions.
- **One test protocol.** 7 rolling windows × 24 steps, 100 samples, CRPS-sum computed as
  GluonTS `m_sum_mean_wQuantileLoss`. The energy and variogram scores normalise each series by
  its mean |history| in that window.
- **Mixed devices.** MPS and CPU runs of the same config differ slightly numerically. Each run
  records its device. Wall-clock times inside the grids are contended (up to 10 concurrent
  runs); use §3 for speed.
- **TimesFM-3, Timestral, TiRex not run yet** (adapters TODO). The CUDA-only backbones
  (Gated DeltaNet, Mamba-2 kernels, xLSTM) are not covered either. SSD is the Mac stand-in for
  Mamba-2.

## 6. Suggested next steps

1. Re-run the best V2 candidates with 10+ seeds: TMAF + jitter on Electricity, and Transformer +
   flow matching on Solar.
2. Make the flow-matching head work on Electricity: per-series robust scaling, a cross-series
   attention velocity field, longer training.
3. **E4:** use Chronos-2 (frozen) as the backbone and train a flow or copula head on its
   embeddings or quantiles. Chronos-2 already wins on marginals, and the remaining question is
   the joint distribution.
4. Add TimesFM-3 and Timestral adapters, and check pretraining contamination for Solar and
   Electricity.
5. On a CUDA machine: repeat §3 with FlashAttention and the fused Gated DeltaNet and Mamba-2
   kernels, which is the real 2026 version of V1's efficiency question.
