# Results, Nov 2026: V1 replication and V2 approaches

All runs were done on one Apple M5 Pro (MPS GPU + CPU, 48 GB), 28–29 Nov 2026. Each run
records its config, device and git revision in its `results.json`. Raw per-run results are in
`runs/` (git-ignored); the aggregated tables are in
[`results/summary.md`](../results/summary.md), with per-run rows in `results/summary.json`.
Lower is better for every metric.

Contents: [Headline](#headline) · [1. Replication](#1-v1-exp-1-crps-sum-benchmark-replication)
· [2. Layers × reversibility](#2-v1-exp-2-layer-count--reversibility-electricity-20-fixed-epochs-5-seeds)
· [3. Memory and speed](#3-v1-exp-23-memory-and-speed)
· [4. New approaches](#4-new-approaches-v2) · [5. Caveats](#5-caveats)
· [6. Next steps](#6-suggested-next-steps)

## Headline

1. **Pretrained Chronos-2 beats everything, with no training here, but it has seen these
   datasets.**
   - Electricity CRPS-sum is 0.0150, against 0.0207 for Rasul et al. and 0.025 for V1.
   - Solar CRPS-sum is 0.264, against 0.301 for Rasul et al. and 0.394 for V1.
   - Caveat: Chronos-2's training corpus includes Electricity and Solar (see §4.1), so these
     are in-domain numbers, not zero-shot ones.
2. **A faithful TMAF/RMAF replication is fragile.** Every run is counted here; V1 kept the best
   20 of 30.
   - Solar: the MAF collapses onto the night-time zeros and 18 of 20 runs explode.
   - Electricity: Transformer-MAF is stable at 0.032 ± 0.003. The Reformer variants explode in
     3–4 of 5 runs.
3. **Round 1: per-step flow matching fixes Solar's stability, not Electricity's accuracy.**
   At 10 seeds (§4.3) the first-round models are statistically indistinguishable:
   - Solar: the four best land at 0.34–0.38 CRPS-sum with 0/10 failures each. The 3-seed 0.314
     for Transformer + flow matching was a lucky draw; at 10 seeds it is 0.355.
   - Electricity: the flow-matching head reaches only 0.06–0.11. MAF + jitter (0.030) and plain
     MAF (0.036) do not differ significantly, and neither reaches V1's 0.025.
4. **V1's memory conclusion reverses.** V1 found the Reformer used 7–8× more memory. Measured
   from the allocator over a whole training step, the reversible Reformer keeps 3.5–9× *less*
   backbone activation memory than the Transformer, and about 100× less at context 3072. All of
   the saving comes from reversibility; LSH alone *adds* memory below context ~150. Its real
   cost is speed: 2.5–3.5× slower per step at V1's context lengths. A pure-PyTorch Mamba-2-style
   SSD backbone scales linearly and is the fastest model from context ≈ 768 (§3).
5. **Round 2 (§4.4) produced the first significant wins among trained models.** At 10 seeds,
   with exact permutation tests Holm-corrected over all 13 comparisons (§4.5):
   - Solar: a Transformer with an **energy-score head** reaches 0.277 [0.246, 0.308], the lowest
     mean of any trained model and below Rasul et al.'s 0.301.
     - It is significantly better than MAF + jitter (Holm p = 0.012).
     - Against the flow-matching models it is unresolved (Holm p ≥ 0.08).
     - Its interval includes 0.301 and Chronos-2's 0.264.
   - Electricity: a **whole-horizon, series-token flow-matching model** (asinh targets) reaches
     0.0311 [0.0300, 0.0323], level with MAF + jitter on CRPS-sum. Formal equivalence within
     ±0.003 is not shown. It has 0/10 failures, the tightest interval of any trained model, and
     a significantly better variogram score (0.100 vs 0.145, Holm p < 0.001).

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

All numbers come from `scripts/memory_sweep.py` (CSVs in `results/memory_*.csv`). They were
measured on MPS with nothing else running, using random data of the Electricity shape (N = 370
series, 24-step horizon). Two quantities are reported, both relative to the allocation before
the step (weights and optimiser state excluded):
- **Activation memory:** memory still allocated after the forward pass, i.e. what is kept alive
  for backward.
- **Sampled peak:** the highest allocation sampled after every module forward and every gradient
  accumulation during one training step.
"Backbone" is the backbone alone; "full" adds the MAF head and input projection. Times are the
median of 3 runs.

### 3.1 Layer count × reversibility (V1 Exp 2): batch 64, context 24

| Layers | 3 | 4 | 5 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| Transformer backbone activations (MB) | 67 | 83 | 100 | 116 | 148 | 213 |
| Reversible Reformer (full attention) activations (MB) | 19 | 19 | 19 | 19 | 19 | 19 |
| Transformer train step (ms) | 20 | 20 | 22 | 23 | 26 | 32 |
| Reversible Reformer train step (ms) | 58 | 73 | 89 | 105 | 134 | 198 |

- **Memory:** reversible layers do what they promise. Activation memory is constant in depth
  (peak 65 MB), and already lower than the Transformer's at 3 layers.
- **Time:** the cost is recomputing the forward pass during backward. At 12 layers the
  reversible model is about 6× slower per step.
- **Agreement with V1:** V1 also saw reversible memory staying flat as layers were added.
  V1's other finding, a 7–8× memory *overhead*, does not reproduce.

### 3.2 Context length × LSH (V1 Exp 3): batch 64, contexts 24–192 (sequence 48–216)

Backbone activation memory, with full-model activation memory in brackets, in MB:

| Context | 24 | 48 | 96 | 144 | 192 |
|---|---|---|---|---|---|
| Transformer (SDPA) | 67 (179) | 125 (293) | 284 (563) | 506 (893) | 789 (1295) |
| Reformer (reversible + LSH) | 19 (132) | 29 (199) | 48 (331) | 66 (453) | 87 (593) |
| LSH, non-reversible | 146 (258) | 220 (389) | 365 (645) | 510 (897) | 663 (1167) |
| Reversible, full attention | 19 (131) | 29 (197) | 48 (327) | 66 (453) | 87 (593) |
| SSD (pure PyTorch) | 108 (220) | 195 (364) | 251 (529) | 366 (751) | 482 (987) |
| LSTM | 25 (137) | 36 (205) | 61 (339) | 84 (471) | 110 (616) |

| Train step (ms) | 24 | 192 |
|---|---|---|
| Transformer | 20 | 82 |
| Reformer (reversible + LSH) | 68 | 206 |
| LSH, non-reversible | 53 | 158 |
| SSD | 21 | 78 |
| LSTM | 15 | 54 |

- **The memory saving comes entirely from reversibility.** With or without LSH, the reversible
  model has identical activation memory.
- **LSH alone costs memory at these lengths.** Non-reversible LSH uses *more* than the
  Transformer up to context ≈ 144: its hashing, sorting and chunk buffers outweigh what it saves
  on attention. This is the part of V1's conclusion that holds: below ~1000 tokens, LSH doesn't
  pay for itself.
- **So V1's 7–8× overhead for the Reformer looks like a measurement artefact.** V1 sampled
  `memory_allocated` at different hand-picked points inside each model. Under an
  allocator-based measurement over a whole step, the reversible Reformer keeps 3.5–9× less
  backbone activation memory than the Transformer. The full model, including the MAF head, keeps
  1.4–2.2× less. Its real cost is 2.5–3.5× slower steps.

### 3.3 Long contexts (extension): batch 8, contexts 24–6144

| Context | 24 | 192 | 768 | 1536 | 3072 | 6144 |
|---|---|---|---|---|---|---|
| Transformer backbone activations (MB) | 8 | 99 | 1,129 | 4,260 | 16,285 | OOM (>62 GB) |
| Reformer (reversible + LSH) | 2 | 11 | 39 | 78 | 156 | 305 |
| SSD | 13 | 63 | 211 | 411 | 814 | 1,620 |
| LSTM | 3 | 14 | 50 | 99 | 197 | 387 |
| **Train step (ms):** Transformer | 11 | 17 | 68 | 221 | 798 | – |
| Reformer | 45 | 73 | 156 | 239 | 378 | 955 |
| SSD | 12 | 20 | 47 | 90 | 187 | 490 |
| LSTM | 11 | 20 | 58 | 114 | 225 | 442 |
| **One forecast step, full-window forward (ms):** Transformer | 1.7 | 1.7 | 31 | 109 | 456 | – |
| SSD | 1.4 | 2.7 | 7.1 | 13 | 24 | 50 |

- **Transformer memory is quadratic on MPS.** PyTorch's SDPA has no FlashAttention-style kernel
  for this case, so the L×L attention matrix is materialised. That gives 16 GB of activations at
  context 3072 and out-of-memory at 6144, even at batch 8.
- **The linear-memory models scale as theory says.** The Reformer is the leanest, about 100×
  less than the Transformer at 3072. SSD gives the best speed: from context 768 its training
  steps are the fastest, and its forecast forward pass is 19× faster than the Transformer's at
  3072.
- **Reformer vs SSD.** At long context the Reformer finally beats the Transformer on time too.
  SSD is still 2× faster than the Reformer and needs no hashing.
- **CUDA caveat.** On a CUDA GPU, FlashAttention makes exact attention memory linear, so 3.3
  overstates the Transformer's memory problem for 2026 CUDA hardware. Re-running this table with
  FlashAttention and the fused Gated DeltaNet and Mamba-2 kernels is the main open item.

**Bottom line on V1's research question,** "can TMAF be made more efficient by swapping in a
Reformer?":
- On *memory*: yes, at every length tested. The gain comes from reversible layers, not LSH.
- On *time*: no below a few thousand steps.
- A 2026 linear-recurrent backbone (SSD / Mamba-2-style) gets most of the memory benefit with
  *faster* steps than the Transformer from context ≈ 768. It also matches TMAF's accuracy at
  context 24 with a flow-matching head on Solar (§4.2).

## 4. New approaches (V2)

### 4.1 Pretrained foundation model, no fine-tuning: Chronos-2 (`amazon/chronos-2`, MPS)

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

The best trained models, as 10-seed means after round 2 (§4.4), for comparison:
- Marginal CRPS: 0.353 on Solar (energy-score head) and 0.057 on Electricity (whole-horizon FM,
  asinh).
- Energy score: 3.56 on Solar (energy-score head) and 11.3 on Electricity (whole-horizon FM,
  asinh).
- Variogram score: 0.076 on Solar and 0.100 on Electricity (both whole-horizon FM, asinh).

So Chronos-2 wins on every metric, on both datasets, without any training here. Notes:
- **The copula matters for CRPS-sum on Solar.** The independent version is 0.351; with a copula
  it is 0.264. Solar series are strongly co-moving (weather), and that only shows up in the sum.
- **The plain Gaussian copula hurts on Electricity** (0.0175 vs 0.0150 independent). Correlations
  of raw first differences mostly encode the shared daily cycle, which the marginals already
  capture. The residual copula estimates correlation of the *errors* instead, and is near-best
  on both datasets. It is the default to use.
- **These are in-domain results, not zero-shot.** Chronos-2's paper lists Electricity (370
  series) and NREL Solar (5,166 series) in its training corpus
  ([arXiv:2510.15821](https://arxiv.org/abs/2510.15821), Table 6); only GIFT-Eval's test
  portions are excluded. Whether our exact test windows overlap is not checked. Treat these
  numbers as an upper bound on zero-shot skill.
- **Cost:** 17–57 s per dataset for all 7 windows on MPS. The residual copula adds 14 backtest
  forecasts per window (4–17 min).

### 4.2 Trained models with 2026-style components (first pass, 3 seeds each; see §4.3 for 10 seeds)

| CRPS-sum (failed runs) | Solar | Electricity |
|---|---|---|
| Transformer-MAF + jitter 0.05 | 0.384 ± 0.013 (0/3) | 0.0302 ± 0.0047 (1/3); ok runs 0.0265 |
| **Transformer + flow-matching head** | **0.314 ± 0.018** (0/3) | 0.108 ± 0.024 (0/3) |
| SSD (Mamba-2-style) + flow matching | 0.384 ± 0.060 (0/3) | 0.074 ± 0.002 (1/3) |
| Transformer + flow matching, context 168 | 0.443 ± 0.039 (0/3) | 0.057 ± 0.002 (0/3) |
| SSD + flow matching, context 168 | 0.373 ± 0.020 (0/3) | 0.059 ± 0.003 (0/3) |
| Transformer + flow matching, asinh | 0.404 ± 0.106 (0/3), median 0.300 | 0.060 ± 0.006 (0/3) |
| SSD + flow matching, asinh | 0.379 ± 0.041 (0/3) | 0.055 ± 0.001 (0/3) |
| Transformer-MAF, asinh | NaN (3/3) | NaN (3/3) |

Findings:
- **Flow matching is the robust head on Solar.** It is stable on every seed. The 3-seed 0.314
  looked close to Rasul et al.'s 0.301, but did not hold up at 10 seeds (§4.3).
  - It doesn't care about point masses: it regresses a velocity field instead of maximising a
    density that can collapse.
  - Sampling is cheap: 32 midpoint steps, i.e. 64 MLP evaluations per time step, against 3 × N
    sequential MADE passes for the MAF.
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

### 4.3 Ten-seed confirmation (29 Nov 2026)

The most promising models were extended to 10 seeds (seeds 0–9; earlier seeds reused; grid
`confirm10` in `scripts/run_grid.py`). Intervals are 95% percentile-bootstrap CIs of the mean
over seeds (all runs, failed ones included); failure-rate intervals are Wilson 95%. Full table:
the first two sections of [`results/summary.md`](../results/summary.md).

| Model (10 seeds) | Dataset | Failed | CRPS-sum mean [95% CI] | Median | Energy | Variogram |
|---|---|---|---|---|---|---|
| Transformer + FM, asinh | Solar | 0 (0–28%) | 0.335 [0.281, 0.413] | **0.292** | 4.03 ± 0.28 | 0.125 ± 0.007 |
| SSD + FM | Solar | 0 (0–28%) | **0.338** [0.308, 0.377] | 0.314 | 4.16 ± 0.13 | 0.131 ± 0.006 |
| Transformer + FM | Solar | 0 (0–28%) | 0.355 [0.318, 0.399] | 0.334 | 4.26 ± 0.18 | 0.132 ± 0.006 |
| Transformer-MAF + jitter | Solar | 0 (0–28%) | 0.377 [0.342, 0.417] | 0.377 | 4.17 ± 0.18 | **0.091 ± 0.004** |
| Transformer-MAF + jitter | Electricity | 2 (6–51%) | **0.030** [0.026, 0.035] | 0.029 | 11.8 ± 0.7 | 0.142 ± 0.015 |
| Transformer-MAF | Electricity | 1 (2–40%) | 0.036 [0.029, 0.043] | 0.031 | 13.8 ± 4.8 | 0.123 ± 0.054 |
| *Chronos-2, in-domain (§4.1)* | *Solar* | – | *0.264* | | | |
| *Chronos-2, in-domain (§4.1)* | *Electricity* | – | *0.0150* | | | |

Bootstrap differences of means (A − B, 95% CI):

| Comparison | Δ CRPS-sum | P(A better) |
|---|---|---|
| Electricity: MAF + jitter − MAF | −0.0053 [−0.0137, +0.0029] | 0.90 |
| Solar: SSD + FM − Transformer + FM | −0.017 [−0.071, +0.037] | 0.73 |
| Solar: Transformer + FM asinh − Transformer + FM | −0.019 [−0.091, +0.066] | 0.70 |
| Solar: Transformer + FM − MAF + jitter | −0.023 [−0.077, +0.034] | 0.79 |
| Solar: SSD + FM − MAF + jitter | −0.039 [−0.090, +0.013] | 0.93 |

What 10 seeds changed:
- **The 3-seed ranking on Solar was noise.** Transformer + FM drifted from 0.314 to 0.355. Seed
  spread is wide: single runs range 0.26–0.62, and one or two bad seeds per model dominate the
  mean. Medians (0.29–0.38) are the more stable summary.
- **No trained model is significantly better than another** on either dataset. The leanings
  (SSD + FM and asinh-FM on Solar, jitter on Electricity) are suggestive at best.
- **The metrics disagree on Solar.** MAF + jitter is last on CRPS-sum but clearly best on the
  variogram score (0.091 against ~0.13, with non-overlapping s.e.), i.e. it captures
  cross-series dependence better while its sums are worse calibrated. This is the kind of
  disagreement the CRPS-sum literature warns about.
- **Against the references:** every Solar model beats V1's 0.394 on average, but only SSD + FM's
  CI lies entirely below it (V1's number is itself a best-20-of-30 mean). None reaches Rasul et
  al.'s 0.301 on average. On Electricity, both MAF variants stay above V1's 0.025 and Rasul's
  0.0207. Chronos-2 (in-domain) lies below every trained model's CI on both datasets.
- **Electricity failures persist.** Flagged sample explosions in 1/10 (MAF) and 2/10 (MAF +
  jitter). Some flagged runs still score reasonably on CRPS-sum (e.g. 0.030), because CRPS-sum
  uses quantiles of the sums and so tolerates a few exploded samples.

### 4.4 Round 2: energy-score head and whole-horizon models (29 Nov 2026)

Two new model types, motivated by §4.2–4.3 (the joint distribution is the weak spot; flow
matching underfits 370 series; autoregressive sampling compounds errors):

- **Energy-score head** (`fflows/heads/energy.py`, preset `tmaf_es`).
  - It replaces the MAF on the same Transformer backbone with a generator x = g(h, ε),
    ε ~ N(0, I_N).
  - It is trained by minimising the energy score with 8 draws per target (cf. Engression,
    Enformer, arXiv:2603.11909).
  - There is no density, so a point mass cannot make the loss diverge. Sampling is one forward
    pass.
- **Whole-horizon, series-token model** (`fflows/horizon.py`, presets `hz_fm`, `hz_fm_asinh`, `hz_es`).
  - Each series is a token, as in iTransformer. Its features are its scaled last 24 values, its
    lag-24 and lag-168 values for each future step, log-scale, a learned series embedding and the
    future time features.
  - A 3-layer, d = 64 Transformer attends *across series* and outputs each series' whole 24-step
    path at once.
  - With `flow_matching` the token Transformer is the velocity field over the full H × N path
    (cf. TSFlow, PathFM). With `energy` it is a generator with per-series noise.
  - It has about 0.2M parameters, against 0.7–1.0M for the per-step models.

First pass, 3 seeds (grid `v3`):

| CRPS-sum (failed) | Solar | Electricity |
|---|---|---|
| Transformer + energy-score head | **0.280 ± 0.024** (0/3) | 0.037 ± 0.009 (0/3) |
| Whole-horizon + flow matching | 0.439 ± 0.062 (0/3) | 0.178 ± 0.085 (0/3) |
| Whole-horizon + flow matching, asinh | 0.339 ± 0.028 (0/3) | **0.0312 ± 0.0003** (0/3) |
| Whole-horizon + energy score | 0.369 ± 0.044 (0/3) | 0.092 ± 0.027 (0/3) |

The two best rows on each dataset were extended to 10 seeds (grid `confirm10_v3`). Intervals
are 95% bootstrap CIs, as in §4.3.

| Model (10 seeds, all 0 failed) | Dataset | CRPS-sum mean [95% CI] | Median | Marginal CRPS | Energy | Variogram |
|---|---|---|---|---|---|---|
| **Transformer + energy-score head** | Solar | **0.277** [0.246, 0.308] | 0.265 | 0.353 | **3.56 ± 0.12** | 0.097 ± 0.004 |
| Whole-horizon FM, asinh | Solar | 0.378 [0.346, 0.413] | 0.371 | 0.414 | 3.95 ± 0.13 | **0.076 ± 0.001** |
| **Whole-horizon FM, asinh** | Electricity | **0.0311** [0.0300, 0.0323] | 0.0310 | 0.057 | 11.3 ± 0.7 | **0.100 ± 0.004** |
| Transformer + energy-score head | Electricity | 0.0375 [0.0321, 0.0438] | 0.0357 | 0.071 | 35.1 ± 3.8 | 0.497 ± 0.063 |
| *For reference: MAF + jitter (§4.3)* | *Electricity* | *0.0304 [0.0263, 0.0353]* | *0.0292* | | *11.8 ± 0.7* | *0.142 ± 0.015* |

Bootstrap differences of means (A − B, 95% CI):

| Comparison | Metric | Δ | P(A better) |
|---|---|---|---|
| Solar: energy-score head − Transformer + FM | CRPS-sum | −0.078 [−0.131, −0.028] | 1.00 |
| Solar: energy-score head − SSD + FM | CRPS-sum | −0.061 [−0.110, −0.015] | 0.997 |
| Solar: energy-score head − MAF + jitter | CRPS-sum | −0.100 [−0.150, −0.052] | 1.00 |
| Solar: energy-score head − Transformer + FM, asinh | CRPS-sum | −0.058 [−0.140, +0.009] | 0.95 |
| Solar: whole-horizon FM asinh − MAF + jitter | variogram | −0.016 [−0.023, −0.008] | 1.00 |
| Electricity: whole-horizon FM asinh − MAF + jitter | CRPS-sum | +0.0007 [−0.0044, +0.0049] | 0.36 |
| Electricity: whole-horizon FM asinh − MAF + jitter | variogram | −0.045 [−0.073, −0.024] | 1.00 |
| Electricity: whole-horizon FM asinh − MAF + jitter | energy | −0.56 [−2.31, +1.21] | 0.74 |

What this shows:
- **The energy-score head is the best trained Solar model** on CRPS-sum, energy score and
  marginal CRPS. The bootstrap CIs above suggest it beats every other trained Solar model.
  The exact permutation tests with Holm correction in §4.5 confirm that only against MAF +
  jitter. Unlike the
  §4.2 flow-matching result (0.314 at 3 seeds, 0.355 at 10), it held: 0.280 at 3 seeds, 0.277 at
  10. It is also best on energy score and marginal CRPS among trained models. Its mean is below
  Rasul et al.'s 0.301, but its interval includes both 0.301 and Chronos-2's 0.264. It doesn't
  transfer to Electricity, where it is stable but clearly worse than MAF on every metric.
- **Flow matching works on Electricity once it generates the whole path across series tokens.**
  The per-step flow-matching head scored 0.055–0.11 there (§4.2). The whole-horizon version with
  asinh targets ties the best MAF on CRPS-sum, and it is far more reliable:
  - 0/10 failures, against 2/10 for MAF + jitter;
  - a seed spread of 0.029–0.034;
  - a significantly better variogram score (it survives the Holm correction in §4.5).

  It has a fifth of the parameters. The asinh transform is essential: without it the same model
  scores 0.178.
- **Whole-horizon models capture dependence best.** On both datasets the whole-horizon FM model
  has the best trained variogram score (Solar 0.076, Electricity 0.100). Chronos-2 + residual
  copula is still better (0.062 and 0.019), and so is its energy score.
- **Cost.**
  - Whole-horizon models use far more activation memory on Electricity: 2.6 GB (FM) and 5.1 GB
    (ES) per training step, against about 0.2–0.5 GB for the per-step models. Attention over 370
    series tokens runs for every draw.
  - Wall-clock training is similar, about 20–25 min per run on a contended MPS/CPU machine.
  - Whole-horizon FM sampling costs 64 passes per window instead of 24 × 64. The per-step energy
    head samples in 24 single passes.
- Devices: Electricity energy-score seeds 0–2 and 5–9 ran on CPU. Everything else in this
  section ran on MPS.

### 4.5 Multiplicity-corrected tests (1 Dec 2026)

The bootstrap CIs in §4.3–4.4 are percentile bootstraps over 10 seeds. They under-cover at that
size, and about 13 comparisons were made with no correction. `scripts/compare.py` re-tests all
of them as one family with:
- an exact two-sided permutation test on seed means (184,756 splits at 10 vs 10);
- Holm's step-down adjustment;
- an equivalence test (permutation TOST) for the one claimed tie.

The family is in `results/comparisons.json`; the full output is
[`results/comparisons.md`](../results/comparisons.md). It was declared after the results were
seen, so all of this is exploratory.

| # | Comparison (A − B) | Metric | Δ [95% bootstrap CI] | perm p | Holm p | Verdict |
|---|---|---|---|---|---|---|
| 1 | Electricity: MAF + jitter − MAF | CRPS-sum | −0.0053 [−0.0137, +0.0029] | 0.25 | 1.0 | unresolved |
| 2–5 | Solar round 1: SSD + FM, asinh FM, Transformer + FM, MAF + jitter pairs | CRPS-sum | gaps 0.017–0.039 | ≥ 0.17 | 1.0 | unresolved |
| 6 | Solar: energy-score head − Transformer + FM | CRPS-sum | −0.078 [−0.131, −0.029] | 0.009 | 0.080 | unresolved |
| 7 | Solar: energy-score head − SSD + FM | CRPS-sum | −0.061 [−0.110, −0.015] | 0.023 | 0.18 | unresolved |
| 8 | Solar: energy-score head − MAF + jitter | CRPS-sum | −0.100 [−0.149, −0.052] | 0.0012 | **0.012** | **A better** |
| 9 | Solar: energy-score head − FM, asinh | CRPS-sum | −0.058 [−0.139, +0.008] | 0.18 | 1.0 | unresolved |
| 10 | Solar: whole-horizon FM − MAF + jitter | variogram | −0.016 [−0.023, −0.008] | 0.0004 | **0.004** | **A better** |
| 11 | Solar: whole-horizon FM − energy-score head | variogram | −0.022 [−0.029, −0.015] | < 0.0001 | **0.0004** | **A better** |
| 12 | Electricity: whole-horizon FM − MAF + jitter | variogram | −0.045 [−0.074, −0.024] | 0.0001 | **0.0008** | **A better** |
| 13 | Electricity: whole-horizon FM − MAF + jitter | energy | −0.56 [−2.34, +1.21] | 0.56 | 1.0 | unresolved |
| 14 | Electricity: whole-horizon FM vs MAF + jitter, equivalence within ±0.003 | CRPS-sum | +0.0007 [−0.0044, +0.0049] | TOST 0.21 | – | not shown equivalent |

What changes:
- **Four results hold:** the three variogram wins of whole-horizon flow matching, and the
  energy-score head over MAF + jitter on Solar.
- **Two §4.4 claims are withdrawn:**
  - the energy-score head beating Transformer + FM and SSD + FM on Solar. The unadjusted
    permutation p-values (0.009, 0.023) do not survive Holm;
  - the Electricity "tie", which is not shown equivalent at ±0.003. With 10 seeds the
    minimum detectable difference at 80% power is about 0.007.
- **The power is low.** The minimum detectable CRPS-sum difference at 80% power is about
  0.07–0.12 on Solar and 0.007–0.012 on Electricity. Smaller gaps need more seeds, more test
  windows, or both.
- **Seed noise only.** The windows are fixed. Runs from 1 Dec 2026 keep per-window scores, and
  `compare.py` then adds a window-paired two-way bootstrap and window win counts.

## 5. Caveats

- **Few seeds.** Exp 1 and 2 have 5 seeds and the V2 first passes have 3; Rasul et al. used 20.
  Ten models have 10 seeds (§4.3–4.4).
  - Only the four Holm-significant differences in §4.5 should be claimed, and the test family
    was declared after the fact.
  - Chronos-2 has no training seeds, and its copula sampling noise was not resampled.
- **Backbone shape differs.** Every backbone is decoder-only and causal, over context + horizon.
  TMAF and RMAF in Rasul et al. and V1 are encoder-decoder. Teacher-forced training is over all
  positions.
- **One test protocol.** 7 rolling windows × 24 steps, 100 samples, CRPS-sum computed as
  GluonTS `m_sum_mean_wQuantileLoss`. The energy and variogram scores normalise each series by
  its mean |history| in that window.
- **Mixed devices.** MPS and CPU runs of the same config differ slightly numerically (in §4.3,
  Electricity MAF + jitter seeds 3–9 and MAF seed 9 ran on CPU). Each run
  records its device. Wall-clock times inside the grids are contended (up to 10 concurrent
  runs); use §3 for speed.
- **Not run yet.** TimesFM-3, Timestral and TiRex (adapters TODO). The CUDA-only backbones
  (Gated DeltaNet, GLA, Mamba-2 kernels) are wired up but untested, and xLSTM is not wired up.
  SSD is the Mac stand-in for Mamba-2.

## 6. Suggested next steps

Done since the first draft:
- ~~Re-run the best V2 candidates with 10+ seeds~~ (§4.3: no significant winner among the
  round-1 models).
- ~~Make flow matching work on Electricity~~ (§4.4: the whole-horizon series-token model with
  asinh).

Open, in the order of the original plan. A literature review of how to improve on these, with
a prioritised list, is in [improvements-2026-11.md](improvements-2026-11.md).
1. **Combine the round-2 winners.** An energy-score loss on the whole-horizon model with asinh
   targets (`hz_es` without asinh scored 0.092), and the energy-score head with asinh.
2. **E4:** use Chronos-2 (frozen) as the backbone and train a flow or copula head on its
   embeddings or quantiles. Chronos-2 already wins on marginals, and the remaining question is
   the joint distribution.
3. Add TimesFM-3 and Timestral adapters, and check pretraining contamination for Solar and
   Electricity.
4. On a CUDA machine: repeat §3 with FlashAttention and the fused Gated DeltaNet and Mamba-2
   kernels, which is the real 2026 version of V1's efficiency question.
