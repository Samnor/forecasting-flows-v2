# Results, Nov 2026: V1 replication and V2 approaches

All runs were done on one Apple M5 Pro (MPS GPU + CPU, 48 GB), 28 Nov – 1 Dec 2026. Each run
records its config, device and git revision in its `results.json`. Raw per-run results are in
`runs/` (git-ignored); the aggregated tables are in
[`results/summary.md`](../results/summary.md), with per-run rows in `results/summary.json`.
Lower is better for every metric.

Contents: [Headline](#headline) · [1. Replication](#1-v1-exp-1-crps-sum-benchmark-replication)
· [2. Layers × reversibility](#2-v1-exp-2-layer-count--reversibility-electricity-20-fixed-epochs-5-seeds)
· [3. Memory and speed](#3-v1-exp-23-memory-and-speed)
· [4. New approaches](#4-new-approaches-v2) ([4.6 metrics-v2 rerun](#46-metrics-v2-rerun-path-scores-pooled-seeds-and-calibration-1-dec-2026)) · [5. Caveats](#5-caveats)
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
6. **The metrics-v2 rerun (§4.6) changes how to read all of this.**
   - Pooling the 10 seeds into one forecast improves every model by 13–24% CRPS-sum, more than
     any gap between models. The pooled Solar energy-score head reaches 0.224, and pooled
     Electricity MAF + jitter 0.0248.
   - Single models are over-confident about the across-series sum (67–80% coverage at 90%);
     pooling largely fixes it. The energy-score head is over-dispersed on Electricity instead.
   - Pre-registered path-level tests: whole-horizon FM models dependence across time better on
     Electricity (7/7 windows), but not on Solar, where the energy-score head has the better
     temporal variogram.
   - No model learns Solar's exact night zeros. Their night noise cancels in the sum, so
     clipping it at zero makes CRPS-sum worse. A zero gate from the history (§4.7) fixes the
     nights exactly and improves CRPS-sum for every model and seed, but only by 0.3–3.6%.
   - The window-paired bootstrap widens intervals 2–3×. One of the four Holm-significant wins
     (Solar variogram, whole-horizon FM over the energy-score head) does not survive it.
7. **E4, interim (§4.8): Chronos-2's quantiles as input features help the trained model but
   don't beat Chronos-2.**
   - Solar: −14% CRPS-sum for whole-horizon FM (0.378 → 0.325), but Chronos-2 wins all 8
     pre-registered Solar tests. Pooled over seeds, the energy-score variant (0.253) beats
     pooled Chronos-2 (0.267).
   - Chronos-2's poor Solar coverage of the sum (37% at 90%) comes from its night forecasts.
     The zero gate fixes it (90%).
   - Electricity (9 of 20 runs so far): only −7%, and still about twice Chronos-2's CRPS-sum.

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
  - *Update, Dec 2026.* It is the `dequantize=True` flag in the authors' Solar example, which
    adds Uniform[0, 1) noise to the raw targets. The code also differs from this replication in
    flow depth, loss positions and the sampling decoder, and the "no clamp" above is wrong: the
    head soft-clamps the log-scale at ±3. See
    [replication-gap §2](replication-gap-2026-12.md#2-pytorch-ts-against-this-repo).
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

### 4.6 Metrics-v2 rerun: path scores, pooled seeds and calibration (1 Dec 2026)

All ten 10-seed models were re-run (`run_grid.py rerun10`, 100 runs, `runs/rerun10`) so that
every run keeps its forecast samples, checkpoint and per-window scores, and is scored with
metrics version 2. **These runs are now the canonical 10-seed numbers.** The analysis needs no
further training: `scripts/compare.py`, `scripts/pool_seeds.py` and `scripts/rescore.py` all
work from the saved files.

**Reproducibility.** A run is deterministic on a given device:
- All 60 Solar reruns and the 10 Electricity whole-horizon reruns ran on the same device as
  before (MPS), and reproduce the old CRPS-sum to about 1e-8.
- The Electricity per-step models (MAF, MAF + jitter, energy-score head) now ran entirely on
  CPU. In §4.3–4.4 some of their seeds ran on MPS. A seed that changes device follows a
  different training path, and its score moves about as much as a new seed would. For example,
  MAF seed 8 went from 0.058 to 0.029.
- So each model's 10 seeds are now from one device, and the Electricity MAF means change:

| Electricity, CRPS-sum over 10 seeds | §4.3–4.4 (mixed MPS / CPU) | rerun (CPU) | failed, rerun |
|---|---|---|---|
| Transformer-MAF + jitter | 0.0304 | 0.0294 [0.0256, 0.0342] | 1/10 |
| Transformer-MAF (faithful) | 0.0357 | 0.0320 [0.0280, 0.0362] | 3/10 |
| Transformer + energy-score head | 0.0375 | 0.0375 [0.0323, 0.0438] | 0/10 |
| Whole-horizon FM, asinh (MPS both times) | 0.0311 | 0.0311 [0.0300, 0.0323] | 0/10 |

#### 4.6.1 The §4.5 family on the reruns, with window-paired intervals

[`results/comparisons_rerun10.md`](../results/comparisons_rerun10.md). The same four
comparisons pass Holm as in §4.5, with almost the same p-values (0.012, 0.004, 0.0004,
0.0008). The Electricity tie is still not shown equivalent (TOST p = 0.36).

The new part is the window-paired two-way bootstrap. It resamples the 7 test windows (shared by
both models) as well as the seeds, and counts the windows in which A's seed-mean is lower:

| Holm-significant comparison | seed-only 95% CI | window-paired 95% CI | windows A wins |
|---|---|---|---|
| Solar CRPS-sum: energy-score head − MAF + jitter | [−0.149, −0.052] | [−0.236, −0.027] | 6/7 |
| Solar variogram: whole-horizon FM − MAF + jitter | [−0.023, −0.008] | [−0.030, −0.003] | 6/7 |
| Solar variogram: whole-horizon FM − energy-score head | [−0.029, −0.015] | **[−0.073, +0.013]** | **3/7** |
| Electricity variogram: whole-horizon FM − MAF + jitter | [−0.073, −0.023] | [−0.089, −0.017] | 7/7 |

Three of the four survive window resampling. The Solar variogram win over the energy-score head
does not: it is large in a few windows and absent in the others, so with 7 windows it may not
generalise to other test periods. Window resampling widens every interval roughly 2–3×, so the
seed-only intervals in §4.3–4.5 overstate how sure we can be about a different test period.

#### 4.6.2 Pre-registered tests on the path-level scores

The whole-horizon model generates all 24 steps jointly, so it should model dependence *across
time* better than per-step models. The per-step energy and variogram scores cannot see that.
Eight tests were declared in `results/comparisons_v2.json` and committed (813e1b8) before any
metrics-v2 result existed: whole-horizon FM (asinh) against the energy-score head and MAF +
jitter, on the path energy score (24 × N) and the temporal variogram, on both datasets. Two-sided
exact permutation tests, Holm over the 8. Output:
[`results/comparisons_v2_results.md`](../results/comparisons_v2_results.md).

| Whole-horizon FM − B | Metric | Δ [95% CI] | Holm p | Verdict | windows won |
|---|---|---|---|---|---|
| Electricity − energy-score head | path energy | −166 [−221, −118] | 0.0001 | **whole-horizon better** | 7/7 |
| Electricity − energy-score head | temporal variogram | −0.339 [−0.435, −0.254] | 0.0001 | **whole-horizon better** | 7/7 |
| Electricity − MAF + jitter | temporal variogram | −0.058 [−0.091, −0.032] | 0.0001 | **whole-horizon better** | 7/7 |
| Electricity − MAF + jitter | path energy | −16.1 [−39.9, +3.2] | 0.72 | unresolved | 4/7 |
| Solar − MAF + jitter | path energy | −2.10 [−5.32, +1.18] | 0.72 | unresolved | 4/7 |
| Solar − MAF + jitter | temporal variogram | +0.004 [−0.020, +0.028] | 0.78 | unresolved | 4/7 |
| Solar − energy-score head | path energy | +2.34 [−0.29, +5.16] | 0.52 | unresolved | 4/7 |
| Solar − energy-score head | temporal variogram | **+0.043** [+0.025, +0.062] | 0.0024 | **energy-score head better** | 1/7 |

- **Electricity confirms the hypothesis.** The whole-horizon model's paths have better temporal
  structure than MAF + jitter's, in every test window. The energy-score head is far behind on
  every joint score (below).
- **Solar does not.** The energy-score head, a per-step model, has the *better* temporal
  variogram (Holm p = 0.0024, though the window-paired interval [−0.002, +0.101] just
  includes zero), and the path energy scores are not separable. On Solar, the daily cycle sets most of
  the temporal structure, and a per-step model fed the time features gets that right.
- On Solar the whole-horizon model is best on the cross-series variogram and worst on the
  temporal one. The two variograms measure different things, and neither ranking is complete.

#### 4.6.3 Seed pooling

Score one 100-sample forecast made of 10 samples from each of the 10 seeds, instead of
averaging the 10 seeds' scores ([`results/pooled.md`](../results/pooled.md)). This is a
10-model ensemble: it costs 10 trainings, but no more samples at test time.

| CRPS-sum | mean of 10 seeds | pooled forecast | change |
|---|---|---|---|
| Solar, energy-score head | 0.277 | **0.224** | −19% |
| Solar, Transformer + FM, asinh | 0.335 | 0.266 | −21% |
| Solar, SSD + FM | 0.338 | 0.258 | −24% |
| Solar, whole-horizon FM, asinh | 0.378 | 0.305 | −19% |
| Solar, MAF + jitter | 0.377 | 0.328 | −13% |
| Electricity, MAF + jitter | 0.0294 | **0.0248** | −16% |
| Electricity, MAF (faithful) | 0.0320 | 0.0263 | −18% |
| Electricity, whole-horizon FM, asinh | 0.0311 | 0.0270 | −13% |
| Electricity, energy-score head | 0.0375 | 0.0304 | −19% |

- Pooling improves every model on every metric, including the variogram scores, where it is not
  guaranteed. The gains (13–24%) are larger than any difference between models in §4.5.
- The pooled Solar energy-score head (0.224) is below Chronos-2 (0.264, in-domain) and Rasul et
  al. (0.301). This is one number from one set of 7 windows, with no interval, and an ensemble
  should be compared against ensembles. It shows how much of the single-model gap is seed
  variance.
- The pooled Electricity models (0.025–0.027) reach V1's 0.025, still short of Rasul et al.'s
  0.0207 and Chronos-2's 0.0150.
- Pooling also reorders models. On Solar, SSD + FM pooled (0.258) passes Transformer + FM,
  asinh (0.266), and whole-horizon FM's variogram lead over MAF + jitter shrinks.

#### 4.6.4 Calibration

Empirical coverage of central 50% / 90% intervals, averaged over seeds, and for the pooled
forecast (nominal 0.50 / 0.90):

| Model | Dataset | cells, per seed | cells, pooled | sum, per seed | sum, pooled |
|---|---|---|---|---|---|
| Whole-horizon FM, asinh | Electricity | 0.52 / 0.88 | 0.58 / 0.90 | 0.43 / 0.80 | 0.61 / 0.90 |
| MAF + jitter | Electricity | 0.54 / 0.89 | 0.62 / 0.94 | 0.42 / 0.80 | 0.51 / 0.93 |
| MAF (faithful) | Electricity | 0.46 / 0.84 | 0.52 / 0.89 | 0.35 / 0.75 | 0.45 / 0.86 |
| Energy-score head | Electricity | 0.63 / 0.94 | 0.72 / 0.97 | 0.67 / 0.97 | 0.88 / 1.00 |
| Energy-score head | Solar | 0.57 / 0.91 | 0.78 / 0.96 | 0.54 / 0.87 | 0.74 / 0.94 |
| Whole-horizon FM, asinh | Solar | 0.53 / 0.82 | 0.69 / 0.89 | 0.41 / 0.69 | 0.64 / 0.86 |
| MAF + jitter | Solar | 0.65 / 0.82 | 0.69 / 0.88 | 0.47 / 0.70 | 0.63 / 0.79 |

(The other Solar models are similar to MAF + jitter or worse on the sum; all rows are in
`results/pooled.md` and `results/pooled.json`.)

- **Single models are over-confident about the sum.** Every model except the energy-score head
  covers the across-series sum in only 67–80% of steps at 90%. Each seed's forecast is too
  narrow for the aggregate, and the seeds disagree with each other. This is why pooling helps so
  much: it adds the between-seed spread back.
- **The energy-score head is the exception.** Its single models are the best calibrated on
  Solar. On Electricity they are over-dispersed: the sum falls inside the 90% interval 97% of
  the time and the pooled PIT histogram is hump-shaped (empty outer bins). That also explains its
  poor Electricity energy and variogram scores (33 and 0.47, against 11 and 0.10): its samples
  are too spread out, not badly ordered.
- **Pooled whole-horizon FM on Electricity is close to calibrated** (0.58 / 0.90 for cells,
  0.61 / 0.90 for the sum).

#### 4.6.5 Solar's night zeros (exploratory)

The randomised PIT histograms of the Solar sum have one bin holding 0.26–0.39 of the mass, at a
different place for each model. The cause is the night:
- 85 of the 168 Solar test steps are night, where all 137 series are exactly 0.
- No model ever samples exactly 0. At night their samples scatter around 0: the energy-score
  head puts 86% of its night-time sums below zero, MAF + jitter 4%, whole-horizon FM 49%.
- So at night the truth sits at a fixed quantile of each model's forecast, which shows up as
  the single heavy PIT bin.

Clipping samples at zero (`scripts/rescore.py --clip-min 0`, outputs in `runs/rerun10_clip0`,
`results/*_clip0.md`) is not a fix:
- Solar CRPS-sum gets *worse* for every model, barely for whole-horizon FM (e.g. MAF + jitter 0.377 → 0.387, SSD + FM
  0.338 → 0.355), and pooled 90% coverage of the sum collapses from 0.79–0.94 to 0.23–0.39.
  Unclipped, the positive and negative night noise of 137 series cancels in the sum; clipped, the
  night sum is always positive while the truth is exactly 0.
- Marginal CRPS improves slightly, and on Electricity clipping roughly halves the whole-horizon
  model's per-step energy and variogram scores (10.96 → 5.63, 0.100 → 0.043). Its asinh
  inverse produces occasional large negative samples. The p = 1 variogram, which is dominated by
  such outliers, shows the same thing (124 for whole-horizon FM, 19 for MAF + jitter).
- The test conclusions mostly hold under clipping. The Electricity cross-series variogram win
  weakens (Holm p 0.0008 → 0.08), and the Electricity path energy win over MAF + jitter becomes
  significant (Holm p 0.72 → 0.0005).

The models have not learned that night output is exactly zero; they get away with it because the
night noise cancels in the sum. This makes the Solar night item in the improvements review
(§4, item 4: forced zeros when the sun is down, a point mass at zero) more important than it
looked, and the CRPS-sum ranking on Solar partly rewards noise that happens to cancel.

### 4.7 A zero gate for Solar's nights (1 Dec 2026)

§4.6.5 found that no model samples Solar's exact night zeros. The fix tested here is a
**zero gate** (`fflows.postprocess.zero_gate`, `train.py --zero-gate-days 7`):
- A forecast cell is a structural zero when its series was exactly 0 at the same hour on each of
  the previous 7 days. Those cells are set to 0 in every sample, and the rest are left as sampled.
- It uses only the history, so it is part of the forecasting rule. Applying it to the saved
  samples (`scripts/rescore.py --zero-gate-days 7`) gives exactly the forecasts that the same
  models would produce with the gate switched on. No retraining was needed.
- 7 days was fixed in advance, and the 12 tests below were committed (`results/comparisons_gate.json`,
  d7ed1c8) before any gated score was computed.

**The gate is accurate.** Over the 7 Solar test windows it gates 54% of cells. It never gates a
cell whose true value is non-zero, and it catches 97.8% of the true zeros. It gates all series
in the same 12–13 night steps of every forecast and almost nothing in daytime, so in practice it
is an exact night mask. On Electricity it would gate 0.5% of cells and get 8 of them wrong, so
it was not applied there.

**Pre-registered tests: gated − ungated**, paired by seed (exact sign-flip test, 1,024 sign
patterns), Holm over 12 ([`results/comparisons_gate_results.md`](../results/comparisons_gate_results.md)).
The smallest attainable Holm p is 12 × 2/1024 = 0.023.

| Model | CRPS-sum ungated → gated | seeds better | path energy, Δ | seeds better |
|---|---|---|---|---|
| Transformer + energy-score head | 0.2771 → 0.2762 (−0.3%) | 10/10 | −0.001 (Holm 0.023) | 10/10 |
| Transformer + FM | 0.3546 → 0.3489 (−1.6%) | 10/10 | +0.006 (0.47) | 3/10 |
| Transformer + FM, asinh | 0.3354 → 0.3329 (−0.7%) | 10/10 | +0.005 (0.47) | 2/10 |
| SSD + FM | 0.3379 → 0.3343 (−1.1%) | 10/10 | +0.014 (0.47) | 2/10 |
| MAF + jitter | 0.3773 → 0.3754 (−0.5%) | 10/10 | +0.018 (**0.023, worse**) | 1/10 |
| Whole-horizon FM, asinh | 0.3782 → 0.3646 (−3.6%) | 10/10 | −0.028 (0.023) | 9/10 |

- **CRPS-sum improves for every model, in every seed and every test window** (all six Holm
  p = 0.023, window-paired intervals all below zero). But the gains are small: 0.3–3.6%, far
  below the gaps between models or the 13–24% from pooling seeds. The night noise was small
  next to the daytime errors.
- **The path energy score barely moves** (by at most 0.1% of its value). It gets slightly worse
  for MAF + jitter, which put very little mass below zero at night (§4.6.5).
- **The gain is largest for whole-horizon FM** (−3.6%), which had the widest night scatter.
- **Calibration of the sum is fixed at night.** The heavy bin in the middle of each pooled PIT
  histogram of the sum (0.26–0.39 before) is gone. What remains is an excess in the lowest bin
  (0.15–0.28 against 0.10): in daytime the true sum often falls below nearly all samples, so the
  models over-forecast at times. Pooled 90% coverage of the sum is unchanged (0.79–0.94),
  because the ungated night intervals already contained 0.
- Per-cell coverage on Solar is inflated by the nights either way (50% intervals cover
  0.70–0.78 of cells, because a night cell is always covered), so it should be read for daytime
  only.
- **Pooled and gated** ([`results/pooled_gate7.md`](../results/pooled_gate7.md)), the best
  Solar CRPS-sum is 0.2236 for the energy-score head (0.2243 ungated).

The gate is cheap, harmless to CRPS-sum and makes the forecasts physically valid, so it should be
on for Solar from now on. It does not change any ranking. What it cannot test is whether
*training* on night steps hurts the models: every model here still learned the nights. Removing
gated steps from the training loss is the next experiment. It needs retraining, and it is most
interesting for the faithful MAF, whose Solar runs all collapsed onto the night zeros (§1).

### 4.8 E4: Chronos-2 quantiles as inputs to the whole-horizon model (1 Dec 2026, interim)

**Status: Solar is complete, Electricity is running.** At the end of 1 Dec, 9 of the 20
Electricity runs were done. The pre-registered tests (`results/comparisons_e4.json`, 71928ff,
committed before any E4 run) form one Holm family of 18, so the p-values below are provisional
until all 18 can be run.

**Design.**
- Chronos-2 (univariate mode, context 2048, frozen) forecasts 7 quantiles (0.02–0.98) for each
  of the 24 steps of each series.
- Its forecasts are cached (`scripts/cache_chronos.py`, `data/chronos2/<dataset>_c2048.npz`)
  for every 3rd training origin, at the same hour of day as the test origins, and for the 7
  test windows.
- The quantiles are scaled like the history, asinh-transformed and appended to each series
  token of the whole-horizon model (`hz_fm_asinh` and an energy-score version). Training uses
  only the cached origins (`CachedOriginSampler`).
- The model otherwise is unchanged: it still generates the whole 24 × N path itself.

**Chronos-2 baselines with metrics v2.** These are reruns of §4.1 with the unbiased energy
score, path scores and saved samples. Each row is the mean over 10 copula-sampling seeds, and
seed 0 reproduces §4.1 exactly. Files: `results/e3v2_*.json`, runs in `runs/chronos2/`.

| CRPS-sum | Solar | Electricity |
|---|---|---|
| Gaussian copula | **0.2651** | 0.0174 |
| Residual copula | 0.2667 | 0.0154 |
| Independent | 0.3513 | **0.0149** |

The E4 tests compare against the best copula for each dataset, chosen by this rule beforehand.

**Solar (complete, 10 seeds each).**

| Model | CRPS-sum | Energy | Path energy | Variogram | Sum coverage at 90% |
|---|---|---|---|---|---|
| Chronos-2, Gaussian copula | **0.265** | **2.93** | **24.2** | **0.059** | 0.38 |
| Whole-horizon FM + Chronos quantiles | 0.325 | 3.28 | 25.7 | 0.071 | 0.58 |
| Whole-horizon ES + Chronos quantiles | 0.303 | 3.49 | 26.6 | 0.089 | 0.44 |
| Whole-horizon FM, no Chronos (§4.6) | 0.378 | 3.93 | 30.7 | 0.076 | 0.69 |

- **Chronos-2 wins all 8 Solar tests against E4** (perm p ≤ 0.0023). With window resampling,
  the CRPS-sum win over the ES variant and both path-energy wins are not clear: their
  intervals include 0.
- **The Chronos inputs do help the trained model.** CRPS-sum is 0.378 → 0.325 (−14%, perm
  p = 0.009, 6/7 windows), and the energy score is −17%.
- **Pooled seeds (exploratory,** [`results/pooled_e4_solar.md`](../results/pooled_e4_solar.md)**).**
  The 10 seeds of the ES variant pooled into one forecast score 0.253, below Chronos-2's
  0.267 pooled. The pooled path energy is also lower (23.6 vs 24.4). Its per-step energy and
  variogram scores are still worse.
- **Chronos-2's poor Solar calibration is about the nights.** Its 90% intervals contain the
  true sum only 37% of the time, and 64% of its sum PIT values are in the lowest bin.
  - Chronos-2 forecasts small positive values at night, so the true night sum of 0 falls
    below nearly all samples.
  - With the 7-day zero gate of §4.7 applied
    ([`results/pooled_e4_solar_gate7.md`](../results/pooled_e4_solar_gate7.md)), its sum
    coverage becomes 0.69 / 0.90 at 50% / 90%. That is the best-calibrated forecast here.
  - Gated and pooled, Chronos-2 scores 0.253 and E4-ES 0.243. The gate helps Chronos-2 more
    (−5%) than any trained model in §4.7.

**Electricity (interim: 9 flow-matching seeds, 0 energy-score seeds).**

| Model | CRPS-sum | Energy | Path energy |
|---|---|---|---|
| Chronos-2, independent | **0.0149** | **2.38** | **12.8** |
| Whole-horizon FM + Chronos quantiles (9 seeds) | 0.0288 | 9.15 | 52.8 |
| Whole-horizon FM, no Chronos (§4.6) | 0.0311 | 10.96 | 63.0 |

The Chronos quantiles improve the model by only 7% CRPS-sum and 16% energy score. The result
is still about twice Chronos-2's CRPS-sum and four times its energy score.

**Reading so far.** Feeding a good forecast as an input feature does not make the trained
model reproduce it. The model has to relearn the forecast from the features and does much
worse than Chronos-2's own marginals, especially on Electricity's 370 series. The next design
should let Chronos-2's quantiles pass through by construction: for example, generate a
correction to Chronos-2's samples (residual flow matching from a Chronos-2 copula sample,
rather than from noise), or learn only the copula and keep Chronos-2's marginals.

## 5. Caveats

- **Few seeds.** Exp 1 and 2 have 5 seeds and the V2 first passes have 3; Rasul et al. used 20.
  Ten models have 10 seeds (§4.3–4.4).
  - Only the four Holm-significant differences in §4.5 should be claimed, and the test family
    was declared after the fact. The 8 path-level tests in §4.6.2 were declared in advance.
  - With 7 test windows, window resampling widens every interval 2–3× (§4.6.1), and one of the
    four §4.5 wins does not survive it. An extended backtest with more windows is still open.
  - Chronos-2 has no training seeds, and its copula sampling noise was not resampled.
- **Backbone shape differs.** Every backbone is decoder-only and causal, over context + horizon.
  TMAF and RMAF in Rasul et al. and V1 are encoder-decoder. Teacher-forced training is over all
  positions.
- **One test protocol.** 7 rolling windows × 24 steps, 100 samples, CRPS-sum computed as
  GluonTS `m_sum_mean_wQuantileLoss`. The energy and variogram scores normalise each series by
  its mean |history| in that window.
- **Devices.** A run is deterministic on one device, but the same seed on MPS and on CPU
  follows a different training path and lands on a different score, about as far apart as two
  seeds (§4.6). In §4.3–4.4 some Electricity MAF seeds ran on each; in the canonical rerun
  (§4.6) each model's seeds share one device. Each run records its device. Wall-clock times inside the grids are contended (up to 10 concurrent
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

- ~~Metrics v2, seed pooling, calibration, window-paired tests~~ (§4.6).

Open, in the order of the original plan. A literature review of how to improve on these, with
a prioritised list, is in [improvements-2026-11.md](improvements-2026-11.md). What can be done
without new training (analyses of the saved samples, more test windows for the saved
checkpoints) is in [next-experiments-2026-12.md](next-experiments-2026-12.md). Why the
published numbers differ from ours, from reading the published code, is in
[replication-gap-2026-12.md](replication-gap-2026-12.md).
0. **Solar night zeros.** ~~Exact zeros at night~~ (§4.7: the zero gate, small gain). Next:
   leave gated steps out of the training loss, especially for the faithful MAF. Report pooled-seed
   rows alongside the per-seed means, and use the gate on Solar, from now on.
1. **Combine the round-2 winners.** An energy-score loss on the whole-horizon model with asinh
   targets (`hz_es` without asinh scored 0.092), and the energy-score head with asinh.
2. **E4:** ~~Chronos-2 quantiles as input features~~ (§4.8, interim: helps, doesn't beat
   Chronos-2). Finish the Electricity runs and the 18 pre-registered tests. Next: keep
   Chronos-2's marginals by construction, by generating a correction to Chronos-2 copula samples
   or learning only the copula. Apply the zero gate to Chronos-2 on Solar.
3. Add TimesFM-3 and Timestral adapters, and check pretraining contamination for Solar and
   Electricity.
4. On a CUDA machine: repeat §3 with FlashAttention and the fused Gated DeltaNet and Mamba-2
   kernels, which is the real 2026 version of V1's efficiency question.
