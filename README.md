# forecasting-flows-v2

This revisits my KTH MSc thesis, [*Probabilistic Forecasting through Reformer Conditioned
Normalizing Flows*](https://kth.diva-portal.org/smash/record.jsf?pid=diva2:1643662) (2022),
using the methods available in 2026.

**The thesis (V1)** asked whether swapping the Transformer in Transformer-MAF (Rasul et al.,
2021) for a Reformer makes multivariate probabilistic forecasting more efficient. It found no
efficiency gain: the Reformer appeared to use 7–8× more memory.

**This repo (V2)** does two things:
- Replicates V1 from scratch in a small, dependency-light codebase.
- Asks the same question again against what changed by 2026: linear-recurrent backbones,
  flow-matching heads, and zero-shot time-series foundation models.

> **Status, 1 Dec 2026.** Everything below was run on one Apple M5 Pro laptop (Apple GPU via
> MPS, plus CPU). The CUDA-only parts of the plan are not run yet.
> - The detailed write-up, with every table and caveat:
>   [docs/results-2026-11.md](docs/results-2026-11.md).
> - What the literature says to do next: [docs/improvements-2026-11.md](docs/improvements-2026-11.md)
>   (fixes and improvements), [docs/experiment-ideas-2026-11.md](docs/experiment-ideas-2026-11.md)
>   (new experiments) and [docs/next-experiments-2026-12.md](docs/next-experiments-2026-12.md)
>   (what can be done without training new models).
> - Why the published numbers differ from ours, from reading the published code:
>   [docs/replication-gap-2026-12.md](docs/replication-gap-2026-12.md).
> - The repo now has two tracks. `src/fflows` is the study reported below and is frozen.
>   `src/fflows_perf` is a new performance track with different foundations; it has code and
>   tests but no results yet: [docs/perf-track.md](docs/perf-track.md).
> - Where probabilistic forecasting stands in December 2026, from papers and recorded talks,
>   and what it means for this project's question:
>   [reports/Probabilistic forecasting landscape 2026.md](reports/Probabilistic%20forecasting%20landscape%202026.md).

---

## TL;DR

1. **A pretrained foundation model wins outright, but it has seen these datasets.** Chronos-2
   gets the best score on both datasets and every metric, with no training or fine-tuning
   here:
   - Solar: CRPS-sum 0.264, against 0.301 for Rasul et al. and 0.394 for V1.
   - Electricity: 0.0150, against 0.0207 and 0.025.

   Caveat: Chronos-2's own paper lists Electricity and NREL Solar in its training corpus, so
   these are in-domain numbers, not zero-shot ones.
2. **V1's memory conclusion was wrong, and reverses.** Measured properly over a whole training
   step:
   - The Reformer keeps **3.5–9× *less*** activation memory than the Transformer at V1's
     context lengths, and about 100× less at context 3072.
   - All of the saving comes from reversible layers, not LSH attention.
   - The real cost is speed: steps are 2.5–3.5× slower.
3. **The original MAF models are fragile when every run is counted.**
   - Solar: 18 of 20 faithful-replication runs blow up.
   - Electricity: Transformer-MAF is stable but scores 0.032–0.036, against the 0.025 reported
     in V1. V1 kept the best 20 of 30 runs.
4. **An energy-score head is the best trained model on Solar.** It replaces MAF with a
   generator trained directly on the energy score.
   - It scores **0.277** [0.246, 0.308] over 10 seeds with 0 failures. That beats V1 (0.394), and
     its mean is below Rasul et al.'s 0.301 and every other trained model here. Its 10 seeds
     pooled into one forecast score 0.224.
   - After multiplicity correction it is significantly better only than MAF + jitter (Holm
     p = 0.012). Against the flow-matching models it is still unresolved (Holm p = 0.08 and
     0.18).
   - Its interval still includes both 0.301 and Chronos-2's 0.264.
   - It doesn't transfer to Electricity (0.0375).
5. **Flow matching works on Electricity once it generates the whole horizon across series.**
   - Treating each series as a token and generating all 24 steps at once (asinh targets) gives
     **0.0311** [0.0300, 0.0323].
   - That is level with the best MAF (0.0294) on CRPS-sum. A formal equivalence within ±0.003
     is not shown (TOST p = 0.36).
   - It has 0/10 failures instead of 1/10, the tightest interval of any trained model, a
     significantly better variogram score (Holm p < 0.001), and a fifth of the parameters.
   - In a pre-registered test it also has the better temporal structure (temporal variogram,
     Holm p = 0.0001, 7/7 test windows). On Solar it does not.
   - The per-step flow-matching head only reached 0.055 or worse.
6. **Seed variance is the dominant effect at this scale.** Most early 3-seed "wins" didn't
   survive 10 seeds; one moved from 0.314 to 0.355. Of 13 comparisons tested with exact
   permutation tests and Holm correction, only 4 hold: the three variogram wins of whole-horizon
   flow matching, and the energy-score head over MAF + jitter on Solar. One of those (a Solar
   variogram win) does not survive resampling the 7 test windows. No single trained model
   reaches V1's or Rasul et al.'s Electricity numbers.
7. **Pooling seeds beats any architecture change so far.** Scoring the 10 seeds as one
   100-sample forecast improves every model by 13–24% CRPS-sum (Solar 0.224, Electricity
   0.0248), because single models are over-confident about the across-series sum: their 90%
   intervals cover it only 67–80% of the time. No Solar model has learned that night output is
   exactly zero. A zero gate from the history fixes that exactly and improves CRPS-sum for every
   model and seed, but only by 0.3–3.6%: the night noise mostly cancelled in the sum.
8. **Feeding Chronos-2's forecast to a trained model is not enough (E4, interim).** Adding
   Chronos-2's quantiles to the whole-horizon model's inputs improves it (Solar CRPS-sum 0.378 →
   0.325), but Chronos-2 alone still wins all 8 pre-registered Solar tests. On Electricity the
   gain is only 7%. Chronos-2's own poor Solar calibration (37% coverage of the sum at 90%)
   is all night-time, and the zero gate fixes it. See
   [results §4.8](docs/results-2026-11.md#48-e4-chronos-2-quantiles-as-inputs-to-the-whole-horizon-model-1-dec-2026-interim).

---

## The setup in one paragraph

**Data and protocol:**
- Data: `solar_nips` (137 series) and `electricity_nips` (370 series), hourly, 24-step
  horizon. These are the exact GluonTS versions Rasul et al. and V1 used.
- Evaluation: 7 rolling test windows, 100 sample paths per window.

**Models:** most models are a causal sequence backbone whose output at each time step conditions
an emission head over all N series jointly:
- Backbones: Transformer, Reformer, LSTM, or an SSD backbone (a pure-PyTorch implementation of
  the Mamba-2-style state-space model).
- Heads: MAF, flow matching or energy score.
- The exception is the **whole-horizon model**. It makes each series a token, attends across
  series, and generates the full 24-step × N path at once, using flow matching or the energy
  score.

**Metrics:** lower is better for all of them.
- **CRPS-sum**: computed exactly like GluonTS, so numbers are comparable with the papers.
- **Marginal CRPS**: per-series accuracy.
- **Energy score** and **variogram score**: these measure the *joint* distribution, i.e. whether
  cross-series dependence is right. They score the N-vector at each time step, so they can't
  see dependence across time. All reported results use these.
- **From 1 Dec 2026 (metrics version 2)**, runs also record:
  - the energy score of the whole 24 × N path, and a temporal variogram over step pairs, which
    do see dependence across time;
  - variogram with p = 1;
  - 50% and 90% interval coverage, and PIT histograms.

  The energy scores switch to the unbiased estimator, which is about 1% higher at 100 samples
  than version 1. The 10-seed results (§2) use version 2; the Chronos-2 and replication numbers
  are still version 1.

**Failures:** every seed is reported. A run counts as "failed" if it produced NaN/inf, or
samples more than 100× the largest value in the window.

---

## Results

### 1. Accuracy scoreboard (CRPS-sum)

| Model | Training | Solar | Electricity |
|---|---|---|---|
| Rasul et al. 2021, Transformer-MAF (paper) | per dataset | 0.301 ± 0.014 | 0.0207 |
| V1 2022, Transformer-MAF / Reformer-MAF (best 20 of 30 runs) | per dataset | 0.394 ± 0.036 | 0.025 |
| **This repo, faithful Transformer-MAF** (10 seeds on Elec., 5 on Solar) | per dataset | 1.08, *5/5 failed* | 0.032 [0.028, 0.036], 3/10 failed |
| **Best trained V2 model** (10 seeds) | per dataset | **0.277** [0.246, 0.308] Transformer + energy-score head, 0/10 failed | 0.0294 [0.0256, 0.0342] MAF + jitter, 1/10 failed; 0.0311 [0.0300, 0.0323] whole-horizon FM, 0/10 failed |
| **Best trained V2 model, 10 seeds pooled into one forecast** (an ensemble) | per dataset | **0.224** energy-score head | 0.0248 MAF + jitter |
| **Chronos-2 + residual copula** (pretrained on these datasets) | none here | 0.266 | 0.0155 |
| **Chronos-2, best coupling** | none | **0.264** (Gaussian copula) | **0.0150** (independent) |
| Seasonal naive + Gaussian copula | none | 0.411 | 0.0255 |

Brackets are 95% bootstrap CIs of the mean over seeds. "±" values are from the papers.

The joint metrics favour Chronos-2 too:

| | Solar energy | Solar variogram | Elec. energy | Elec. variogram |
|---|---|---|---|---|
| Chronos-2 + residual copula | **2.96** | **0.062** | **2.42** | **0.019** |
| Best trained model, 10 seeds | 3.53 (energy-score head) | 0.076 (whole-horizon FM) | 11.0 (whole-horizon FM) | 0.100 (whole-horizon FM) |

The Chronos-2 energy scores use the version-1 estimator, about 1% lower than version 2 at 100
samples; the gap is far larger than that.

### 2. Every trained model with 10 seeds

These are the metrics-v2 reruns of 1 Dec 2026 (`runs/rerun10`), which keep samples and
per-window scores. Path energy and temporal variogram score dependence across time as well as
across series.

| Model | Dataset | Failed | CRPS-sum mean [95% CI] | Median | Energy | Variogram | Path energy | Temporal variogram |
|---|---|---|---|---|---|---|---|---|
| **Transformer + energy-score head** | Solar | 0/10 | **0.277** [0.246, 0.308] | **0.265** | **3.53** | 0.097 | **28.4** | **0.110** |
| Transformer + flow matching, asinh targets | Solar | 0/10 | 0.335 [0.281, 0.413] | 0.292 | 4.00 | 0.125 | 31.4 | 0.143 |
| SSD + flow matching | Solar | 0/10 | 0.338 [0.308, 0.377] | 0.314 | 4.13 | 0.131 | 31.9 | 0.146 |
| Transformer + flow matching | Solar | 0/10 | 0.355 [0.318, 0.399] | 0.334 | 4.23 | 0.132 | 32.6 | 0.150 |
| Transformer-MAF + jitter (σ = 0.05) | Solar | 0/10 | 0.377 [0.342, 0.417] | 0.377 | 4.14 | 0.091 | 32.8 | 0.149 |
| Whole-horizon flow matching, asinh | Solar | 0/10 | 0.378 [0.346, 0.413] | 0.371 | 3.93 | **0.076** | 30.7 | 0.153 |
| Transformer-MAF + jitter (σ = 0.05) | Electricity | 1/10 | **0.0294** [0.0256, 0.0342] | **0.029** | 11.4 | 0.140 | 71.1 | 0.142 |
| **Whole-horizon flow matching, asinh** | Electricity | **0/10** | 0.0311 [**0.0300, 0.0323**] | 0.031 | **11.0** | **0.100** | **63.0** | 0.095 |
| Transformer-MAF (faithful) | Electricity | 3/10 | 0.0320 [0.0280, 0.0362] | 0.031 | 12.1 | 0.101 | 99.6 | **0.094** |
| Transformer + energy-score head | Electricity | 0/10 | 0.0375 [0.0323, 0.0438] | 0.035 | 32.9 | 0.472 | 229 | 0.433 |

The four joint scores exclude failed runs. The tests below use every run with finite scores,
failed or not.

Runs are deterministic per device. The Electricity per-step models ran on CPU here and partly on
MPS before, which moved the faithful MAF from 0.036 to 0.032 and MAF + jitter from 0.030 to
0.029: switching device changes a seed's training path about as much as a new seed does.

**Which differences are real.** All pairwise comparisons were tested with an exact permutation
test on seed means and Holm-corrected as one family. The family was declared after the results
were seen ([`results/comparisons_rerun10.md`](results/comparisons_rerun10.md), spec in
`results/comparisons.json`). The last column resamples the 7 test windows as well as the seeds.

| Comparison (A − B) | Δ [95% seed-bootstrap CI] | perm p | Holm p | verdict | window-paired 95% CI, windows A wins |
|---|---|---|---|---|---|
| Solar CRPS-sum: energy-score head − MAF + jitter | −0.100 [−0.149, −0.052] | 0.001 | **0.012** | A better | [−0.236, −0.027], 6/7 |
| Solar CRPS-sum: energy-score head − Transformer + FM | −0.078 [−0.131, −0.029] | 0.009 | 0.080 | unresolved | [−0.189, +0.066], 5/7 |
| Solar CRPS-sum: energy-score head − SSD + FM | −0.061 [−0.110, −0.015] | 0.023 | 0.18 | unresolved | [−0.187, +0.067], 5/7 |
| Solar CRPS-sum: energy-score head − FM, asinh | −0.058 [−0.139, +0.008] | 0.18 | 1.0 | unresolved | [−0.214, +0.051], 5/7 |
| Solar variogram: whole-horizon FM − MAF + jitter | −0.016 [−0.023, −0.008] | 0.0004 | **0.004** | A better | [−0.030, −0.003], 6/7 |
| Solar variogram: whole-horizon FM − energy-score head | −0.022 [−0.029, −0.015] | <0.0001 | **0.0004** | A better | **[−0.073, +0.013], 3/7** |
| Elec. variogram: whole-horizon FM − MAF + jitter | −0.045 [−0.073, −0.023] | 0.0001 | **0.0008** | A better | [−0.089, −0.017], 7/7 |
| Elec. energy: whole-horizon FM − MAF + jitter | −0.50 [−2.23, +1.23] | 0.59 | 1.0 | unresolved | [−2.57, +1.50], 4/7 |
| The 5 round-1 comparisons (§4.3) | | ≥ 0.17 | 1.0 | unresolved | |

- The same four comparisons hold as before the rerun. Three of them also hold when the test
  windows are resampled. The Solar variogram win over the energy-score head comes from a few
  windows (3/7), so it may not carry over to another test period.
- The Electricity CRPS-sum "tie", whole-horizon FM − MAF + jitter, is +0.0017
  [−0.0032, +0.0056]. An equivalence test within ±0.003 (chosen after the fact) gives TOST
  p = 0.36, so equivalence is not shown either.
- The minimum detectable difference at 80% power with 10 seeds is about 0.07–0.12 CRPS-sum on
  Solar, and about 0.007–0.009 on Electricity.

**Pre-registered: does generating the whole horizon model time better?** Eight tests were
committed before any metrics-v2 result existed (`results/comparisons_v2.json`, output in
[`results/comparisons_v2_results.md`](results/comparisons_v2_results.md)): whole-horizon FM
against the energy-score head and MAF + jitter, on the path energy score and the temporal
variogram, Holm over the 8.
- **Electricity: yes.** It beats MAF + jitter on the temporal variogram (−0.058, Holm
  p = 0.0001) and the energy-score head on both scores (Holm p = 0.0001), each in 7/7 windows.
  The path energy against MAF + jitter is unresolved (Holm p = 0.72).
- **Solar: no.** Nothing favours it, and the energy-score head has the *better* temporal
  variogram (+0.043, Holm p = 0.0024, though only just across zero when windows are resampled).

**Pooling seeds.** Scoring one forecast made of 10 samples from each of the 10 seeds,
instead of averaging the seeds' scores, improves every model on every metric
([`results/pooled.md`](results/pooled.md)):

| CRPS-sum, mean of 10 seeds → pooled | Solar | Electricity |
|---|---|---|
| Transformer + energy-score head | 0.277 → **0.224** | 0.0375 → 0.0304 |
| SSD + flow matching | 0.338 → 0.258 | – |
| Transformer + flow matching, asinh | 0.335 → 0.266 | – |
| Whole-horizon flow matching, asinh | 0.378 → 0.305 | 0.0311 → 0.0270 |
| Transformer-MAF + jitter | 0.377 → 0.328 | 0.0294 → **0.0248** |
| Transformer-MAF (faithful) | – | 0.0320 → 0.0263 |

The gain (13–24%) is bigger than any difference between models. A pooled forecast is a
10-model ensemble, so compare it with ensembles, not with the single-model numbers in papers.

**Calibration.** Single models are over-confident about the across-series sum: their central
90% intervals cover it only 67–80% of the time, on both datasets. Pooling restores most of that
(0.79–0.94 on Solar, 0.86–0.93 on Electricity).
- The energy-score head is the exception. It is the best-calibrated single model on Solar, and
  over-dispersed on Electricity (97% coverage at 90%). That explains its poor Electricity joint
  scores.
- No Solar model learns that night output is exactly zero (85 of the 168 test steps). Their
  night samples scatter around zero and the noise cancels in the sum. Clipping samples at zero
  therefore makes CRPS-sum *worse* (details in
  [results §4.6.5](docs/results-2026-11.md#465-solars-night-zeros-exploratory)).
- A **zero gate** does fix it: a cell is set to exactly 0 when its series was 0 at that hour on
  each of the last 7 days. It is never wrong on the Solar test set and catches 97.8% of the
  zeros. In 12 tests declared in advance, it lowers CRPS-sum for all six Solar models in 10/10
  seeds and 7/7 windows, by only 0.3–3.6%, and leaves the path energy score essentially
  unchanged ([results §4.7](docs/results-2026-11.md#47-a-zero-gate-for-solars-nights-1-dec-2026)).
  It is on by `--zero-gate-days 7`; the 10-seed table above is ungated.

How to read this:
- **Single runs vary widely.** On Solar they range from 0.26 to 0.62 for most models, so medians
  are the steadier summary, and pooling seeds helps more than any architecture change so far.
- **The metrics disagree.** On Solar the best CRPS-sum model (energy-score head) is not the
  best cross-series variogram model (whole-horizon FM), but it is the best temporal one.
  CRPS-sum only scores the *sum* over series, and can hide how well the dependence between them
  is captured.
- **Percentile bootstraps over 10 seeds under-cover.** They made several gaps look
  significant that the exact permutation test with Holm correction does not support, and
  resampling the test windows widens intervals another 2–3×.

### 3. Replicating V1, and why the original models break

| CRPS-sum (5 seeds, failed runs) | Solar | Electricity |
|---|---|---|
| Transformer-MAF | 1.08 (5/5) | 0.0324 ± 0.0033 (0/5) |
| Reformer-MAF (reversible + LSH) | 1.13 (4/5) | 0.229 (4/5); surviving run 0.030 |
| LSH-Transformer-MAF | 1.30 (5/5) | 0.221 (3/5); median 0.060 |
| LSTM-MAF | 1.31 (4/5) | 0.146 (2/5); surviving runs 0.038 |

- **Solar: the flow collapses onto the night-time zeros.** Half of Solar is exactly zero. The
  MAF keeps lowering its loss by piling probability onto those zeros. When sampled in daytime,
  it then extrapolates wildly, to 400–800 where the truth is at most 26. This happens even for
  one-step-ahead samples, so it is the flow itself, not error compounding over the forecast.
  Adding small Gaussian jitter to the targets fixes it: 0.384 with jitter, close to V1's 0.394.
- **Electricity: a few series reach extreme scaled values.** One series hits about 830× its
  context scale. Mean scaling over 24 steps (as in the paper) lets it explode, and the
  autoregressive loop compounds it.
- **Picking which runs to report matters a lot.**
  - The best *single* runs match the papers: 0.0206 (LSH-Transformer-MAF) and 0.0232
    (LSTM-MAF) on Electricity.
  - V1 kept the best 20 of 30 runs; here every run counts.
- **Layer depth matches V1.** In V1's Exp 2 setup (3 vs 6 layers), reversible models fail more
  as they get deeper (3/5 at 6 layers). The two 6-layer survivors score 0.0227, the best trained
  Electricity result here.

### 4. Efficiency: V1's research question, answered again

V1 sampled GPU memory at hand-picked points inside each model. Here the measurement is
allocator-based over a full training step, on random data of the Electricity shape (370 series,
24-step horizon).

**Memory saved by layers that recompute activations instead of storing them** (batch 64,
context 24):

| Layers | 3 | 6 | 12 |
|---|---|---|---|
| Transformer backbone activations (MB) | 67 | 116 | 213 |
| Reversible Reformer activations (MB) | **19** | **19** | **19** |
| Transformer / Reversible step time (ms) | 20 / 58 | 23 / 105 | 32 / 198 |

**V1's context lengths** (batch 64; backbone activation MB):

| Context | 24 | 96 | 192 |
|---|---|---|---|
| Transformer (SDPA) | 67 | 284 | 789 |
| Reformer (reversible + LSH) | **19** | **48** | **87** |
| LSH attention, *not* reversible | 146 | 365 | 663 |
| SSD (Mamba-2-style) | 108 | 251 | 482 |

**Long contexts** (batch 8):

| Context | 768 | 3072 | 6144 |
|---|---|---|---|
| Transformer activations (MB) | 1,129 | 16,285 | out of memory |
| Reformer activations (MB) | 39 | **156** | **305** |
| SSD activations (MB) | 211 | 814 | 1,620 |
| Train step, Transformer / Reformer / SSD (ms) | 68 / 156 / **47** | 798 / 378 / **187** | – / 955 / **490** |
| One forecast step, Transformer / SSD (ms) | 31 / **7.1** | 456 / **24** | – / **50** |

What this means for V1's question:
- **Memory: yes, the Reformer is more efficient, at every length tested.** The saving comes
  from reversible layers. LSH attention alone uses *more* memory than ordinary attention below
  a context of about 150. That is the part of V1's conclusion that holds.
- **Speed: no.** The Reformer is slower until a few thousand steps of context.
- **The 2026 answer is a linear-recurrent backbone.** SSD stays linear in memory, is the
  fastest model from context ≈ 768, and forecasts 19× faster than the Transformer at 3072. At
  short context it matches the Transformer's accuracy.
- **Caveat: the Transformer numbers depend on the hardware.** On Apple GPUs, PyTorch's attention
  stores the full L×L matrix, so memory grows quadratically. On NVIDIA GPUs, FlashAttention
  makes exact attention linear in memory. These tables overstate the Transformer's memory
  problem on 2026 CUDA hardware.

### 5. What the 2026 components did

| Component | Verdict | Key number |
|---|---|---|
| Chronos-2 + copula (in-domain) | Best on everything | 0.264 / 0.0150 |
| Energy-score head | Best trained Solar model; poor on Electricity | 0.277 / 0.0375 |
| Per-step flow-matching head | Never fails on Solar; underfits Electricity | 0.355 / 0.055–0.11 |
| Whole-horizon series-token FM, asinh | Ties MAF on Electricity with no failures | 0.378 / 0.031 |
| SSD backbone (Mamba-2-style) | Matches the Transformer; scales best | 0.338 on Solar |
| Dequantisation jitter on MAF | Fixes the Solar collapse | 0.377 / 0.030 |
| asinh targets | Essential for flow matching; breaks MAF | MAF: NaN 6/6 |
| Longer context (168) | Hurts on Solar, helps FM on Electricity | 0.31 → 0.44 on Solar |

Numbers are CRPS-sum, Solar / Electricity. Details:
- **Chronos-2** outputs 21 quantiles per series. The copula matters on Solar (0.351 independent
  vs 0.264 coupled), because the series co-move with the weather. The *residual* copula, fitted
  to Chronos-2's own backtest errors, is near-best on both datasets and is the recommended
  default.
- **Energy-score head:** it has no density to collapse, and samples in one pass.
- **Per-step flow matching** learns a velocity field instead of maximising a density that can
  collapse, so it never fails on Solar. Sampling takes 32 ODE steps instead of N sequential MAF
  passes. It underfits Electricity's 370 dimensions.
- **Whole-horizon model:** it has the best trained variogram score on both datasets. Without
  asinh it fails on Electricity (0.178); with an energy-score loss it is mediocre (0.369 /
  0.092). It needs 2.6–5 GB of activations on Electricity.
- **SSD** is verified against the exact recurrence in the tests.
- **Jitter** leans better on Electricity too (bootstrap P = 0.90), but not significantly.
- **asinh** breaks MAF because sinh overflows at sampling time.

---

## How confident to be

- **Seeds:** ten trained models have 10 seeds each. The replication has 5 seeds and the
  first-pass V2 runs have 3; Rasul et al. used 20.
  - Only the four Holm-significant differences above should be claimed, and one of them does not
    survive resampling the test windows.
  - That test family was declared after the results were seen, so even those are exploratory.
    The 8 path-level tests were declared before their results existed.
  - There are only 7 test windows. Resampling them widens intervals 2–3×, so a longer backtest
    is the next step for the statistics.
- **Contamination:** Chronos-2's training corpus includes Electricity and NREL Solar
  ([arXiv:2510.15821](https://arxiv.org/abs/2510.15821), Table 6). Treat its numbers as
  in-domain, not zero-shot. A test set newer than the models is needed for a fair comparison
  ([improvements §3](docs/improvements-2026-11.md#3-pretraining-contamination)).
- **Architecture differs from the paper:** every backbone here is decoder-only and causal, over
  context + horizon. Rasul et al. and V1 used encoder-decoders.
- **Hardware:** results are from Apple MPS and CPU. A run is exactly reproducible on one device,
  but the same seed on the other device trains differently and scores about as differently as
  another seed would. Each run records its device; in the 10-seed reruns the Electricity
  per-step models ran on CPU and everything else on MPS. The CUDA-only backbones are wired up but untested: Gated DeltaNet, GLA and Mamba-2
  via the `flash-linear-attention` and `mamba-ssm` libraries.
- **Not run yet:** TimesFM-3, Timestral and TiRex adapters. The xLSTM backbone is not wired up.

## What's next

A literature review of how to improve these results is in
[docs/improvements-2026-11.md](docs/improvements-2026-11.md). In short, in this order:

1. ~~**Measure better before training more**~~ (done 1 Dec 2026: path-level scores, unbiased
   energy score, calibration, saved samples, window-paired tests with Holm; see
   [results §4.6](docs/results-2026-11.md#46-metrics-v2-rerun-path-scores-pooled-seeds-and-calibration-1-dec-2026)).
   Still open: a backtest with many more test windows.
2. **Cheap fixes to the trained models.**
   - ~~Pool seeds into one forecast~~ (done: −13 to −24% CRPS-sum). Report pooled rows from now
     on, next to per-seed means.
   - ~~Make Solar's night output exactly zero~~ (done: the zero gate, a small gain). Next, leave
     the gated night steps out of the training loss, which may rescue the faithful MAF on Solar.
   - Scale each series by its training history instead of the last 24 steps. A near-identical
     energy-score Transformer reports 0.0216 on Electricity that way, against 0.0375 here.
   - Train on energy + variogram + CRPS of the sum, with early stopping on validation windows.
3. **A fair foundation-model comparison.**
   - Build a 2026 test set that no model has seen: PV_Live solar and ENTSO-E load.
   - Add Timestral and TiRex-2.
   - E4: ~~Chronos-2 quantiles as model inputs~~ (interim: helps, doesn't beat Chronos-2).
     Next, keep Chronos-2's marginals by construction: generate a correction to its copula
     samples, or learn only the copula.
4. **The real 2026 efficiency comparison, on a CUDA GPU:** FlashAttention vs Gated DeltaNet vs
   Mamba-2 vs xLSTM.

Further experiments, from inference-cost profiling to synthetic pretraining, are in
[docs/experiment-ideas-2026-11.md](docs/experiment-ideas-2026-11.md). What can be done while no
models can be trained is in [docs/next-experiments-2026-12.md](docs/next-experiments-2026-12.md):
analyses of the saved samples, and scoring the saved checkpoints on about 10× more test windows
from the original data. The original plan, with
research questions and sources, is in
[docs/research-plan.md](docs/research-plan.md).

---

## Reproduce

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[dev,data,reformer,fm]'   # add ,cuda on a Linux + NVIDIA box
pytest -q                                      # 36 tests
```

```bash
# one run (Rasul et al. defaults: context 24, lags 1/24/168, d_model 32, 40 epochs)
fflows-train --dataset electricity --backbone transformer --head maf --seed 0

# experiment grids: resumable, and several worker pools can share one grid
python scripts/run_grid.py v1_exp1 v1_exp2 --workers 4                       # V1 replication
python scripts/run_grid.py v2 v2b confirm10 --workers 3 --device cpu --threads 4 --reverse
python scripts/run_grid.py v3 confirm10_v3 --workers 3        # energy-score + whole-horizon
python scripts/summarize.py runs/v1_exp1 runs/v1_exp2 runs/v2 runs/v3 --out results/summary.md
# the canonical 10-seed runs (metrics v2, saved samples + checkpoints), ~3 h on an M5 Pro
python scripts/run_grid.py rerun10 --workers 3
python scripts/run_grid.py rerun10 --only tmaf_es tmaf tmaf_jit --workers 3 --device cpu --threads 4 --reverse
# comparisons: exact permutation tests + Holm, TOST, window-paired bootstrap
python scripts/compare.py --spec results/comparisons.json --dirs runs/rerun10 --out results/comparisons_rerun10.md
python scripts/compare.py --spec results/comparisons_v2.json --dirs runs/rerun10 --out results/comparisons_v2_results.md
# seed pooling and calibration from the saved samples; re-scoring with post-processing
python scripts/pool_seeds.py runs/rerun10 --out results/pooled.md
python scripts/rescore.py runs/rerun10 --out runs/rerun10_clip0 --clip-min 0
python scripts/rescore.py runs/rerun10 --dataset solar --zero-gate-days 7 --tag-suffix +gate7 --out runs/rerun10_gate7
python scripts/compare.py --spec results/comparisons_gate.json --dirs runs/rerun10 runs/rerun10_gate7 --out results/comparisons_gate_results.md

# memory / speed sweeps (no data needed)
python scripts/memory_sweep.py --models tmaf rmaf lsh_tmaf rmaf_full ssd lstm_maf \
    --contexts 24 48 96 144 192 --out results/memory_context_v1range.csv
python scripts/memory_sweep.py --models tmaf rmaf_full --layers 3 4 5 6 8 12 --contexts 24 \
    --out results/memory_layers.csv

# zero-shot Chronos-2 with a residual copula
python scripts/zero_shot_fm.py --dataset solar --models chronos2_mv --context 2048 --copula residual
python scripts/zero_shot_fm.py --dataset solar --models chronos2_mv --context 2048 --copula gaussian \
    --seeds 0 1 2 3 4 5 6 7 8 9 --runs-dir runs/chronos2      # metrics v2 + samples, per seed

# E4: cache Chronos-2 quantiles (~30 min Solar, ~2 h Electricity), then train on them
python scripts/cache_chronos.py --dataset solar --context 2048 --stride 3
python scripts/run_grid.py e4 --datasets solar --workers 3
python scripts/compare.py --spec results/comparisons_e4.json --dirs runs/e4 runs/chronos2 runs/rerun10 --out results/comparisons_e4_results.md
```

| Grid | What it runs |
|---|---|
| `v1_exp1` | V1's main benchmark: 4 models × 2 datasets × 5 seeds |
| `v1_exp2` | Layer count × reversibility on Electricity, 20 fixed epochs |
| `v2`, `v2b` | Flow-matching and SSD variants, jitter, context 168, asinh (3 seeds) |
| `confirm10` | The best six round-1 models extended to seeds 0–9 |
| `v3` | Energy-score head, whole-horizon FM / FM-asinh / energy score (3 seeds) |
| `confirm10_v3` | Energy-score head and whole-horizon FM-asinh extended to seeds 0–9 |
| `rerun10` | The canonical 10-seed runs with metrics v2 and saved samples |
| `e4` | Whole-horizon FM / energy score with Chronos-2 quantile inputs, 10 seeds |

`--only <tag> ...` restricts a pool to some models, e.g. a CPU pool for the cheap ones.

Raw per-run outputs go to `runs/<grid>/<run>/` (git-ignored):
- `results.json`: config, device, git revision, memory, loss history, metrics, and
  `per_window` scores. Per-window scores are kept as CRPS terms and per-step energy and
  variogram scores, so windows can be paired and resampled.
  `fflows.metrics.aggregate_windows` recombines them.
- `forecasts.npz`: samples `[windows, S, H, N]`, targets and the energy and variogram scales.
  It is about 23 MB per Electricity run.
- `model.pt`: final weights.

Use `--save-samples False` or `--save-checkpoint False` to skip the large files. Runs made
before 1 Dec 2026 have only `results.json`, without `per_window`.

The aggregated tables are committed in
[`results/`](results/): `summary.md` has the 10-seed tables first, `summary.json` has one row
per run, and the memory sweeps are in `memory_*.csv`.

## Layout

```
src/fflows/          the study (frozen): V1 replication and the round 1-2 models
  data.py            GluonTS *_nips loaders (aligned by end time), synthetic data, window sampling
  model.py           FlowForecaster = causal backbone + emission head (generalises TMAF / RMAF)
  horizon.py         HorizonForecaster: series tokens, whole 24-step path via FM or energy score
  backbones/         transformer (SDPA) | lstm | ssd (pure-PyTorch Mamba-2-style) | reformer
                     | gated_deltanet, deltanet, gla (fla, CUDA, untested)
                     | mamba2 (CUDA, untested) | xlstm (not wired up)
  heads/             maf (+BatchNorm, as pytorch-ts) | flow_matching | energy | gaussian
  metrics.py         crps_sum (GluonTS-compatible), crps_marginal, energy / variogram score per
                     step and over the path, coverage, PIT; per-window scores + aggregation
  stats.py           permutation test, Holm, TOST, bootstrap, window-paired bootstrap, MDE
  postprocess.py     zero gate: structural zeros from the history (Solar nights)
  copula.py          marginal quantiles -> joint samples (Gaussian / backtest-residual copula)
  profiling.py       allocator-based train-step memory, peak memory / time
  train.py           CLI: train + evaluate one config -> runs/<grid>/<name>/{results.json,
                     forecasts.npz, model.pt}
src/fflows_perf/     the performance track (no results yet); uses only data, metrics, stats,
                     postprocess and profiling from fflows
  scaling.py         per-series scale fitted on the training series, asinh, sample bound
  splits.py          validation windows held out from the training tail
  recipe.py          weight averaging (EMA), warm-up + cosine schedule, weight-decay groups
  model.py           JointForecaster: whole-horizon series tokens on global scaling
  ensemble.py        equal-weight pooling of members
  train.py           CLI: train members with validation selection, pool -> runs/perf/<name>/
scripts/             run_grid.py, summarize.py, compare.py, pool_seeds.py, rescore.py,
                     memory_sweep.py, zero_shot_fm.py
results/             committed result tables (markdown / JSON / CSV)
docs/                results, improvement and experiment reviews, plan, V1 summary + PDF
reports/             literature and talk reviews written as standalone reports
tests/               metrics, MADE masks, flow normalisation, causality, SSD vs recurrence, copula,
                     energy-score propriety, whole-horizon no-future-leak, path / temporal scores,
                     calibration with ties, permutation / Holm / TOST / window bootstrap;
                     test_perf.py: the performance track and its isolation from the study
```

## Docs

- [docs/results-2026-11.md](docs/results-2026-11.md): full results, with every table,
  diagnosis and caveat.
- [docs/improvements-2026-11.md](docs/improvements-2026-11.md): literature review of how to
  improve the results, with a prioritised list.
- [docs/experiment-ideas-2026-11.md](docs/experiment-ideas-2026-11.md): literature review of
  new experiments: efficiency, evaluation settings, datasets and modelling.
- [docs/next-experiments-2026-12.md](docs/next-experiments-2026-12.md): next experiments
  sorted by what they need (saved samples, inference only, or new training), and published
  numbers to compare against.
- [docs/replication-gap-2026-12.md](docs/replication-gap-2026-12.md): a code-level audit of
  five published models' training and evaluation protocols against this repo's.
- [docs/perf-track.md](docs/perf-track.md): the performance track, what it changes in the
  foundations and why, and what it does not have yet.
- [reports/Probabilistic forecasting landscape 2026.md](reports/Probabilistic%20forecasting%20landscape%202026.md): a review of the field in
  December 2026 (pretrained quantile models, weather ensembles, practice, evaluation, language
  models, 24 recorded talks) and the change of direction it suggests. The working notes and
  talk transcripts behind it are not in the repo.
- [docs/research-plan.md](docs/research-plan.md): the 2026 landscape, research questions,
  experiments E0–E4, and sources.
- [docs/v1-summary.md](docs/v1-summary.md): what the 2022 thesis did and found.
- [docs/thesis-v1-norling-2022.pdf](docs/thesis-v1-norling-2022.pdf): the original thesis.

## References

- Rasul, Sheikh, Schuster, Bergmann, Vollgraf. *Multivariate Probabilistic Time Series
  Forecasting via Conditioned Normalizing Flows.* ICLR 2021.
  [arXiv:2002.06103](https://arxiv.org/abs/2002.06103)
- Kitaev, Kaiser, Levskaya. *Reformer: The Efficient Transformer.* ICLR 2020.
  [arXiv:2001.04451](https://arxiv.org/abs/2001.04451)
- Ansari et al. *Chronos-2: From Univariate to Universal Forecasting.* Amazon, 2025.
  [arXiv:2510.15821](https://arxiv.org/abs/2510.15821) (`amazon/chronos-2` on Hugging Face).
- Dao, Gu. *Transformers are SSMs (Mamba-2).* ICML 2024.
  [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
- Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023.
  [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- Gneiting, Raftery. *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA 2007
  (the energy score).
- Shen, Meinshausen. *Engression: Extrapolation through the Lens of Distributional
  Regression.* JRSS-B 2025 (energy-score-trained generators).
- Liu et al. *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting.*
  ICLR 2024. [arXiv:2310.06625](https://arxiv.org/abs/2310.06625)
- PathFM, [arXiv:2610.22358](https://arxiv.org/abs/2610.22358) (2026) and Enformer,
  [arXiv:2603.11909](https://arxiv.org/abs/2603.11909) (2026): recent whole-path flow-matching
  and energy-score forecasters that motivated round 2.

## License

The code is under the [MIT License](LICENSE). The V1 thesis PDF in `docs/` is the author's own
work, included for reference; it is also published on
[DiVA](https://kth.diva-portal.org/smash/record.jsf?pid=diva2:1643662). The Solar and
Electricity datasets are not included: GluonTS downloads them, under their original terms.
