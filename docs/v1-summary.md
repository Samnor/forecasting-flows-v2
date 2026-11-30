# V1: what the 2022 thesis did, found, and left open

**Samuel Norling, "Probabilistic Forecasting through Reformer Conditioned Normalizing Flows"**,
MSc Machine Learning, KTH EECS, Feb 2022 (TRITA-EECS-EX-2022:34). Supervisors: Michael Welle,
Petra Poklukar. Examiner: Danica Kragić Jensfelt.
DiVA: <https://kth.diva-portal.org/smash/record.jsf?pid=diva2:1643662>. Local copy:
[`thesis-v1-norling-2022.pdf`](thesis-v1-norling-2022.pdf).

## Question

> Can the probabilistic forecasting model Transformer MAF be made more efficient by replacing the
> Transformer with a Reformer?

"More efficient" meant less GPU memory allocated at similar forecast quality (CRPS-sum).

## Setup

- **Base model:** Transformer-MAF (TMAF) from Rasul et al. 2020/21, *Multivariate Probabilistic
  Time Series Forecasting via Conditioned Normalizing Flows* (arXiv:2002.06103). An
  encoder-decoder Transformer whose per-step output conditions a Masked Autoregressive Flow over
  all N series.
- **New model:** Reformer-MAF (RMAF). Same as TMAF but uses the encoder-decoder Reformer from
  `lucidrains/reformer-pytorch` (LSH attention, reversible residuals, chunked FFN). There was
  also a hybrid "LSH Transformer MAF".
- **Stack:** PyTorchTS (Zalando) and GluonTS. Ran on one consumer GPU (the thesis says "RTX 2800
  Ti", probably a 2080 Ti).
- **Data:** `solar_nips` (137 series) and `electricity_nips` (370 series), hourly, 24-step
  horizon.
- **Metric:** CRPS-sum, plus GPU memory sampled at chosen points inside the models, plus counts
  of NaN/inf "failed" runs.

## Results

- **E1, reproduction.** TMAF and RMAF reach the same CRPS-sum: Solar 0.394 ± 0.036,
  Electricity 0.025. LSTM-RealNVP did best in this reproduction (0.321 / 0.022).
  LSH-Transformer-MAF was worse (0.447 / 0.030).
- **E2, reversibility (LSH off).** With early stopping, RMAF failed 25/25 runs (NaN/inf). With
  fixed epochs it ran, at similar CRPS but less stably. **RMAF used about 7–8× more memory than
  TMAF**, though its memory stayed flat as layers were added.
- **E3, context length 48→192 (LSH on).** RMAF used *more* memory than TMAF at every length:
  about 70% more at 192.

**Conclusion:** no evidence that RMAF is more memory efficient. Suggested causes were the overhead
from reversible layers, the encoder→decoder concatenation, the `einsum`-based attention in the
Reformer implementation, and contexts far too short (<1000) for LSH to pay off.

**Future work the thesis listed**, and how V2 picks each one up:

1. An official or optimised implementation → V2 uses fused kernels (SDPA/FlashAttention, `fla`
   Triton kernels, `mamba-ssm`). The CUDA runs are still open.
2. Much longer sequences and sweeping chunk sizes → the V2 Mac sweep reaches context 6144;
   ≥12k is planned on CUDA.
3. Other efficient transformers (Performer, linear attention, Compressive) → V2 E1 uses their
   2026 descendants: Gated DeltaNet, GLA, Mamba-2, xLSTM. On the Mac, a pure-PyTorch
   Mamba-2-style SSD stands in.
4. Varying the flow, or replacing MAF → V2 E2 tests MAF against flow-matching and energy-score
   heads, and a whole-horizon model.

## Things to fix in V2 (methodology)

These are fixes worth making, not criticisms. Most were reasonable choices for a 2021 MSc
project.

- **Seed selection.** Table 3 reports the best 20 of 30 runs. V2 reports every seed and adds
  bootstrap CIs.
- **Memory measurement.** Memory was sampled at different hand-picked points in TMAF and in RMAF,
  which the thesis itself notes. V2 measures allocator-based activation and peak memory over a
  full train step (`fflows.profiling`). Measured that way, V1's 7–8× overhead reverses
  (results §3).
- **Instability.** Many runs were lost to NaN/inf. V2 adds gradient clipping, a soft clamp on the
  MAF log-scales, and a pre-norm architecture. Failures are still recorded, not dropped.
- **Reproduction gap.** Rasul et al. (Table 2) report Transformer-MAF CRPS-sum of 0.301 ± 0.014
  on Solar and 0.0207 on Electricity; the thesis got 0.394 and 0.025. V2's E0 did not close the
  gap: with every seed counted, the faithful replication is unstable (results §1).
- **Check:** TMAF and RMAF have *identical* Solar results down to the std (0.394 ± 0.036). This
  could be a copy error in Table 3, or a sign the swap didn't take effect in that run. Worth
  checking against the original logs if they still exist.
- **Typos.** §7.1 swaps the datasets: it says 0.394 for Electricity and 0.025 for Solar, while
  Table 3 has the reverse. §6.4.3 still has "Figure XXX/YYY" placeholders.
- **Metric.** CRPS-sum alone is weak at telling methods apart. V2 also reports marginal CRPS,
  energy score and variogram score.
