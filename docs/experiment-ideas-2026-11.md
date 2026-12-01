# Future experiments: a literature review, Nov 2026

This is a desk review, done 30 Nov 2026, of *new* experiments worth running after the fixes in
[improvements-2026-11.md](improvements-2026-11.md). That document is about making the current
results better and more credible. This one is about new questions. No experiments were run for
it.

Most experiments below need forecast samples and per-window scores to be saved. `train.py` has
saved both since 1 Dec 2026 (improvements §7, item 2); runs made before that must be re-run.

Claims marked *(abstract)* were checked only against an abstract, and *(unverified)* ones only
against a snippet or secondary source. "No prior work found" means only that the searches found
none.

## Summary

The most informative new experiments, in the order suggested in §4:

1. **Synthetic data with a known true distribution (B1).** It is the only way to measure
   exactly how much cross-series and temporal dependence each head recovers. The current
   metrics have provably weak power for that.
2. **Where inference time actually goes (A1).** The backbone is re-run over the whole window
   for each of the 24 steps, and MAF sampling loops over all N series per step. The emission
   head, not the backbone, likely dominates forecast cost, which changes what "efficient" means
   for V1's question.
3. **Checkpointing as the baseline for reversible layers (A2).** V1 and V2 compare reversible
   layers with a model that stores every activation. Since about 2020, the standard
   alternative is activation checkpointing, so that is the comparison a reviewer will ask for.
4. **Weather covariates for Solar (B3).** NREL's source data ships per-plant day-ahead
   forecasts, so a realistic covariate is available for the 2006 Alabama plants.
5. **A foundation-model baseline that never saw these datasets (C3), and pretraining the
   whole-horizon model on synthetic data only (C4).** No paper was found that trains a
   *probabilistic multivariate* forecaster on synthetic data alone, so C4 may be new.
6. **A reversible SSD backbone (A3).** No reversible Mamba, SSM or linear-attention paper was
   found. It would connect V1's reversible layers to the 2026 backbones.

## A. Efficiency: V1's question, sharpened

### A1. Where inference cost goes, and how it scales with N

- **Why:** in `model.py`, sampling re-runs the backbone over the full window for each of the 24
  horizon steps (there is a TODO for KV or state caching). `MAFHead.sample` inverts the flow one
  dimension at a time, so Electricity needs 24 × 3 × 370 ≈ 26,600 sequential MADE passes per
  forecast, against 24 backbone passes. Reversible layers only save memory kept for the backward
  pass, so they do nothing at inference.
- **Hypothesis:** from N ≈ 370 upward, the emission head dominates forecast time, and swapping
  the backbone barely matters at inference.
- **Setup:** time one forecast (100 samples × 24 steps), split into backbone and head.
  - Backbone modes: full-window re-run (as now), Transformer with a KV cache, and SSD in
    recurrent mode (`ssd_recurrent` already exists).
  - Heads: MAF, per-step flow matching, energy score, whole-horizon flow matching.
  - Euler steps at inference only: {1, 2, 4, 8, 32}, with no distillation.
  - Synthetic N ∈ {137, 370, 963, 2000, 8600}.
- **Measure:** milliseconds and peak MB per forecast, and CRPS-sum against Euler steps on real
  data.
- **Expected:** MAF time grows linearly with N and dominates. The energy-score head, already a
  one-step generator, gives the best cost/quality trade-off.
- **Effort:** 1–2 days, laptop.
- **Literature:** one-step MeanFlow-style generators exist for weather
  ([Tyche, 2605.06916](https://arxiv.org/abs/2605.06916)), traffic
  ([CoReFlow, 2611.05715](https://arxiv.org/abs/2611.05715)) and dynamical systems
  ([2605.05540](https://arxiv.org/html/2605.05540v2)) *(abstracts)*. None reports Solar or
  Electricity.

### A2. Checkpointing as the fair baseline for reversible layers

- **Hypothesis:** at 3–6 layers, per-layer checkpointing gets close to reversible memory at
  about 1.3× step time, against the 2.5–6× measured for the reversible Reformer. Reversible
  layers only win from about 8–12 layers.
- **Setup:** in `scripts/memory_sweep.py`, add `torch.utils.checkpoint` per block, and a
  selective policy that recomputes only the attention or SSD mixer
  (`create_selective_checkpoint_contexts`,
  [PyTorch docs](https://docs.pytorch.org/docs/2.15/checkpoint.html)).
  - Skip CPU offloading: on unified memory it should save nothing (reasoning, not measured).
  - Also profile why the reversible step is so slow. In theory the overhead is about one extra
    forward pass.
- **Measure:** activation memory and step time against depth {3, 6, 12, 24} and context.
- **Effort:** a day, laptop.
- **Literature:**
  - PaReprop puts reversible backprop's theoretical throughput loss at 25%
    ([2306.09342](https://arxiv.org/abs/2306.09342)), and RevViT reports up to 15.5× memory
    saving ([2302.04869](https://arxiv.org/abs/2302.04869)).
  - Reversible LLMs ([2512.02056](https://arxiv.org/abs/2512.02056)) report about 10× larger
    batches, but do not benchmark against checkpointing.

### A3. A reversible SSD backbone

- **Why:** this connects V1's reversible layers to the 2026 backbones. No reversible Mamba, SSM
  or linear-attention paper was found. The Simplified RevNets slides (NeurIPS 2026) list
  reversible linear attention as future work
  ([slides](https://neurips.cc/media/neurips-2026/Slides/148514.pdf)).
- **Setup:** wrap the SSD mixer and MLP in RevNet coupling, the scheme that `reformer-pytorch`
  (used by `ReformerBackbone`) applies to attention.
- **Measure:** memory, step time, gradient error against plain autograd, and whether
  reconstruction error grows with depth and context. Reversible LLM work warns about round-off
  error.
- **Expected:** memory near the Reformer's (305 MB at context 6144, against 1,620 MB for SSD) at
  about 1.5–2× SSD's step time. If SSD keeps its speed, that beats the Reformer outright.
- **Effort:** 2–3 days, laptop.

### A4. Does long context help forecast quality?

- **Why:** §3 of the results measures memory up to context 6144 on random data. Whether long
  context improves *forecasts* is untested; on Solar, context 168 made the Transformer worse.
- **Hypothesis:** CRPS-sum stops improving at about twice the dominant period. If so, contexts
  of 3k–6k only cost memory. Saturation at about 2 periods is reported for foundation models
  ([Nogales et al., ICML 2026](https://icml.cc/virtual/2026/68280)) *(unverified)*, but not
  for models trained from scratch.
- **Data:** UCI ElectricityLoadDiagrams 2011–2014, 370 clients at 15-minute resolution
  ([UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)): a daily
  period of 96 steps and a weekly one of 672. That it is the source of `electricity_nips` is
  likely but unverified.
- **Setup:** context ∈ {96, 192, 672, 1344, 2688, 5376} for SSD, the Reformer and the
  Transformer, with and without lag features. Lag features already carry weekly information and
  confound the sweep.
- **Effort:** 2–3 days. Laptop to about 2k context; CUDA beyond.

### A5. Efficient attention across series instead of time

- **Why:** in the whole-horizon series-token model, attention costs N² across series. At large
  N, that axis is where LSH or linear attention would pay off, not the time axis V1 studied.
- **Data:** Traffic (963 series), Wiki (2,000), or LargeST (8,600 sensors, CC BY-NC,
  [2306.08259](https://arxiv.org/abs/2306.08259)).
- **Baselines:** a low-rank Gaussian copula ([Salinas et al. 2019](https://arxiv.org/abs/1910.03002))
  and TACTiS-2, whose parameter count grows linearly in N
  ([2310.01327](https://arxiv.org/abs/2310.01327)). Neither paper gives a series-count sweep
  with measured memory.
- **Effort:** about 3 days. Laptop to N ≈ 2k; CUDA for 8.6k.

### A6. Energy per forecast on Apple silicon

- **Setup:** `sudo powermetrics` at 100 ms with the CPU and GPU samplers. Report joules per
  forecast and per training step above idle, after warm-up, as a median of repeats.
- **Caveats:**
  - `powermetrics` gives model-based estimates, not hardware-metered power
    ([Eclectic Light](https://eclecticlight.co/2023/11/07/estimating-energy-use-for-apple-silicon-chips/)).
  - macOS 27 broke the sudo-free power counters that tools like macmon use
    ([macmon README](https://github.com/vladkens/macmon)).
  - Zeus claims Apple-silicon support, but which rails it reads is *(unverified)*.
- **Effort:** half a day, run alongside A1 and A2.

## B. Where and how to evaluate

### B1. Synthetic data with a known true distribution

- **Why:** the energy score detected missing correlations only for d ≤ 64 with ≥ 512 samples
  in Marcotte et al. (ICML 2023, [2304.09836](https://arxiv.org/abs/2304.09836);
  [code](https://github.com/ServiceNow/regions-of-reliability)). Our N is 137 and 370 with 100
  samples. With a known true distribution, dependence recovery can be measured directly instead.
- **Setup:** replace `make_synthetic` in `data.py` with a generator whose exact conditional
  distribution can be sampled (its current AR factor is only partly observed):
  - a VAR(1) driver with a Gaussian or t copula and known correlation blocks;
  - zero-inflated "night" marginals, to mimic Solar;
  - a two-regime Markov switch.
- **Measure:** each score's gap to the true model's score, the Frobenius error of the predicted
  correlation matrices (across series and across time), and copula PIT tests.
- **Expected:** the ranking of heads can change, and the energy score will miss correlation
  errors that the variogram score and the correlation error catch.
- **Effort:** 1–2 days, laptop. FinStressTS uses similar regime-switching and zero-inflated
  families with a known generating process ([2606.03184](https://arxiv.org/abs/2606.03184))
  *(abstract)*.

### B2. Score forecasts by the cost of a decision

- **Hypothesis:** rankings by decision cost differ from rankings by CRPS-sum or energy score,
  most of all for decisions that depend on the whole 24-hour path.
- **Setup:**
  - Solar: commit a day-ahead schedule for PV plus a battery against imbalance penalties, as a
    scenario linear program over the samples, then settle on the real outcome.
  - Electricity: size reserves on regional sums with a newsvendor cost.
- **Measure:** realised cost and regret, and Kendall's τ between the cost ranking and each
  score's ranking over all models and seeds.
- **Literature:**
  - Dumas et al. compared a flow, a VAE and a GAN on GEFCom2014: the VAE scored best on wind
    quality, but the flow earned the most in trading
    ([2106.09370](https://arxiv.org/abs/2106.09370)).
  - Stratigakos, Pineda & Morales (IJF 2025) found that a better CRPS did not give lower decision
    cost ([IJF](https://ideas.repec.org/a/eee/intfor/v41y2025i3p1112-1125.html)) *(abstract)*.
  - Caveat: Hirsch & Ziel (2026) show battery-trading profit is not a strictly proper score and
    discriminates poorly ([2604.19580](https://arxiv.org/html/2604.19580)). Report cost next to
    the scores, never instead of them.
- **Effort:** 2–3 days, laptop (scipy LP).

### B3. Weather covariates for Solar

- **Why:** the 137 Alabama plants are simulated. NREL's source release, "Solar Power Data for
  Integration Studies", also ships **day-ahead forecasts** per plant
  ([page](https://www.nlr.gov/grid/solar-power-data.html);
  [`al-pv-2006.zip`](https://www.nlr.gov/docs/libraries/grid/al-pv-2006.zip), 53 MB). NREL now
  publishes under the name NLR.
- **Hypothesis:** shared weather explains most of the correlation between plants. Given weather,
  the learned dependence matters less, and the gap between joint and independent models
  shrinks.
- **Setup:**
  - Match the 137 `solar_nips` columns to the plant files by correlation. That they match one to
    one is *(unverified)*.
  - Feed the day-ahead forecasts as known-future covariates to the trained models, and to
    Chronos-2, which supports past-only, known-future and categorical covariates
    ([2510.15821](https://arxiv.org/html/2510.15821)).
  - Use reanalysis (ERA5 via
    [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api), or NSRDB) only as a
    "perfect weather" upper bound, because it contains the outcome.
- **Measure:** the change in CRPS-sum, energy and variogram scores, joint against independent.
- **Effort:** 1–2 days, laptop. Electricity has no comparable covariate: UCI only says the
  clients are in Portugal.

### B4. The other Rasul et al. datasets

- **What each one tests:**
  - Traffic (963 series, values in (0, 1)) and Wiki (2,000 series, counts): scaling with N.
  - Taxi (1,214 series, 30-minute counts) and Wiki: count data, which Rasul et al. dequantised.
  - Exchange (8 series, daily, horizon 30): a low-dimensional sanity check.
- **A statistical bonus:** Taxi has 56 test windows (CSDI, Table 6), against 7 for Solar and
  Electricity.
- **Effort:** Exchange, Traffic and Taxi fit a laptop. MAF on Wiki probably does not.

Published CRPS-sum, lower is better:

| Method | Exchange | Traffic | Taxi | Wiki | Source |
|---|---|---|---|---|---|
| GP-Copula | 0.007 | 0.078 | 0.208 | 0.086 | [2002.06103](https://arxiv.org/abs/2002.06103), Table 1 |
| LSTM-MAF | 0.005 | 0.069 | 0.161 | 0.067 | 2002.06103, Table 1 |
| Transformer-MAF | 0.005 | 0.056 | 0.179 | 0.063 | 2002.06103, Table 1 |
| TimeGrad | 0.006 | 0.044 | 0.114 | 0.0485 | [2101.12072](https://arxiv.org/abs/2101.12072), Table 2 |
| CSDI | – | 0.020 | 0.123 | 0.047 | [2107.03502](https://arxiv.org/abs/2107.03502), Table 5 |
| TSFlow, multivariate | 0.0073 | 0.0217 | – | – | [2410.03024](https://arxiv.org/abs/2410.03024), Table 14 |
| MG-TSD | – | 0.032 | 0.116 | 0.053 | [2403.05751](https://arxiv.org/abs/2403.05751), Table 1 |
| Re-runs in MG-TSD: Transformer-MAF / TimeGrad | – | 0.050 / 0.041 | 0.153 / 0.126 | 0.064 / 0.056 | 2403.05751, Table 1 |

### B5. Score summaries of the forecast path

- **Setup:** add the CRPS of the daily total, of the daily peak, and of the first time a
  threshold is crossed, per series and for the sum.
- **Why:** fps-bench (PathFM) adds exactly such functionals, alongside path energy and variogram
  scores ([repo](https://github.com/autogluon/PathFM)). The repo is CC BY-NC and has no API for
  outside models, so reimplementing the scores is simpler than plugging in.
- **Effort:** hours.

### B6. Same-protocol re-runs of the baselines in ProbTS

- **Why:** re-implementations land 15–100% above published numbers (improvements §1).
  [ProbTS](https://github.com/microsoft/ProbTS) (MIT) runs TimeGrad, CSDI, GRU-MAF,
  Transformer-MAF, TSDiff, Chronos and Moirai on the `*_nips` datasets under one protocol.
  Running it would place V2's numbers against baselines run the same way.
- **Effort:** about a day. Its last update was May 2025, so expect some dependency friction.

## C. Modelling

### C1. Forecast the total separately, then reconcile

- **Hypothesis:** the sum of all series is smooth and easy to forecast. Reweighting joint samples
  by a separate forecast of the total improves CRPS-sum, mostly on Electricity, where the
  energy-score head's dependence is poor.
- **Setup:**
  - Draw about 2,000 joint samples per window (cheap for the generator and whole-horizon models).
  - Fit a univariate model to the total.
  - Weight each sample by the total forecast's density at that sample's sum, and resample 100.
    With a single aggregate, the BUIS algorithm reduces to this importance sampling
    ([2210.02286](https://arxiv.org/abs/2210.02286)) *(abstract)*.
  - Compare with projection (MinT) reconciliation of the samples
    ([Panagiotelis et al., EJOR 2023](https://ideas.repec.org/a/eee/ejores/v306y2023i2p693-706.html))
    *(abstract)*.
- **Measure:** CRPS-sum, plus marginal CRPS, energy and variogram scores to check that the
  individual series don't get worse, and the effective sample size.
- **Caveat:** this mostly turns CRPS-sum into a univariate contest, so report it as its own row.
- **Effort:** hours, post-hoc.

### C2. Post-hoc recalibration on validation days

- **Setup:**
  - Scale each step's sample spread around its mean, with the factor fitted on windows before
    the test period.
  - Recalibrate the sum's quantiles, which is equivalent to split conformal
    ([Dheur & Ben Taieb, ICML 2023](https://proceedings.mlr.press/v202/dheur23a.html))
    *(abstract)*.
  - For the MAF, latent recalibration keeps an explicit density
    ([2505.16636](https://arxiv.org/abs/2505.16636)) *(abstract; tested on tabular and image
    data only)*.
- **Measure:** CRPS-sum, energy score, PIT and coverage, with and without seed pooling.
- **Note:** CopulaCPTS ([2212.03281](https://arxiv.org/abs/2212.03281)) and MultiDimSPCI
  ([2403.03850](https://arxiv.org/abs/2403.03850)) give regions, not samples, so they cannot
  change CRPS. Use them for joint coverage only.
- **Effort:** a day, post-hoc.

### C3. A foundation-model baseline that never saw these datasets

- **Why:** Chronos-2 was trained on Electricity and Solar (improvements §3), so a fair
  "zero-shot" row needs a model pretrained on synthetic data only.
- **Setup:** TabPFN-TS marginals with the existing copulas. Its backbone is pretrained purely
  on synthetic data; it is univariate and Apache-2.0
  ([repo](https://github.com/PriorLabs/tabpfn-time-series)). Its default client calls a cloud
  API, so run the model locally. Avoid the fine-tuned TabPFN-TS-3 checkpoint, whose fine-tuning
  data is not stated. TempoPFN (40M, synthetic only,
  [2510.25502](https://arxiv.org/abs/2510.25502)) is an alternative if its weights are public
  *(unverified)*.
- **Expected:** better than seasonal naive, clearly behind in-domain Chronos-2.
- **Effort:** a day, laptop.

### C4. Pretrain the whole-horizon model on synthetic multivariate data

- **Why:** no paper was found that pretrains a *probabilistic multivariate* forecaster on
  synthetic data only. TimePFN is point-only and TempoPFN and TabPFN-TS are univariate. It would
  also give a trained model that has never seen Solar or Electricity.
- **Evidence:** TimePFN ([2502.16294](https://arxiv.org/abs/2502.16294)) generates multivariate
  series from Gaussian-process kernels mixed across channels and trains a channel-mixing
  Transformer with MSE: 1.5M windows, about 10 hours on one L40S.
  - Zero-shot on Electricity, MSE 0.315 against 1.618 for seasonal naive. Mixing channels in
    the synthetic data beats independent channels (0.315 against 0.350).
  - Zero-shot on Solar it fails at sunrise and sunset (0.941 against 0.910 for seasonal
    naive), but after fine-tuning on 500 windows it beats iTransformer (0.269 against 0.307).
  - Chronos-2 trained on synthetic data only is reported to be only slightly below the full
    model on GIFT-Eval ([2510.15821](https://arxiv.org/html/2510.15821), §5.4).
- **Setup:**
  - Data: TimePFN-style mixed GP kernels, Chronos-2-style cross-series transforms, and a Solar
    prior (a clipped daily sine times a cloud process, with exact zeros).
  - Loss: energy score, or flow matching, over the whole 24 × N path.
  - Fine-tune with budgets of 50, 500 and all training windows.
- **Measure:** zero-shot and few-shot CRPS-sum, seed variance, and results on the 2026 test set
  (improvements §3.3).
- **Effort:** 1–2 weeks. TimePFN's scale fits a laptop; TempoPFN's (8–16 A100s) does not.

### Considered and not recommended at this scale

- **Diffusion models:** Diffusion Forcing reports 0.289 on Solar and 0.023 on Electricity
  ([2407.01392](https://arxiv.org/abs/2407.01392), App. E.1), no better than V2 already has.
  TimeDiT's Electricity number is implausible.
- **Tokenised autoregressive models with joint samplers:** no Solar or Electricity evidence was
  found. Their one advantage here, exact zeros, is covered by the night-zeros handling in
  improvements §4.
- **Online fine-tuning during the test period:** an audit that releases labels only after the
  horizon found at most a 0.5% significant gain, and leaky evaluation inflated gains by up to
  110% ([2610.12232](https://arxiv.org/abs/2610.12232)) *(abstract)*. Worth running only as a
  control for distribution shift.
- **Mixture-of-experts:** no support at this scale was found.

## 4. Suggested order

| Phase | Experiments | Hardware | Effort |
|---|---|---|---|
| 0. Prerequisites | Save samples, per-window scores and checkpoints; metric fixes (improvements §7, items 2–4) | laptop | 1–2 days |
| 1. Cheap and informative | B1 synthetic truth, A1 inference profile, A2 checkpointing, A6 energy | laptop | about a week |
| 2. Post-hoc gains | C1 reconciliation, C2 recalibration, B5 path functionals | laptop | 2–3 days |
| 3. New data | B3 Solar weather, B4 Traffic, Taxi and Exchange, C3 synthetic-only baseline, B6 ProbTS | laptop | 1–2 weeks |
| 4. Possible contributions | A3 reversible SSD, C4 synthetic pretraining, B2 decision cost | laptop | 2–4 weeks |
| 5. CUDA | A4 beyond 2k context, A5 at N = 8.6k, the efficiency rerun (improvements §6) | GPU | GPU time |

Phases 1–2 change no model architectures. A3 and C4 are the candidates for something new rather
than a replication or a fix.

## 5. Not verified

- That `solar_nips` maps one-to-one to the plants in `al-pv-2006.zip`, and that UCI 15-minute
  Electricity is the source of `electricity_nips`.
- The full texts of CoReFlow, Tyche, the context-saturation paper, BUIS, Panagiotelis et al. and
  the latent-recalibration paper (abstracts only).
- Whether TempoPFN's weights are public, and which power rails Zeus reads on Apple silicon.
- Whether Chronos-2's training data includes Traffic or Taxi.
- Laptop training times, which are estimates.
