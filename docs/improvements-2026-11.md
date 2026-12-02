# How to improve V2: a literature review, Nov 2026

This is a desk review, done 30 Nov 2026, of what the literature says would make the V2 results
better and more credible. No new experiments were run for it. It builds on
[results-2026-11.md](results-2026-11.md) and the plan in [research-plan.md](research-plan.md).

Claims marked *(unverified)* come from an abstract, a search snippet or a secondary source. The
rest were checked against the paper or page itself. Numbers are CRPS-sum unless stated, and
lower is better.

## Summary

1. **The Chronos-2 numbers are in-domain, not zero-shot.** Chronos-2's own paper lists
   Electricity (370 series) and NREL Solar in its training corpus. Relabel them, and build a
   2026 test set no foundation model has seen before comparing trained models with foundation
   models (§3).
2. **The evaluation misses what the best models are good at.** The energy and variogram scores
   are computed per time step over the N series, so dependence *across time* is never scored.
   That is exactly what the whole-horizon models model. Fix the metrics and the statistics
   first, so that later wins can be trusted (§2).
3. **Solar is already in the published range; Electricity is not.** The energy-score head's
   0.277 sits between TimeGrad (0.287) and the best published numbers (about 0.24). On
   Electricity, 0.031 is well behind the 0.017–0.021 that most papers report (§1).
4. **The cheapest likely gains are scaling and seed pooling.** A paper with nearly the same
   energy-score Transformer as `tmaf_es` reports 0.0216 on Electricity, against our 0.0375.
   The main difference is that it scales each series by its training-history statistics, not
   a 24-step mean. Pooling the seeds into one forecast also removes the bad-seed tail (§4).
   Both need new runs. Runs up to 1 Dec 2026 kept neither checkpoints nor forecast samples;
   `train.py` saves both from 1 Dec (§7, item 2).
5. **E4 can start without training anything.** Coupling frozen foundation-model marginals
   across series *and* time (Schaake shuffle, or a Kronecker copula) is a few hours of work and
   has published gains (§5).

## 1. Where V2 stands against the literature

| Method | Solar | Electricity | Source | Notes |
|---|---|---|---|---|
| GP-Copula | 0.337 ± 0.024 | 0.0245 ± 0.002 | TimeGrad, Table 2 | |
| Transformer-MAF | 0.301 ± 0.014 | 0.0207 ± 0.000 | [2002.06103](https://arxiv.org/abs/2002.06103), Table 1 | 20 runs, ≤40 epochs |
| TimeGrad | 0.287 ± 0.02 | 0.0206 ± 0.001 | [2101.12072](https://arxiv.org/abs/2101.12072), Table 2 | 10 runs, early stopping on validation |
| ScoreGrad (sub-VP) | 0.256 ± 0.015 | 0.0194 | [2106.10121](https://arxiv.org/abs/2106.10121), Table III | |
| CSDI | 0.298 ± 0.004 | 0.017 ± 0.000 | [2107.03502](https://arxiv.org/abs/2107.03502), Table 5 | context 168, 3 runs |
| MG-TSD | 0.308 ± 0.010 | 0.0149 ± 0.0017 | [2403.05751](https://arxiv.org/abs/2403.05751), Table 1 | its re-run of TimeGrad: 0.334 / 0.0232 |
| TSFlow, multivariate | 0.279 | 0.0176 | [2410.03024](https://arxiv.org/abs/2410.03024), Table 14 | no error bars; split protocol not checked |
| Enformer (energy-score Transformer) | 0.242 ± 0.003 | 0.0216 ± 0.0001 | [2603.11909](https://arxiv.org/abs/2603.11909), Table 3 | baselines copied from MG-TSD |
| TimePre, and its re-run of TimeGrad | 0.398 / 0.373 | 0.0315 / 0.0456 | [2511.18539](https://arxiv.org/abs/2511.18539), Table 2 | own re-runs, 5 seeds |
| **V2, energy-score head** (10 seeds) | **0.277** | 0.0375 | results §4.4 | every seed counted |
| **V2, whole-horizon FM, asinh** (10 seeds) | 0.378 | **0.0311** | results §4.4 | every seed counted |

Not comparable, so left out of the table: TACTiS-2 (0.240 / 0.020) uses solar-10min and
backtesting with retraining [(2310.01327)](https://arxiv.org/abs/2310.01327). TimeDiT's 0.005 on
Electricity [(2409.02322)](https://arxiv.org/abs/2409.02322) is implausible.

How to read this:
- **Re-implementations land 15–100% above the original numbers.** MG-TSD and TimePre both found
  this when re-running TimeGrad. V2 counts every seed and selects nothing, which is stricter
  than most rows above.
- **Most published rows used validation-based early stopping.** TimeGrad, CSDI and Pacchiardi
  et al. all did; V2 trains for a fixed number of epochs and evaluates the last checkpoint.
- **Realistic targets** for a careful trained model are about 0.24–0.29 on Solar and
  0.017–0.021 on Electricity.

## 2. Make the evaluation trustworthy first

### 2.1 Metrics

- **Score dependence across time.** `fflows.metrics.energy_score` and `variogram_score` loop
  over time steps and score the N-vector at each one. Temporal dependence is never scored, so
  the whole-horizon models' main strength goes unmeasured. Add:
  - an energy score over the whole H × N path;
  - a per-series temporal variogram score over the 24 × 24 step pairs.

  The Kronecker-copula paper in §5 and PathFM's benchmark both score whole paths.
- **Use the unbiased energy-score estimator.** The second term averages over all S × S sample
  pairs, including the S zero-distance pairs i = j. Divide by S(S − 1) instead of S².
- **Check the variogram score's sensitivity.** Add p = 1 next to p = 0.5, and down-weight pairs
  of exact zeros on Solar, which inflate the equal-weight score at night.
  - Evidence for the variogram score: with p = 0.5 it beat the energy score in Alexander et al.
    [(2101.12693)](https://arxiv.org/abs/2101.12693).
  - Evidence against: it is only proper, not strictly proper, and cannot see a common bias
    shift across all series.
- **Add calibration:** PIT histograms and interval coverage, for the marginals and for the sums.
- **Label what each score can and cannot see.** CRPS-sum only scores the sum across series, and
  can rank pure random noise above state-of-the-art models
  ([Koochali et al. 2022](https://arxiv.org/abs/2201.08671)). The energy score has weak power to
  detect correlation errors, which gets worse with dimension
  ([Pinson & Tastu 2013](https://core.ac.uk/download/13805333.pdf) *(unverified, secondary
  sources)*; [Marcotte et al., ICML 2023](https://arxiv.org/abs/2304.09836)). Ziel & Berk find
  it works better when paired with Diebold–Mariano tests
  [(1910.07325)](https://arxiv.org/abs/1910.07325). Pic et al. recommend a suite of
  interpretable aggregated scores
  [(ASCMO 2025)](https://ascmo.copernicus.org/articles/11/23/2025/).

### 2.2 Statistics

- **Keep per-window scores, and pair comparisons by window.** Today's CIs resample seeds only,
  so they cover training noise but treat the 7 test windows as fixed.
  - Store scores per (seed, window, step, series). For CRPS-sum, keep numerator and denominator
    per window, because it is a ratio.
  - Use a two-way paired bootstrap: resample windows once and share them across models, and
    resample seeds independently within each model. Also report how many of the 7 windows A
    wins.
- **Declare the primary comparisons in advance and apply Holm.** About 13 tests were run across
  results §4.3–4.4 with no correction. Approximating p ≈ 2 × (1 − P(A better)) from those
  tables:
  - The energy-score head against MAF + jitter and against Transformer + FM, and both variogram
    wins, have p < 0.001 and survive.
  - The energy-score head against SSD + FM (P = 0.997, p ≈ 0.006) is borderline.
  - **Update, 1 Dec 2026:** the exact permutation tests are less favourable than this
    bootstrap approximation (results §4.5). Against Transformer + FM, p = 0.009 (Holm 0.08), so
    it does *not* survive. Against SSD + FM, p = 0.023 (Holm 0.18). The win over MAF + jitter
    and all three variogram wins survive.
- **Use exact permutation tests on seed means** (C(20, 10) = 184,756 splits) instead of
  percentile bootstraps, which under-cover at n = 10. For heavy-tailed Solar seeds, also report
  the interquartile mean, as recommended by
  [Agarwal et al., NeurIPS 2021](https://arxiv.org/abs/2108.13264).
- **Test ties as ties.** For "whole-horizon FM ties MAF + jitter on Electricity" (Δ = +0.0007),
  run an equivalence test (TOST) with a stated margin instead of reporting "not significant".
- **Know the power.** At α = 0.05 and 80% power, 10 seeds per model detect a difference of
  about 1.25 seed standard deviations:
  - Solar (seed sd ≈ 0.05): about 0.06. Detecting 0.03 needs about 44 seeds per model.
  - Electricity (seed sd ≈ 0.002–0.008, depending on the model): about 0.003–0.01. The
    0.0007 gap above would need well over 100 seeds.

  Below that size, report "equivalent" or "unresolved". Varying more sources of noise (data
  split, initialisation, hyperparameters) gives better estimates than adding seeds alone
  ([Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098)).
- **Seven windows cannot carry a claim about generalisation.** A sign or Wilcoxon test on n = 7
  cannot go below p ≈ 0.016, so it can never pass a Holm threshold over 10 tests. Add an
  extended backtest: an earlier training cutoff with 28 or more rolling windows, analysed with a
  model confidence set (`arch.bootstrap.MCS`). Keep the 7-window protocol only for comparison
  with the papers. Marcotte et al. find more evaluation windows always raise power.

### 2.3 Reporting

- Give the hyperparameter-tuning budget of each model, and keep it equal across models.
- Select checkpoints and models on validation windows only, never on test.
- Keep reporting every run, including failures. V1's "best 20 of 30" is the selection bias to
  avoid.
- Report parameter counts, compute and the device of each run.

See Hewamalage, Ackermann & Bergmeir on common pitfalls in forecast evaluation
[(2203.10716)](https://arxiv.org/abs/2203.10716) *(abstract only)*.

## 3. Pretraining contamination

### 3.1 What each foundation model has seen

| Model | Electricity / Solar in pretraining? | Source |
|---|---|---|
| Chronos-2 | **Yes, both, by its own account.** Its corpus lists Electricity (370 series at 15 min, 1 h, 1 d, 1 w) and Solar (5,166 NREL series). Only GIFT-Eval *test* portions are excluded | [2510.15821](https://arxiv.org/html/2510.15821), Table 6 |
| TiRex | Probably: GiftEvalPretrain plus the Chronos datasets | [model card](https://huggingface.co/NX-AI/TiRex) |
| TiRex-2 | Probably: Chronos datasets plus LOTSA. A `fevbench` variant excludes fev-bench data | [model card](https://huggingface.co/NX-AI/TiRex-2) |
| Toto-1.0 | Probably: GiftEvalPretrain, the Chronos datasets and Datadog data | [model card](https://huggingface.co/Datadog/Toto-Open-Base-1.0) |
| Sundial | Probably: UTSD, LOTSA and the Chronos datasets | [model card](https://huggingface.co/thuml/sundial-base-128m) |
| Moirai-2 | Probably: GIFT-Eval Pretrain *and* Train subsets | [model card](https://huggingface.co/Salesforce/moirai-2.0-R-small) |
| TimesFM-3 | Likely the cleanest: GiftEvalPretrain minus fev-bench overlap, Wikipedia pageviews, Google Trends, synthetic data | [model card](https://huggingface.co/google/timesfm-3.0-pytorch) |
| Timestral | Unknown: stage 2 uses unnamed real data, with no decontamination statement | [2610.37585](https://arxiv.org/html/2610.37585v1) |

An earlier audit found Electricity in the pretraining data of every time-series foundation
model it tested [(2510.13654)](https://arxiv.org/abs/2510.13654).

Still open *(unverified)*: whether the 137 `solar_nips` plants are among Chronos-2's 5,166 (very
likely), and whether the `electricity_nips` test windows fall inside GIFT-Eval's excluded last
10%.

**Consequence:** the 0.264 / 0.0150 should be reported as "in-domain", not "zero-shot", in
the README and results. They still show what a pretrained model can do, but they are not a fair
comparison with models trained only on the training split.

### 3.2 How the benchmarks handle it

- **GIFT-Eval:** models self-declare a test-data-leakage flag
  [(2611.31619)](https://arxiv.org/html/2611.31619).
- **fev-bench:** leaked tasks are replaced by a reference model's score, and each model shows a
  leakage percentage [(2509.26468, §4.4)](https://arxiv.org/html/2509.26468).
- **TIME (ICML 2026):** uses only data newer than the models
  [(2602.12147)](https://arxiv.org/abs/2602.12147).
- **Familiarity survives a later test window.** Models still do better on domains they saw in
  pretraining, even on newer data [(2609.10357)](https://arxiv.org/abs/2609.10357). A fresh test
  window removes direct overlap, not that advantage.

### 3.3 A contamination-free test set

Use only data after the newest model's release (Timestral, Oct 2026), so in practice 2026 data:
- **Solar:** [Sheffield Solar PV_Live](https://www.solar.sheffield.ac.uk/pvlive/) has regional
  UK PV generation every 30 minutes from 2013 to now, CC BY 4.0, via an API. Take about 137
  regions and aggregate to hourly to match the shape of `solar_nips`.
- **Electricity:** hourly load per bidding zone from
  [ENTSO-E Transparency](https://transparency.entsoe.eu/), or hourly demand for about 65 US
  balancing authorities from [EIA-930](https://www.eia.gov/electricity/gridmonitor/)
  *(details unverified)*.

Train the V2 models on the same data, so that both kinds of model face the same held-out period.

## 4. Improving the trained models

Ranked by expected gain against effort on a laptop.

1. **Pool seeds, and stop on validation.** Very low effort now that runs save their samples
   (from 1 Dec 2026; earlier runs must be re-run).
   - Draw 10 samples from each of the 10 seeds and score them as one 100-sample forecast. CRPS
     and the energy score are convex in the forecast distribution, so the mixture scores no
     worse than the average seed. That is a mathematical property, not an empirical claim.
   - This cuts the bad-seed tail (single Solar runs span 0.26–0.62). Report it as its own row,
     because published numbers are single models averaged over runs.
   - For new runs, choose the epoch on a held-out window before the test period, as TimeGrad,
     CSDI and Pacchiardi et al. do.
2. **Scale each series by its training history, not the last 24 steps.** Low effort.
   - Enformer [(2603.11909)](https://arxiv.org/abs/2603.11909) is close to `tmaf_es`: an
     energy-score Transformer with context 24, horizon 24 and lags 1, 24, 168. It standardises
     each series by its training mean and std, and reports 0.0216 on Electricity, against our
     0.0375.
   - TSFlow also scales by the training-history mean. The 24-step `MeanScaler` is also what
     lets single Electricity series reach about 830× their context scale (results §1).
   - Keep asinh on top. RevIN has the same short-window problem at context 24. A trimmed-mean
     normaliser did best in TimePre's comparison
     [(2511.18539)](https://arxiv.org/abs/2511.18539).
3. **Combine scoring rules in the training loss.** Low effort.
   - Train on energy + variogram, plus a CRPS term on the across-series sum. A sum of a strictly
     proper and a proper score is still strictly proper
     ([Pacchiardi et al., Lemma 4](https://arxiv.org/abs/2112.08217)), and the sum term is a
     proper "aggregate-then-score" rule ([Pic et al. 2024](https://arxiv.org/abs/2407.00650))
     that targets the headline metric directly.
   - This addresses the energy-score head's weak dependence on Electricity (variogram 0.497,
     against 0.100–0.142 for the other models).
   - 2–5 draws per target are enough (Pacchiardi et al., App. F.3.2; Enformer). Dropping from 8
     to 4 frees compute for longer training.
4. **Treat Solar's night zeros as known structure.** Low to medium effort.
   - Add solar-elevation and clear-sky features. The plants are in Alabama and the data is
     from 2006 ([LSTNet data](https://github.com/laiguokun/multivariate-time-series-data)).
   - Force zero output when the sun is down, and censor the generator output at zero.
   - Rasul et al.'s paper says only Taxi and Wikipedia were dequantised (2002.06103, §5). Their
     code's Solar example does set `dequantize=True`, which adds Uniform[0, 1) noise to the raw
     targets, so V2's need for jitter matches their code, not their paper
     ([replication-gap §2](replication-gap-2026-12.md#2-pytorch-ts-against-this-repo)).
   - No deep multivariate paper with a hurdle head on `solar_nips` was found, so this is a
     reasoned design choice rather than an established result.
5. **Strengthen the whole-horizon flow-matching model.** Medium effort.
   - Start the flow from a data-dependent prior, e.g. the lag-24 path plus GP noise, as TSFlow
     does.
   - Attend over time as well as across series (TSFlow's multivariate version adds a CSDI-style
     Transformer across series and reaches 0.279 / 0.0176).
   - Use EMA weights (0.9999) and train longer; TSFlow uses 400 epochs and 32 Euler steps.
   - Per-step flow matching is weak on Solar in the literature too: 0.419, and 0.359 for a
     stochastic interpolant from the last value
     [(2409.11684, Table 2)](https://arxiv.org/abs/2409.11684). This matches V2's 0.33–0.36.
6. **Later: distil flow matching to 1–2 steps, then fine-tune on a scoring rule.** Medium to
   high effort. PathFM does this to optimise a calibration loss directly
   [(2610.22358)](https://arxiv.org/abs/2610.22358) *(abstract only)*, and distributional
   diffusion trains with a scoring rule to sample in fewer steps
   [(2502.02483)](https://arxiv.org/abs/2502.02483) *(abstract only)*.

## 5. Foundation models and the E4 hybrid

### 5.1 E4 designs, cheapest first

1. **Training-free coupling across series and time (hours).**
   [2609.25980](https://arxiv.org/html/2609.25980) couples frozen Chronos-2, TimesFM-3 and
   TiRex-2 marginals with a Schaake shuffle, or with a channel × time Kronecker Gaussian copula
   on rank-transformed history. Against independent sampling, the variogram score across the
   horizon improved by about 22% and across series by about 5%, on fev-bench tasks rather than
   Solar or Electricity. In `fflows.copula` this means adding the Schaake shuffle and a time
   dimension.
2. **A head conditioned on foundation-model embeddings (2–4 days, MPS).**
   `Chronos2Pipeline.embed()` returns per-series embeddings plus location and scale
   ([source](https://raw.githubusercontent.com/amazon-science/chronos-forecasting/main/src/chronos/chronos2/pipeline.py)).
   Feed those and the 21 quantiles into the existing flow-matching or energy-score head and train
   only the head. No paper doing exactly this was found, so it may be new.
3. **A TACTiS-2-style learned copula (about a week).** Keep Chronos-2's quantile CDF as the
   marginals, and train only an attentional copula on PIT values from backtests
   ([2310.01327](https://arxiv.org/abs/2310.01327),
   [code](https://github.com/ServiceNow/TACTiS)). One paper argues it is not guaranteed to
   marginalise consistently [(2605.23632)](https://arxiv.org/pdf/2605.23632).
4. **Fine-tuning Chronos-2.** It is supported, fully or with LoRA:
   `fit(finetune_mode="full" | "lora", ...)`. It only improves the marginals, and gains on
   contaminated data mean little. MPS support is *(unverified)*.

### 5.2 Which foundation models to add

| Model | Size | Licence | Multivariate | Output | CPU |
|---|---|---|---|---|---|
| Chronos-2 (in repo) | 120M | Apache-2.0 | yes (group) | 21 quantiles | yes |
| Timestral 5M–209M | 5–209M | modified MIT | yes | 21 quantiles | yes, 17–113 ms |
| TiRex-2 (+ fev-bench variant) | 38M / 44M | Apache-2.0 | yes | 9 quantiles | yes |
| TimesFM-3 | 330M | **non-commercial weights** | yes | 9 quantiles (0.1–0.9) | not stated |
| Toto-1.0 | 151M | Apache-2.0 | yes | samples | examples use CUDA |
| Sundial | 128M | Apache-2.0 | not stated | samples | yes |
| Moirai-2 small | 11M | CC-BY-NC | not stated | quantiles | – |

- **Order to add them:** Timestral-28M (cheap, 21 quantiles), then TiRex-2-fevbench, then
  TimesFM-3 (research use only).
- **Tails:** models with 9 quantiles need extrapolated tails before a copula can use them.
- **Standing:** self-reported, Timestral-209M claims first place on all six GIFT-Eval, TIME and
  fev-bench metrics. In an independent Nov 2026 analysis
  [(2611.31619)](https://arxiv.org/html/2611.31619) it ranks 11th on GIFT-Eval, 3rd on TIME
  and 4th on fev-bench, and cannot be separated from its neighbours. TimesFM-3 is in the
  leading tier there.

## 6. Efficiency (E1)

- **The Mac memory tables are still valid, but should be labelled precisely.** In PyTorch 2.15,
  MPS `scaled_dot_product_attention` has no fused backward, so the L × L matrix is materialised
  ([pytorch#179294](https://github.com/pytorch/pytorch/issues/179294)). A PR exposing the Metal
  kernels as a memory-efficient backend was closed unmerged
  ([pytorch#202957](https://github.com/pytorch/pytorch/pull/202957)). Call the Mac baseline
  "math SDPA on MPS" rather than "Transformer"; it then works as a naive-attention baseline next
  to FlashAttention on CUDA.
- **Kernel libraries for the CUDA run:**
  - [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) is active and
    covers Gated DeltaNet, GLA, Mamba-2 and Mamba-3. Running all of them through fla reduces
    implementation differences.
  - [mamba-ssm](https://github.com/state-spaces/mamba) needs `MAMBA_KEEP_CUDA_BUILD=TRUE` to get
    prebuilt CUDA wheels. Its `ssd_minimal.py` is the pure-PyTorch reference that V2's SSD
    matches; keep mamba-ssm as a cross-check.
  - [mlstm_kernels](https://github.com/NX-AI/mlstm_kernels) and
    [xlstm](https://github.com/NX-AI/xlstm) have Triton kernels plus native PyTorch backends,
    which their README recommends on Apple Metal. That makes xLSTM possible to wire up and test
    on the Mac first.
- **A fair CUDA protocol:**
  - The same dtype (bf16), width, depth and parameter count, and `torch.compile` for all models
    or none.
  - Pin the attention backend with `torch.nn.attention.sdpa_kernel` and check which one ran.
  - Warm up first, so Triton autotuning is excluded.
  - Memory via `reset_peak_memory_stats` and `max_memory_allocated`, with weights and optimiser
    state reported separately.
  - Time via CUDA events, median of at least 20 runs. Energy via NVML counters, e.g.
    [Zeus](https://ml.energy/zeus/).
  - Report forward, training step and autoregressive sampling separately, and sweep context from
    48 to 6k or more, since chunked kernels lose at short context.
  - Record GPU, driver, CUDA and library versions.
- **Gap in the literature:** no controlled 2025–26 benchmark of these backbones for
  *probabilistic multivariate* forecasting with efficiency measured was found. The closest is
  an xLSTM vs Mamba-2 vs Gated DeltaNet comparison in foundation-model pretraining
  [(2606.12364)](https://arxiv.org/abs/2606.12364). The CUDA rerun would fill that gap.

## 7. Suggested order of work

| # | What | Effort | Needs new training runs? |
|---|---|---|---|
| 1 | Relabel Chronos-2 as in-domain in the README and results | an hour | no |
| 2 | ~~Save forecast samples and per-window scores in `train.py`, and checkpoints~~ **done 1 Dec** | hours | no |
| 3 | ~~Path-level energy score, temporal variogram, unbiased estimator, calibration~~ **done 1 Dec** (metrics version 2; the 10-seed models re-run, results §4.6) | a day | yes: the samples behind today's numbers were not kept |
| 4 | ~~Paired bootstrap over windows, Holm, permutation tests, TOST~~ **done 1 Dec** (`scripts/compare.py`, results §4.5–4.6); extended backtest still open | a day | Holm and permutation tests work on today's seed-level results; the rest needs item 2 |
| 5 | ~~Seed-pooled forecasts for the 10-seed models~~ **done 1 Dec** (`scripts/pool_seeds.py`, results §4.6.3: −13 to −24% CRPS-sum) | hours | yes, unless runs saved samples |
| 6 | Schaake shuffle and time-dimension coupling for Chronos-2 | hours | no: inference only |
| 7 | Training-history scaling, combined scoring-rule loss, validation early stopping | days | yes |
| 8 | Solar night handling: features, forced zeros, censoring. **Forced zeros done 1 Dec** (zero gate, results §4.7: −0.3 to −3.6% CRPS-sum); night-free training loss open | days | yes |
| 9 | 2026 contamination-free test set (PV_Live + ENTSO-E) | 1–2 days | yes, to compare fairly |
| 10 | Timestral-28M and TiRex-2-fevbench adapters | a day each | no: inference only |
| 11 | E4 embedding-conditioned head | 2–4 days | yes |
| 12 | CUDA efficiency rerun with the protocol in §6 | GPU time | yes |

Items 1–6 change no models, only how results are measured and reported. Items 3 and 5 still
mean re-running the existing configurations, because today's runs kept only aggregate metrics.
That is also a good moment to apply item 7 and compare old and new settings side by side.

## 8. Not verified

- The full text of Pinson & Tastu (2013), of Scheuerer & Hamill on the variogram score, and of
  PathFM and distributional diffusion; they are cited from secondary sources or abstracts.
- Per-series overlap between `solar_nips` and Chronos-2's Solar data, and between the
  `electricity_nips` test windows and GIFT-Eval's excluded portion.
- Whether the Chronos-2-Synth weights (trained on synthetic data only) are public, and
  whether Chronos-2's `fit()` works on MPS.
- Live leaderboard numbers; the GIFT-Eval and fev-bench pages did not render in the fetch tool,
  so standings come from papers.
- The details of the ENTSO-E and EIA-930 data.
- TSFlow's exact train/test split protocol.
