# Next experiments without new training: a review, Dec 2026

This is a desk review, done 1–2 Dec 2026, after the metrics-v2 rerun, the zero gate and the
interim E4 results ([results §4.5–4.8](results-2026-11.md#45-multiplicity-corrected-tests-1-dec-2026)).
**No models can be trained for a while**, so this review sorts the next experiments by what
they need:
- **Tier 0:** only the forecast samples that runs already saved.
- **Tier 1:** inference with the saved checkpoints or with frozen foundation models.
- **Tier 2:** new training. These wait.

It builds on [improvements-2026-11.md](improvements-2026-11.md) and
[experiment-ideas-2026-11.md](experiment-ideas-2026-11.md) and does not repeat them, except to
point out which of their items need no training. No experiments were run for it.

Claims marked *(abstract)* were checked only against an abstract, and *(unverified)* ones only
against a snippet, a secondary source or our own inference. Numbers from Enformer, DV-Flow and
MG-TSD were checked against the papers' own tables.

Contents: [What exists](#what-exists-to-work-with) · [Summary](#summary) ·
[Tier 0](#tier-0-saved-samples-only) · [Tier 1](#tier-1-inference-only) ·
[Tier 2](#tier-2-when-training-is-possible-again) · [Published numbers](#published-numbers-to-compare-against)
· [Order](#suggested-order) · [Not verified](#not-verified)

## What exists to work with

- **100 trained checkpoints** (`runs/rerun10`): the ten 10-seed models of results §4.6, each
  with `model.pt`, `forecasts.npz` (100 samples per test window) and per-window scores. `runs/`
  is git-ignored, so these live only on the machine that trained them.
- **E4 runs** (`runs/e4`) and Chronos-2 samples (`runs/chronos2`, 10 copula seeds per coupling).
  The E4 Electricity runs were 9 of 20 done at the last commit.
- **Cached Chronos-2 quantiles** for every 3rd training origin and the test windows
  (`data/chronos2/<dataset>_c2048.npz`).
- **Scoring tools** that work from saved files: `scripts/rescore.py`, `scripts/pool_seeds.py`,
  `scripts/compare.py`.

One gap: `results/e3v2_*.json` don't record the Chronos-2 context length. The README commands
use `--context 2048`, but the script default is 512. Each result file should record its
settings, like the training runs do.

## Summary

The most useful experiments that need no training, in suggested order:

1. **Score the existing checkpoints on many more test windows (I1).**
   - The original sources continue after the nips test week. UCI Electricity runs to the end of
     2014 and NREL Solar to the end of 2006. That gives about **114 new daily windows for
     Electricity and 65 for Solar**, against 7 today, on data none of the models was trained on.
   - It is inference only. It attacks the main weakness of every result so far: 7 windows,
     intervals that widen 2–3× when the windows are resampled, and a minimum detectable
     difference of 0.07–0.12 CRPS-sum on Solar.
   - The Electricity series must first be matched exactly to their UCI columns.
2. **Explain the pooling gain exactly, then combine better (S1–S2).**
   - Pooling seeds improves the energy score by exactly a quarter of the energy distance between
     seeds, averaged over all pairs (a seed paired with itself counts as zero). That makes "why does pooling help so much" a quantity read
     directly from the saved samples.
   - The literature predicts that the linear pool suits the over-confident models, and
     quantile averaging suits the over-dispersed energy-score head on Electricity. That is
     testable in hours.
3. **Isolate how much dependence the trained models learned (S3).**
   - Reorder Chronos-2's marginal samples by the ranks of a trained model's joint samples. The
     marginals are then exactly Chronos-2's, so any change in CRPS-sum, energy or variogram score
     comes from dependence alone.
   - This answers E4's real question, whether our models add anything Chronos-2 lacks, without
     training.
4. **Tune Chronos-2's inference (I3) and add an uncontaminated foundation model (I4).**
   - Chronos-2 was trained at context 2048, then 8192; we use 2048. Calendar covariates and
     Chronos-2-small are untried.
   - Toto-2.0's base checkpoints and Moirai-1.x were pretrained without Electricity and Solar.
     They would give the first fair zero-shot reference.
5. **Score what CRPS-sum misses (S4).** Report day-only and threshold-weighted scores for Solar,
   and multivariate rank histograms for the sum. Also run a "decorrelated" control that
   shuffles samples across time steps. It shows how much of each score comes from learned
   dependence.

When training is possible again, the first experiment should be **night-free training for
Solar** (T1). It has never been tested as a controlled ablation in multivariate probabilistic
forecasting, and it is the one open question that the zero gate cannot answer.

## Tier 0: saved samples only

All of these run on `forecasts.npz` files that already exist. Each takes hours, not days.

### S1. Decompose the pooling gain

Seed pooling improved every model by 13–24% CRPS-sum (results §4.6.3), more than any gap between
models. Why is now a computable quantity:
- For a linear pool of members F_i with weights w_i, the energy score satisfies
  ES(pool, y) = Σ_i w_i ES(F_i, y) − ¼ Σ_ij w_i w_j D(F_i, F_j). Here D is the energy distance
  between two members.
  - This follows directly from the definition of the energy score (checked here). The same holds
    for the exact CRPS.
  - Krüger studies the linear pool under kernel scores in general
    ([2412.09430](https://arxiv.org/abs/2412.09430), *(abstract)*).
- The gain does not depend on the observation. It is exactly the between-seed disagreement, and
  never negative. What matters is whether that spread lands where the models are
  over-confident. The coverage results (67–80% for the sum at 90%) suggest it does.
- **Experiment:** compute D between seeds per model, dataset and window, and check that it
  reproduces the measured energy-score gain. Then plot the gain against the number of pooled
  seeds (1, 2, 5, 10).
  - GluonTS CRPS-sum is a quantile loss on 19 levels, so for it the identity is only
    approximate. Report both.
  - The curve shows whether more seeds would still help. Schulz et al. found gains marginal
    beyond about 20 members.

### S2. Linear pool against quantile averaging

[Schulz, Köhler & Lerch](https://arxiv.org/abs/2204.02291) (12 datasets,
[code](https://github.com/benediktschulz/ADDE)) compare ways to combine deep-ensemble members:
- The linear pool widens the forecast. It calibrates under-dispersed members but makes
  over-dispersed ones worse.
- Vincentization (averaging quantile functions) wins when members are already calibrated or
  over-dispersed.
- Vincentization with an intercept and a spread weight fitted on validation data corrects
  systematic errors.

That maps onto our results: most models are over-confident about the sum, but the energy-score
head is over-dispersed on Electricity (97% coverage at 90%, hump-shaped PIT).

**Experiment:**
- For each model, combine the 10 seeds both ways. For Vincentization, sort-average each
  (series, step) across seeds, then restore dependence by ensemble copula coupling: reorder by
  one seed's ranks, or by the pooled ranks.
- Compare CRPS-sum, energy, variogram and coverage.
- Prediction: the linear pool wins for MAF and flow matching, and Vincentization for the
  energy-score head on Electricity.
- Caveat: with 100 samples per seed, the quantiles per seed are noisy. Use all 100 samples from
  each seed, not 10.
- The fitted version (intercept and spread) needs validation forecasts, so it belongs in I2.

### S3. Chronos-2 marginals with a learned dependence template

Feeding Chronos-2's quantiles into the whole-horizon model helped it (−14% on Solar) but did not
reproduce Chronos-2 (results §4.8). The open question is whether the trained models learned
any *dependence* that Chronos-2's copulas lack. That can be separated from the marginals
without training:
- Take Chronos-2's samples for a window, and a trained model's joint samples for the same
  window.
- At each (series, step), reorder Chronos-2's samples to follow the trained model's ranks.
  Collectively this is the Schaake shuffle or ensemble copula coupling, with a model as the
  template instead of history.
- The marginals are exactly Chronos-2's, so the marginal CRPS is unchanged. Any change in
  CRPS-sum, energy, path energy or variogram score is due to dependence alone.
- Compare templates: the Gaussian and residual copulas, a historical Schaake shuffle, and each
  trained model (energy-score head, whole-horizon FM, MAF + jitter, E4).
- If a trained template beats the residual copula, the trained models carry dependence worth
  keeping. That is the case for the E4 designs that keep Chronos-2's marginals by
  construction (T3).

Related work:
- **Score-optimised copula coupling.** It reorders calibrated samples by an optimised dependence
  template: −1 to −2% energy score and −5.5 to −8% variogram score on weather data
  ([2610.24591](https://arxiv.org/abs/2610.24591), *(abstract)*, no code).
- **Gaussian copulas on multi-step foundation-model marginals**
  ([2510.02224](https://arxiv.org/abs/2510.02224), *(abstract)*).
- No paper was found that couples frozen Chronos-2 marginals with a learned template and reports
  Solar or Electricity numbers.

A second, cheap combination:
- Vincentize Chronos-2's and the energy-score head's marginals, with a per-step weight, then
  couple them with Chronos-2's ranks.
- On Solar, where the two are close (0.265 against 0.277), a small gain is plausible. On
  Electricity, where the trained models are about twice as bad, probably none.
- Quantile-aligned combination of foundation models gave −9.8% CRPS on GIFT-Eval
  ([QUAL, 2610.41100](https://arxiv.org/abs/2610.41100), [code](https://github.com/junhyeokkang/QUAL)).
  That was for marginals only.

### S4. Diagnostics and extra scores

Each of these takes hours on the saved samples:
- **Decorrelated control.** Shuffle sample indices independently at each horizon step. This
  keeps every per-step marginal but destroys temporal dependence. The gap in path energy and
  temporal variogram between the shuffled and original samples measures what each model's
  temporal coupling is worth.
  - A 2026 study of zero-inflated data introduced this control
    ([2608.09692](https://arxiv.org/abs/2608.09692)). There, the learned temporal coupling helped
    only 1.3× on a solar set.
  - Do the same across series (shuffle per series) to measure cross-series coupling.
- **Multivariate rank histograms with pre-rank functions** (Allen, Ziegel & Ginsbourger,
  [2307.05846](https://arxiv.org/abs/2307.05846)). Use the sum, the variance across series, and a
  dependence pre-rank. They separate "too little spread overall" from "too weak correlation",
  which the coverage numbers mix together.
- **Day-only and threshold-weighted scores for Solar.** CRPS-sum partly rewards night noise that
  cancels in the sum (results §4.6.5).
  - Score with the zero gate's night mask removed from the evaluation.
  - Add threshold-weighted CRPS and energy scores with the chaining function v(x) = max(x, ε)
    (Allen et al., [2202.12732](https://arxiv.org/abs/2202.12732),
    [2209.04872](https://arxiv.org/abs/2209.04872)). These are proper and available in the
    Python `scoringrules` package.
- **Zero rate of the test windows.** In 2608.09692, the rolling test windows of one dataset had
  5% zeros against 47% overall. Report ours: the gate says about 54% of Solar test cells, but
  the training rate is not written down.
- **Sample count.** Marcotte et al. ([2304.09836](https://arxiv.org/abs/2304.09836)) show that the
  energy and variogram scores lose power at high dimension and low sample counts. Re-score the
  energy score with 50 and 100 samples to see how stable the rankings are. Drawing 500 samples
  instead needs inference (I1).

Items in [experiment-ideas](experiment-ideas-2026-11.md) that also need only saved samples:
- B2, decision-cost scoring;
- B5, path summaries (daily peak, ramp, daily total).

## Tier 1: inference only

### I1. Many more test windows from the original sources

**The idea.** Score the existing checkpoints, trained on the nips training split, on windows
after the nips test week, built from the original data. Nothing is retrained, and none of these
windows were seen in training.

**What the data allows**, from the GluonTS source and a printout in a GluonTS discussion:

| | nips test windows forecast | Source ends | New daily windows (00:00 origins) |
|---|---|---|---|
| Electricity | 2014-09-01 01:00 to 2014-09-08 00:00 ([discussion #3216](https://github.com/awslabs/gluonts/discussions/3216)) | 2014-12-31 ([UCI LD2011_2014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)) | about 114 |
| Solar | 2006-10-20 01:00 to 2006-10-27 00:00 *(inferred, below)* | 2006-12-31 23:50 ([NREL AL data](https://www.nlr.gov/grid/solar-power-data.html)) | about 65 |

- Both nips sets come as prebuilt files from Salinas et al. 2019 (GP-Copula,
  [1910.03002](https://arxiv.org/abs/1910.03002)), whose training lengths are 7009 (Solar) and
  5790 (Electricity). GluonTS only unpacks them
  ([_gp_copula_2019.py](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/dataset/repository/_gp_copula_2019.py)).
  The processing scripts were never published
  ([issue #830](https://github.com/awslabs/gluonts/issues/830)).
- **Solar dates are inferred.** They come from GluonTS's own LSTNet loader: it sums `solar_AL.txt`
  (10-min) to hourly and ends training at index 0.8 × 8760, which gives exactly 7009 hours
  ([_lstnet.py](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/dataset/repository/_lstnet.py)).
  Confirm by printing `ds.train`'s start and length from the local GluonTS cache, and by
  checking that the hourly sums of `solar_AL.txt` reproduce all 7009 training values.
- **Electricity needs reverse engineering.** LSTNet's `electricity.txt` has 321 clients from
  2012–2014, a different derivation, so `electricity_nips` must be rebuilt from UCI (370
  clients, 15-min, kW).
  - A GluonTS maintainer says its aggregation differs from DeepAR's. One user who aggregated UCI
    to hourly could not reproduce the nips values (issue #830).
  - Fit a per-column map (sum or mean, label shift, scale) on the overlap from 2014-01-01 to
    2014-09-08. Use the windows only if every column matches with R² ≈ 1.
  - CRPS-sum weights series by their level, so a column on the wrong scale biases the metric.
    An approximate match should be reported as a separate test set.

**Shifts to report separately:**
- Solar: November–December has short days, more zeros and lower levels, which changes CRPS-sum's
  normaliser. January and February are in the training data, so it is not wholly out of
  distribution.
- Electricity:
  - autumn and heating load;
  - the DST change on 2014-10-26, which UCI handles by aggregating two hours into one slot;
    flag or drop that window;
  - holidays on 8 and 25 December.
- Report October to December separately from the original 7-window score.

**Analysis:**
- Use non-overlapping daily windows as the primary set: 7 + 114 for Electricity and 7 + 65 for
  Solar.
- Hourly origins inside the same period add little power. Their scores are correlated to at
  least lag 23 by construction, so average them per day.
- Compare models on paired daily score differences:
  - Diebold–Mariano with a HAC variance (lags of about 7 days) and the Harvey–Leybourne–Newbold
    correction;
  - or a stationary block bootstrap over days (block about 7 days), crossed with a resample of
    seeds.
- CRPS-sum is a ratio, so resample its numerator and denominator together.
- Marcotte et al. say Electricity "contains observations at 5790 time points, a meager 7 of which
  are typically used for evaluation". They estimate that some scoring rules need about 300
  windows to match the power of the likelihood. No paper was found that re-scores fixed nips
  checkpoints on post-test windows.

**What it gives:**
- Every §4.5–4.8 comparison retested with about 10–17× more windows.
- The seed-pooling and zero-gate results checked out of sample.
- Chronos-2 on the same windows. It is still in-domain there, because its corpus contains the
  full source datasets, so I4 matters too.

**Effort:** about a day for the loader and the Electricity column match, plus a few hours of
inference. That is about 100 checkpoints × 193 windows, roughly 28× today's 700 forecasts. The
UCI file is 678 MB raw, so downloading it needs your go-ahead.

### I2. Validation-day forecasts, then recalibration

- Use the checkpoints to forecast the last 7–14 days of the *training* period, which are
  validation windows the models have trained on. Cleaner: a fresh period from I1.
- Then fit post-hoc corrections there and test them on the test windows:
  - the fitted Vincentization from S2;
  - split-conformal scaling of the sum's spread, which targets the 67–80% sum coverage directly;
  - one shrink or expand parameter for the shared cross-series component. This one is not
    tested in the literature.
- Conformal options that work from samples:
  - PCP, prediction sets from generative samples ([2206.06584](https://arxiv.org/abs/2206.06584));
  - CopulaCPTS ([2212.03281](https://arxiv.org/abs/2212.03281),
    [code](https://github.com/Rose-STL-Lab/CopulaCPTS));
  - conformal with reconciliation ([2411.13479](https://arxiv.org/abs/2411.13479)).
- This is C2 in [experiment-ideas](experiment-ideas-2026-11.md#c2-post-hoc-recalibration-on-validation-days).
  The point here is that the checkpoints make it inference only.
- Caveat: training windows flatter the models. A post-test period from I1 is the honest choice
  for validation.

### I3. Chronos-2 settings not yet tried

- **Context length.** Chronos-2 was trained at 2048 and then 8192 steps
  ([2510.15821](https://arxiv.org/abs/2510.15821)). We use 2048.
  - Sweep 512, 1024, 2048, 4096 and the maximum history available. Check that maximum first:
    GluonTS truncates Electricity's test entries to about 4000 hours (MG-TSD's notebook prints
    4144 for the first one; not read from the data here), so longer
    contexts there need the training history prepended.
  - The report says longer context helps; it gives numbers only in a figure. An independent
    load study found most of the gain by one month of context
    ([2607.15705](https://arxiv.org/abs/2607.15705), *(unverified)*).
- **Known future covariates in group mode:** hour of day and day of week as sin/cos. For Solar,
  add a clear-sky or solar-elevation curve; that needs the plant locations and the time zone of
  the timestamps *(unverified)*. The Chronos-2 report says covariate tasks gained most from
  in-context use of extra series.
- **Chronos-2-small** (28M): about 2× faster and, per the report, close to the base model.
- **A residual mean correction.** Shift each series' median by a moving average of Chronos-2's
  own backtest residuals, which the residual copula already computes. Then re-score. This is
  close to Teger's closed-form test-time correction for frozen Chronos (−3.4% CRPS-sum on
  Traffic, [2605.18068](https://arxiv.org/abs/2605.18068), *(abstract)*). On Electricity,
  independent sampling beats both copulas (0.0150 against 0.0155), so the marginals' bias
  and calibration are the likely lever.
- **Record the settings** (context, quantiles, coupling, model id) in every result file.
- Effort: about half a day of MPS time for the whole grid, plus a few hours of code.

### I4. A foundation model that has not seen these datasets

Chronos-2 is in-domain on both datasets, so the comparison with trained models is not fair. Two
models are clean:
- **Toto-2.0 base checkpoints** (4m to 2.5B, Apache-2.0,
  [2605.20119](https://arxiv.org/abs/2605.20119)). The paper says the base checkpoints see "no
  public forecasting data", only Datadog metrics and synthetic data. The 2.5B fine-tuned variant
  adds the Chronos corpus, so it is contaminated. Output is 9 quantiles (0.1–0.9), with
  attention alternating over time and over variates.
- **Moirai-1.0/1.1-R** (14M–311M, [2402.02592](https://arxiv.org/abs/2402.02592)). Electricity and
  Solar were held out of its pretraining corpus LOTSA, to serve as out-of-distribution tests.
  That is stated for 1.0; 1.1 is assumed to use the same corpus *(unverified)*. The licence is
  CC-BY-NC *(unverified)*. It outputs a mixture distribution that can be sampled.

**Experiment:**
- Add Toto-2.0-22m and -313m and Moirai-1.1-R-base to `scripts/zero_shot_fm.py`, with all series
  as one multivariate input.
- Couple their marginals with the existing copulas, and for Moirai also use its native samples.
- Measure the cross-series correlation of the native samples, to see whether the "native"
  coupling adds anything beyond a copula.
- Toto-2.0's tails stop at the 0.1 and 0.9 quantiles and need extrapolation, as for TimesFM-3.
- This gives the first fair zero-shot reference.
- Effort: about 1–1.5 days.

Two other points from the search:
- No released foundation model was found that produces calibrated *joint* samples across
  hundreds of series. JointFM-0.1 is truly joint, but it has no weights and handles at most 10
  targets ([2603.20266](https://arxiv.org/abs/2603.20266)).
- No independent benchmark was found that ranks foundation models on energy score, variogram
  score or CRPS-sum. A scorecard on joint scores from this repo would fill a real gap.

### I5. Measurements from the earlier list that need no training

From [experiment-ideas](experiment-ideas-2026-11.md):
- A1, the inference-cost profile and N scaling: with the saved checkpoints or random weights.
- A2, activation checkpointing as the memory baseline.
- A5 and A6, series-axis attention cost and energy via `powermetrics`. These measure time and
  memory, not quality, so they need no trained weights.

## Tier 2: when training is possible again

Ranked by expected value.

### T1. Night-free training for Solar

This is the open question the zero gate left (results §4.7): does training on night steps hurt
the models?
- The faithful MAF collapsed onto the night zeros in 18 of 20 runs.
- A 2026 study found that a flow's zero statistics vary by up to 62% between seeds
  ([2608.09692](https://arxiv.org/abs/2608.09692)).
- Many PV papers drop night from the loss, but no controlled masked-against-unmasked ablation
  was found, and none at all in deep multivariate probabilistic forecasting. The trained
  state-of-the-art models (DV-Flow, Enformer, ProtoFlow) do nothing special for zeros.

**Compare four losses**, for the faithful MAF and one stable model:
1. the full loss;
2. night cells masked by the gate;
3. a censoring penalty on night cells that pushes probability mass above zero down. This is how
   TC-ANet handles precipitation
   ([EGUsphere 2026-3490](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-3490/),
   [code](https://github.com/petermlakar/TC-ANet)).
4. a hurdle: the gate times a flow trained on day steps only.

**Report:** CRPS-sum, day-only CRPS-sum, the threshold-weighted energy score, how many runs
collapse, and the seed spread.

### T2. Training on validation-selected epochs, scaling by training history, combined loss

These are [improvements §4](improvements-2026-11.md#4-improving-the-trained-models) items 1–3,
still the cheapest training changes. Add the pre-rank calibration regulariser of Desobry et al.
([2510.21273](https://arxiv.org/abs/2510.21273), *(abstract)*) as a variant aimed at the sum's
coverage.

### T3. E4 designs that keep Chronos-2's marginals

**Start from S3's result.** If no trained template beats the residual copula, these designs have
little to gain.

**What DV-Flow found.** DV-Flow ([2610.18621](https://arxiv.org/abs/2610.18621), TMLR,
[code](https://github.com/tufts-ml/dv-flow-time-series)) ran a controlled ablation (its
Table 5) of ways to combine a deterministic predictor with flow matching, on our two datasets:

| CRPS-sum | Residual (learn y − f) | Predictor as the flow's source | DV-Flow (predictor as velocity term) |
|---|---|---|---|
| Solar | 0.426–0.430 | 0.347–0.382 | 0.328 |
| Electricity | 0.029–0.033 | 0.024–0.026 | 0.0197 |

- Simply swapping the flow's source for the predictor's output loses against DV-Flow's design,
  and the gradients spike in training.
- Their predictor is a point forecaster trained jointly with the flow, not a frozen probabilistic
  sampler, so this does not carry over directly. It is a warning against the "start from a
  Chronos-2 sample" design proposed in results §4.8.

**Designs to try, in order:**
1. **Train only the copula, in PIT space.** Map training targets through Chronos-2's quantile
   function into normal scores, Φ⁻¹(F(y)). Train the whole-horizon model there, or an
   implicit-copula generator with an energy + variogram loss
   ([2109.14567](https://arxiv.org/abs/2109.14567);
   [dualGNN, 2509.02784](https://arxiv.org/abs/2509.02784), *(abstract)*). Use only the output
   ranks, as in S3, so the marginals stay Chronos-2's by construction.
   - The cached quantiles for every 3rd origin already exist.
   - Risk: Chronos-2 is over-confident on in-domain training windows, so the PITs will be too.
2. **A DV-Flow-style velocity split, conditioned on a Chronos-2 sample,** rather than a swapped
   source.
3. **Refinement by a bridge from the foundation-model forecast to the truth** (RefineBridge,
   [2512.21572](https://arxiv.org/abs/2512.21572), *(abstract)*, finance only). It reports that
   LoRA fine-tuning did worse.

### T4. Cheaper ensembles

- Run a snapshot or checkpoint ensemble within one run, and report it as a "deep ensemble
  equivalent" against S1's pooling curve (Ashukha et al.,
  [2002.06470](https://arxiv.org/abs/2002.06470)).
- In classification, cheap ensembles need many members to match a few independent ones.
- BatchEnsemble members are nearly identical ([2601.16936](https://arxiv.org/abs/2601.16936),
  *(abstract)*).
- Nothing was found for flow or diffusion forecasters scored by CRPS, so the result would be new.

### T5. Other trained models under our harness, and a rolling backtest

- Run Enformer (pip package and [code](https://github.com/yuvrajiro/genformer)) and DV-Flow in this
  repo's harness. Reported numbers differ by up to about 20% between papers for the same model
  (below).
- Run a TACTiS-style rolling backtest with retraining at several points
  ([2202.03528](https://arxiv.org/abs/2202.03528), App. C.5). I1 covers most of its value
  without retraining.

## Published numbers to compare against

CRPS-sum on `solar_nips` / `electricity_nips`, horizon 24, 7 windows, trained models only, as
each paper reports them:

| Model | Solar | Electricity | Source | Code |
|---|---|---|---|---|
| Enformer (energy-score Transformer) | 0.2421 | 0.0216 | [2603.11909](https://arxiv.org/abs/2603.11909), Table 3 | [partial](https://github.com/yuvrajiro/genformer): epochs missing, one seed |
| TSFlow, multivariate (own paper) | 0.279 | 0.0176 | [2410.03024](https://arxiv.org/abs/2410.03024), App. B | [univariate only](https://github.com/marcelkollovieh/TSFlow) |
| MG-TSD | 0.3081 | 0.0149 | ICLR 2024, its own table | [yes](https://github.com/Hundredl/MG-TSD); one notebook run, 0.0152 Electricity |
| DV-Flow | 0.3280 | 0.0197 | [2610.18621](https://arxiv.org/abs/2610.18621) | [other datasets only](https://github.com/tufts-ml/dv-flow-time-series) |
| Transformer-MAF, Rasul et al. | 0.301 | 0.0207 | [2002.06103](https://arxiv.org/abs/2002.06103) | [pytorch-ts](https://github.com/zalandoresearch/pytorch-ts); example settings differ from the paper |
| Transformer-MAF, rerun by MG-TSD | 0.3532 | 0.0272 | MG-TSD table | – |
| *This repo, best single model (10-seed mean)* | 0.277 | 0.029 | results §4.4–4.6 | |
| *This repo, best pooled (10 seeds)* | 0.224 | 0.0248 | results §4.6.3 | |
| *Chronos-2 (in-domain, not trained here)* | 0.265 | 0.0149 | results §4.8 | |

The Code column reflects a reading of each repo in
[replication-gap-2026-12.md](replication-gap-2026-12.md): none of them holds the configuration,
seeds and aggregation behind its paper's row, and only TSFlow and DV-Flow select models on
validation data.

- **The same model scores very differently across papers.** Transformer-MAF is 0.301 in Rasul
  et al. and 0.353 in MG-TSD's reruns. TSFlow is 0.279 in its own paper and about 0.341 when
  DV-Flow reruns it *(unverified)*. Differences within about 0.03 on Solar should be treated as
  noise unless both models run in the same harness.
- **Enformer's baseline table is copied from MG-TSD's but leaves out MG-TSD's own row.** That row
  has 0.0149 on Electricity, better than Enformer's 0.0216.
- Enformer's standard errors (0.0027 on Solar) are much smaller than everyone else's. It reports
  "10 independent evaluation runs", which may mean sampling seeds rather than training seeds.
  Its repo runs one seed (42) and has no aggregation code, so it cannot settle this.
- Enformer's "training ensemble size" M is the number of draws per target in its energy-score
  loss (our `m`), not an ensemble of models. It tunes M per dataset between 1 and 8.
- Our pooled 0.224 is an ensemble of 10 trained models, so it must be compared with ensembles,
  not with the single-model rows above.

## Suggested order

| # | What | Tier | Effort | Answers |
|---|---|---|---|---|
| 1 | S1 pooling decomposition + S2 combination | 0 | hours | why pooling helps, and the best combiner |
| 2 | S4 decorrelated control, pre-rank histograms, day-only and weighted scores | 0 | hours | what the scores reward |
| 3 | S3 Chronos-2 marginals with learned templates | 0 | hours | whether trained models add dependence |
| 4 | I3 Chronos-2 context, covariates, small model; record settings | 1 | half a day | a stronger, documented baseline |
| 5 | I1 post-test windows (download UCI, match columns) | 1 | 1–2 days | power: 7 → about 72 / 121 windows |
| 6 | Re-run 1–4 on the I1 windows | 1 | hours | the same answers, out of sample |
| 7 | I4 Toto-2.0 base and Moirai-1.1-R | 1 | 1–1.5 days | a fair zero-shot reference |
| 8 | I2 recalibration on a held-out period | 1 | a day | fixing the sum's coverage post hoc |
| 9 | Finish E4 Electricity and its 18 tests | 2 | – | needs the remaining runs |
| 10 | T1 night-free training | 2 | 1–2 days | the open Solar question |
| 11 | T3 E4 designs, only if S3 is positive | 2 | days to a week | E4 / RQ4 |

Items 1–3 can run in any order. Item 5 is the most valuable single step, because every other
comparison becomes more trustworthy on 10× more windows. It is listed fifth only because the
first three take hours.

## Not verified

- **Solar's nips dates.** The test windows are inferred from GluonTS's LSTNet loader and the
  7009-hour training length; they have not been printed from the dataset.
- **Electricity.** The exact aggregation of `electricity_nips` from UCI, and the last timestamp
  of the UCI file.
- **Model details.** Moirai-1.1's training corpus and licence, the Hugging Face name of
  Chronos-2-small, and whether Toto-1.0 or Moirai draw samples jointly across series and steps.
- **TSFlow's rerun in DV-Flow (about 0.341).** This came from the search agent; only DV-Flow's
  own rows were checked against its table.
- **Abstract-only claims.** Everything marked *(abstract)*: Teger, RACE, RefineBridge, dualGNN,
  2510.02224, 2610.24591, Desobry et al., BatchEnsemble.
- **Portuguese holidays.** Which ones were suspended in 2013–2015 affects which Electricity
  windows are atypical. Not sourced.
