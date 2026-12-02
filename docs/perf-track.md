# The performance track (`fflows_perf`): design and status, Dec 2026

**Status.** Code and unit tests only. Nothing has been trained beyond a few steps on synthetic
data, so every default below is a starting point and no accuracy is claimed. The reasons for
each choice come from this repo's own results and from the
[code audit](replication-gap-2026-12.md); none has been tested here yet.

Contents: [Two tracks](#two-tracks) · [What is different, and why](#what-is-different-and-why)
· [How a run works](#how-a-run-works) · [Not in yet](#not-in-yet)
· [First experiments](#first-experiments-when-training-is-possible)

## Two tracks

| | Study (`src/fflows`) | Performance (`src/fflows_perf`) |
|---|---|---|
| Purpose | Replicate V1 and compare 2026 components under the benchmark's protocol | The best forecaster we can build, with no duty to match a published protocol |
| State | Frozen: bug fixes only | Open: any foundation may change |
| Entry point | `fflows-train` | `fflows-perf-train` |
| Output | `runs/<grid>/…` | `runs/perf/…` |
| Results | [results-2026-11.md](results-2026-11.md) | None yet |

Why two packages: the study's tables and its 100 saved checkpoints depend on the study's model
and training code. If that code changed, the results could no longer be reproduced or the
checkpoints loaded.

The rules, enforced by `tests/test_perf.py`:

- `fflows` never imports `fflows_perf`.
- `fflows_perf` imports only `data`, `metrics`, `stats`, `postprocess` and `profiling` from
  `fflows`. Those hold no model or training code. Everything else is its own copy.

Scores from the two tracks are comparable, because both use `fflows.metrics` on the same test
windows.

## What is different, and why

| Foundation | Study | Performance track | Evidence |
|---|---|---|---|
| Scaling | Mean of the last 24 steps | Per-series mean of the training series, then asinh | Electricity explosions come from series at about 830× their window scale ([results §1](results-2026-11.md#1-v1-exp-1-crps-sum-benchmark-replication)); TSFlow, Enformer and DV-Flow scale globally ([audit §3](replication-gap-2026-12.md#3-the-five-protocols-side-by-side)); asinh made flow matching work on Electricity (results §4.4) |
| Model | Per-step autoregressive, or whole-horizon with 24 steps of context | Whole-horizon series-token model, one week of context | The whole-horizon model had 0 of 10 failures on both datasets (results §4.4). The longer context is a guess |
| Sample bound | None | Clamp to the training range plus a margin, in model space | The sinh inverse produced occasional huge samples (results §4.6.5) |
| Model selection | Final weights after 40 epochs | Best validation score, on 7 windows held out from the training tail | Only the two audited repos with a validation split select without touching test data |
| Optimiser | Adam, constant 1e-3 | AdamW, warm-up then cosine decay | Our budget and schedule were the weakest of the six protocols compared |
| Weights scored | Raw | Exponential moving average | TSFlow does this |
| Budget | 4,000 updates | Up to 10,000, stopped early on validation | TSFlow runs 51,200 |
| Ensemble | One network; seeds pooled afterwards as an analysis | `members` networks pooled into the forecast | Pooling 10 seeds gave 13–24% on CRPS-sum, more than any gap between models (results §4.6.3) |
| Zero gate | Optional | On by default | Improved CRPS-sum for every model and seed on Solar, by 0.3–3.6% (results §4.7) |

Defaults: flow-matching head, d_model 128, 4 layers, 8 heads, 5 members, 100 epochs × 100
batches × 64. The energy-score head is available with `--head energy`. Which head is better on
this model is one of the open questions below.

## How a run works

`fflows-perf-train --dataset electricity` does this for each of the `members` seeds:

1. Hold out the last 7 × 24 training steps as validation windows (`splits.py`).
2. Fit the per-series scale and the sample bound on the rest (`scaling.py`).
3. Train with the recipe above (`recipe.py`, `train.py`).
4. Every 5 epochs, score the averaged weights on the validation windows with CRPS-sum, using
   the same noise each time. Keep the best weights. Stop after 4 evaluations without
   improvement.

Then it forecasts the 7 test windows once per member, pools the samples and writes:

- `results.json`: the config, each member's validation history and test scores, and the pooled
  scores. The pooled forecast is the model's result.
- `forecasts.npz`: every member's samples, `[members, windows, samples, 24, N]`.
- `member_<k>.pt`: the kept weights, including the scale they were trained with.

## Not in yet

In the order I would add them:

1. **A pretrained starting point.** Chronos-2 beats every model trained here, and its quantiles
   as inputs gave −14% on Solar (results §4.8). The study's cache
   (`scripts/cache_chronos.py`) can feed this model the same way. Fine-tuning the foundation
   model itself is the larger step.
2. **Refitting on all the training data.** The validation tail is the most recent week, and the
   kept model never trains on it. Retraining for the chosen number of epochs on everything
   doubles the cost.
3. **Leaving structural zeros out of the loss** on Solar
   ([next-experiments T1](next-experiments-2026-12.md#t1-night-free-training-for-solar)).
4. **Width.** DV-Flow uses 1024; we default to 128. Untested either way.

## First experiments, when training is possible

- **A ladder from the study's whole-horizon model to these defaults, one change at a time:**
  global scale, validation selection with weight averaging, the schedule, a week of context,
  five members. Each step is judged on the validation windows, not on test.
- **Head:** flow matching against energy score on this model, on both datasets.
- **The test windows are scored once per configuration that survives validation.** The
  [post-test windows](next-experiments-2026-12.md#i1-many-more-test-windows-from-the-original-sources)
  from UCI and NREL are the confirmation set and should not be used for selection.
- **The bar** is Chronos-2 as a single model: 0.265 on Solar and 0.0149 on Electricity. The
  best study models are at 0.277 and 0.029 as single networks, and 0.224 and 0.0248 pooled.
