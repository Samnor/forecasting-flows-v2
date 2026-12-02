# Why our numbers differ from the published ones: a code-level protocol audit, Dec 2026

This repo gets CRPS-sum 0.030–0.032 on Electricity with Transformer-MAF, where Rasul et al.
report 0.0207 and MG-TSD reports 0.0149 for its own model. Until that gap is explained, model
effects cannot be told apart from protocol and codebase effects. This note reads the *code*
behind five published results, not the papers, and compares each protocol with ours.

Nothing was run. Every claim about a repo cites `file:line` at the commit in
[§1](#1-what-was-read); claims about a paper cite the paper. Judgments are marked as such.

Contents: [Summary](#summary) · [1. What was read](#1-what-was-read)
· [2. pytorch-ts against this repo](#2-pytorch-ts-against-this-repo)
· [3. The five protocols side by side](#3-the-five-protocols-side-by-side)
· [4. Per-repo notes](#4-per-repo-notes) · [5. Corrections to earlier docs](#5-corrections-to-earlier-docs)
· [6. What to do](#6-what-to-do) · [7. Not verified](#7-not-verified)

## Summary

1. **The metric is not the cause.** pytorch-ts, MG-TSD, Enformer and DV-Flow all call GluonTS
   `MultivariateEvaluator` with the 19 quantiles 0.05–0.95 and `np.sum` over series, and report
   `m_sum_mean_wQuantileLoss`. Ours matches, with one small difference: GluonTS takes the
   nearest sample as the quantile and we interpolate linearly. TSFlow's code uses 9 quantiles.
2. **The reference code and its paper disagree, and our replication followed a mix of the two.**
   - Dequantisation: the paper says only Taxi and Wikipedia are dequantised. The authors' own
     Solar example sets `dequantize=True` for all three flow models.
   - Flow depth: the paper says K = 5 bijections. The code default is 3, and the example leaves
     it at 3 for the two MAF models. We use 3.
   - Activation: the paper says ELU. The code's MADE uses ReLU. We use ELU.
   - Epochs: the paper says "a maximum of 40". The example uses 14, 25 and 45 for its three
     models. We use 40.
3. **The missing "smoothing" on Solar is found.** Results §1 could not say why pytorch-ts did
   not collapse onto Solar's night zeros. It adds Uniform[0, 1) noise to the raw training
   targets. That noise is about a fifth of our jitter in scaled units, so it explains the
   stability, not the remaining gap between 0.38 and 0.31.
4. **Our Transformer-MAF differs from pytorch-ts in more than the decoder-only backbone.**
   pytorch-ts trains the flow on the 24 forecast steps only, its decoder sees a single token
   at sampling time, and its MADE has one more hidden layer and no clamp on the log-scale
   ([§2](#2-pytorch-ts-against-this-repo)).
5. **None of the five repos contains the configuration, seeds and aggregation behind its
   paper's Solar and Electricity numbers.**
   - pytorch-ts: one notebook run per model, with settings that differ from the paper.
   - MG-TSD: one Electricity notebook run (0.0152), with settings that differ from its script.
   - TSFlow: the multivariate model class is not in the repo.
   - Enformer: `run.py` refers to an undefined `n_epochs`; one fixed seed.
   - DV-Flow: no Solar or Electricity configuration at all.
6. **Only TSFlow and DV-Flow select models on validation data.** pytorch-ts, MG-TSD and
   Enformer have no validation split. MG-TSD passes the test set as `validation_data` and can
   log test CRPS-sum every epoch. In those three, any choice of epochs or hyperparameters was
   made on the test windows or not at all *(inference; the search code is not in any repo)*.
7. **An independent rerun agrees with us, not with the paper.** MG-TSD's table reruns
   Transformer-MAF at 0.0272 on Electricity and 0.353 on Solar. We get 0.030–0.032 and
   0.38. Rasul et al. report 0.0207 and 0.301. The gap to the paper is therefore not specific
   to our code.

**Consequence.** 0.0207 and 0.301 should not be the replication target. The comparable number
is whatever pytorch-ts itself gives in our harness, over all seeds
([§6](#6-what-to-do), R4).

## 1. What was read

| Repo | Commit | Paper | Solar/Electricity in the repo? |
|---|---|---|---|
| [zalandoresearch/pytorch-ts](https://github.com/zalandoresearch/pytorch-ts/tree/7860c9693d55b5c086867477cc33c89485ed0167) | `7860c96` (Jun 2024), plus full history | Rasul et al., [2002.06103](https://arxiv.org/abs/2002.06103) | Two example notebooks |
| [Hundredl/MG-TSD](https://github.com/Hundredl/MG-TSD/tree/8d3553962a5162713dfcf07c3f9ac6141d2279fa) | `8d35539` (Feb 2024) | MG-TSD, ICLR 2024 | Scripts and one notebook |
| [marcelkollovieh/TSFlow](https://github.com/marcelkollovieh/TSFlow/tree/ff893176a41a1037f63efae674aab71480eee7d0) | `ff89317` (Dec 2025) | TSFlow, [2410.03024](https://arxiv.org/abs/2410.03024) | Univariate only |
| [yuvrajiro/genformer](https://github.com/yuvrajiro/genformer/tree/2518fa9e9174a10f41ecb05a53e61ca59189b2f4) | `2518fa9` (Jun 2026) | Enformer, [2603.11909](https://arxiv.org/abs/2603.11909) | `run.py` and `config.ini` |
| [tufts-ml/dv-flow-time-series](https://github.com/tufts-ml/dv-flow-time-series/tree/367e8d9b962049c93e4ab3ec370e1cadde1836be) | `367e8d9` (Oct 2026) | DV-Flow, [2610.18621](https://arxiv.org/abs/2610.18621) | No |

GluonTS (`dev` branch) was read for the grouper, the evaluator and the sample quantile, since
every repo relies on them.

## 2. pytorch-ts against this repo

Transformer-MAF only. "Paper" is Rasul et al., App. D.2 unless stated. Paths are under `pts/`;
`net` is `model/transformer_tempflow/transformer_tempflow_network.py`.

| Aspect | Paper | pytorch-ts code | This repo | Likely effect *(judgment)* |
|---|---|---|---|---|
| Dequantisation | Taxi and Wikipedia only (§5) | `future_target_cdf += torch.rand_like(...)` if `dequantize` ([`net:367-368`](https://github.com/zalandoresearch/pytorch-ts/blob/7860c9693d55b5c086867477cc33c89485ed0167/pts/model/transformer_tempflow/transformer_tempflow_network.py#L367-L368)); `True` in the Solar example | None by default; Gaussian jitter σ = 0.05 in scaled units as an option | Large on Solar stability |
| Flow depth | K = 5 | `n_blocks=3` default (`transformer_tempflow_estimator.py:63`) | 3 | Unknown |
| MADE hidden layers | "hidden dimensions of 100" | `n_hidden + 1` = 3 masked hidden layers (`modules/flows.py:23`) | 2 (`heads/maf.py`) | Small |
| MADE activation | ELU | ReLU (`modules/flows.py:231`) | ELU | Small |
| Log-scale | – | Unbounded (`modules/flows.py:282`) | Soft clamp `3·tanh(x/3)` | Stabilises ours |
| Backbone | Encoder–decoder, 3 + 3 layers | `nn.Transformer`; encoder over the context, causal decoder over the horizon (`net:349-359`) | Decoder-only over context + horizon | Unknown |
| Loss positions | – | The 24 forecast steps only (`net:372`) | All 48 positions | Small to medium |
| Sampling | – | Decoder gets one token per step and no earlier decoder tokens ([`net:500-502`](https://github.com/zalandoresearch/pytorch-ts/blob/7860c9693d55b5c086867477cc33c89485ed0167/pts/model/transformer_tempflow/transformer_tempflow_network.py#L500-L502)) | Full window re-run each step | Unknown |
| Context length | Not stated | 24 by default; 96 in the Solar example | 24 | Unknown |
| Width | 8 heads | `d_model=32` default; 16 and 4 heads in the Solar example | 32, 8 heads | Small |
| Epochs × batches × batch | max 40 × 100 × 64 | Example: 14 × 100 × 64 (Transformer-MAF), 25 and 45 for the GRU models | 40 × 100 × 64 | Medium (see below) |
| Learning rate | 1e-3 | Constant 1e-3 until 3 Jan 2021; since then `OneCycleLR` to `max_lr=1e-2` (`trainer.py:48-53`) | Constant 1e-3 | Medium if the schedule was used |
| Weight decay | – | 1e-6 (`trainer.py:23`) | 0 | Negligible |
| Gradient clipping | – | None by default (`trainer.py:25`) | Norm 1.0 | Unknown |
| Scale | Mean scaling | Mean \|z\| over the last `context_length` steps (`net:225-228`) | Same | None |
| Scale of an all-zero context | – | That *series'* mean over the batch (`modules/scaler.py:94`) | Mean of all positive scales in the batch (`model.py`) | None at context ≥ 24 on Solar |
| Series identity | – | 1-dim learned embedding per series | `log1p(scale)` | Small |
| Time features | – | cos/sin of hour and day of week | sin/cos of periods 24 and 168 | None |
| Train padding | – | GluonTS grouper fills gaps with the series mean | Zeros | None if all series share a start *(not checked)* |
| Sample quantile | – | Nearest sample, index `round((S−1)·q)` (GluonTS `SampleForecast.quantile`) | `np.quantile`, linear | Small; checkable (R1) |

Notes:

- **What the example notebook shows.** `examples/Multivariate-Flow-Solar.ipynb` has one run per
  model, with committed outputs: GRU-RealNVP 0.287, GRU-MAF 0.327 and Transformer-MAF 0.308
  CRPS-sum. The outputs are identical in the May 2020 and March 2021 versions of the file, so
  they date from the constant-learning-rate trainer.
- **How big the dequantisation noise is.** The notebook's per-series NRMSE and MSE imply a mean
  \|target\| of about 31 on the Solar test windows *(my arithmetic: √914.8 / 0.982)*. Uniform[0, 1)
  noise has standard deviation 0.29, so it is roughly 0.01 in scaled units, against our 0.05.
  It is added in raw units, so it is relatively larger for small plants. Nothing removes its
  mean of 0.5 at sampling time.
- **Epochs were set per model, and the code had no validation path.** The trainer of May 2020
  takes one data loader. A "no validation for now" commit is dated Dec 2019, and validation-loss
  tracking was added in Apr 2021. So the 14, 25 and 45 epochs were chosen either a priori or by
  looking at test results *(inference)*.
- **Which trainer produced the paper's table is unknown.** The arXiv paper is from Feb 2020 and
  has three versions; the one-cycle schedule was added on 3 Jan 2021.
- **The decoder at sampling time.** In training the decoder attends causally over all earlier
  forecast steps. In sampling it is called with a single position, so earlier sampled steps
  reach it only through the lag-1 input. Ours runs the full window in both.

## 3. The five protocols side by side

| | pytorch-ts | MG-TSD | TSFlow | Enformer | DV-Flow | This repo |
|---|---|---|---|---|---|---|
| CRPS-sum evaluator | GluonTS, 19 q, sum | Same | GluonTS, **9 q** (default), sum | Same as pytorch-ts | Same as pytorch-ts | Own, 19 q, sum, linear quantiles |
| Scaling | Mean of last 24 steps | Mean of last 24 steps | Mean of the whole training series | MinMax per series, fitted on train | Seasonal mean removed, last value subtracted, variance scaled | Mean of last 24 steps |
| Validation split | None | None; test set passed as validation | Last 168 training steps | None | 100 windows from the training tail | None |
| Evaluated weights | Last epoch | Last epoch | Best validation CRPS | Last epoch | Best validation loss | Last epoch |
| Updates × batch | 1,400–4,500 × 64 | 3,000 × 128 | 51,200 × 64, EMA 0.9999 | Epochs not in repo | Early stopping, patience 100 epochs | 4,000 × 64 |
| Learning rate | 1e-3 (see §2) | One-cycle to 1e-2 | 1e-3 | 4.0e-4 Solar, 3.0e-3 Electricity | 2e-4, AdamW | 1e-3 |
| Gradient clipping | None | None | 0.5 | None | 1.0 | 1.0 |
| Post-processing | None | None | None | Clip at zero | None | None (zero gate optional) |
| Seeds in repo | Unseeded | Unseeded, one run | 5 seeds | Seed 42 only | Unseeded | 10, all reported |

Three things stand out:

- **Window-mean scaling is the minority choice among the newer repos.** TSFlow, Enformer and
  DV-Flow scale with statistics of the whole training series. Our Electricity explosions come
  from series that reach about 830 times their 24-step scale (results §1), which a global scale
  cannot produce.
- **Our training budget is at the low end.** TSFlow runs about 13 times more updates and
  averages weights; MG-TSD uses twice the batch size and a tenfold peak learning rate.
- **Ours is the only repo of the six that commits per-run results for every seed.**

## 4. Per-repo notes

### MG-TSD

- The test set is the validation set: `estimator.train(data_train, num_workers=8,
  validation_data=data_test)` (`src/run_mgtsd.py:191-192`). With `--log_metrics True` the
  trainer computes test metrics every epoch and logs them (`src/trainer.py:144-148`).
- No checkpointing or early stopping exists, so the evaluated model is the last epoch.
- The committed notebook run gives `CRPS-Sum: 0.0152` on Electricity after 30 epochs
  (`src/example.ipynb`), with share ratios and loss weights that differ from
  `scripts/run_mgtsd.sh`. Which configuration produced the paper's 0.0149 is not in the repo.
- Optimiser: Adam, weight decay 1e-6, `OneCycleLR` with `max_lr=1e-2`, no clipping
  (`src/trainer.py:54-63`). The `--learning_rate` argument only sets the value the schedule
  overrides.
- The coarse-grained test series are block means over the whole test entry, forecast window
  included (`src/multi_gran_generator.py:43-46`). On Solar the block that holds the last context
  step also holds future steps, if the test entries are 7009 + 24k long. This does **not** reach
  the reported metric: each granularity has its own GRU and lags
  (`src/mgtsd_network.py:314-323`, `541-553`), and the score uses the fine slice only.
- `requirements.txt` pins `pytorchts==0.6.0` although `src/` never imports it. The baseline
  reruns are not in the repo; that pin suggests they used pytorch-ts 0.6.0, which has the
  one-cycle schedule *(inference)*.
- The notebook prints `dataset_test0_len:4144` for Electricity, which supports the "about 4000
  hours" length of the test entries noted in
  [next-experiments](next-experiments-2026-12.md#i3-chronos-2-settings-not-yet-tried).

### TSFlow

- The multivariate result (paper App., Table 14) cannot be traced to code.
  `tsflow/model/tsflow_cond.py:13` imports `BackboneModelMultivariate`, which
  `tsflow/arch/backbones.py` does not define, and both configs select `univariate`.
- The multivariate branch of the evaluation uses `MultivariateEvaluator(target_agg_funcs={"sum":
  np.sum})` with no `quantiles` argument (`bin/train_model.py:90`), so GluonTS' default of 9
  levels applies. For a calibrated Gaussian forecast the 9-level mean is about 4% higher than
  the 19-level one *(my calculation)*, so this does not flatter TSFlow.
- Selection is on validation data: the last 7 × 24 training steps are held out
  (`bin/train_model.py:187`) and the checkpoint with the best validation CRPS is loaded before
  testing (`tsflow/callback.py:103-104`, `bin/train_model.py:246-249`).
- Inputs: 10 lags, 24 h to 672 h (`tsflow/utils/variables.py:44`), and no time features.
- The cluster config has `num_steps: 0`, which returns the prior sample without solving the ODE
  (`tsflow/model/_base.py:176-177`); the local config has 32 Euler steps.

### Enformer (`genformer`)

- Built on darts. Scaling is darts' default `Scaler()`, a per-series MinMax fitted on the
  training series (`genformer/data.py:168-169`).
- Samples are clipped at zero after the inverse transform (`genformer/metrics.py:103-104`,
  `is_clip = True` for both datasets). Our rescoring found that clipping makes CRPS-sum worse
  for our models (results §4.6), so this helps them for a reason that does not transfer.
- The energy score is per time step over the N-vector, with M = 7 draws and the biased pair
  term (`genformer/metrics.py:136-144`). Noise is uniform and is added to the input features.
- Hyperparameters carry 16 significant digits (`lr = 0.0003992005679645662`, `config.ini`),
  which looks like the output of an automated search. The pipeline has no validation split, so
  the search probably scored on the 7 test windows *(inference; the search code is not there)*.
- `run.py:86` passes `n_epochs=n_epochs`, which is never defined. The epoch count is unknown.
- One seed (42) per run, and the training noise generator is fixed at 42 regardless. The repo
  cannot tell us what the paper's "10 independent evaluation runs" vary.

### DV-Flow

- The repo has scripts for Exchange and KDD Cup only. `solar` does not occur in it, and
  `electricity_nips` occurs once, in a smoke test.
- The generic code path removes a per-series seasonal mean with period 24, subtracts the last
  context value and divides by a variance interpolated over the horizon
  (`src/datamodules/time_series_datamodule.py:215-217`, `410-423`).
- Two 4-layer, 1024-wide series-token transformers (`configs/model/ts_cfm.yaml`), far larger
  than our d_model 32–64.
- Validation is 100 windows from the training tail; the best `val/loss` checkpoint is kept.
- No TSFlow or other baseline code is in the repo, so its rerun numbers cannot be checked.

## 5. Corrections to earlier docs

- [improvements §4, item 4](improvements-2026-11.md) said Rasul et al. never dequantised Solar.
  That is what the paper says; the authors' Solar example does dequantise. Corrected there.
- [results §1](results-2026-11.md#1-v1-exp-1-crps-sum-benchmark-replication) said pytorch-ts
  "had some effective smoothing, though I can't pin down what". It is the dequantisation above.
  It also described the replication as following App. D, which gives K = 5, not 3, and the MAF
  as having "no clamp", although the head has soft-clamped the log-scale at ±3 from the first
  commit. Both are noted there now.
- The [research plan §4](research-plan.md#4-design-decisions-and-deviations-from-v1) said AdamW;
  `train.py` uses Adam. Corrected.
- The published-numbers table in
  [next-experiments](next-experiments-2026-12.md#published-numbers-to-compare-against) marked
  code as available for TSFlow, Enformer and DV-Flow. The repos exist, but none can reproduce
  the row as committed. The table now says so.

## 6. What to do

Without training:

- **R1. Rescore the saved samples with GluonTS' quantile rule, and with 9 quantiles.** A few
  minutes on `runs/`. It closes the one metric difference and sizes the TSFlow one.
- **R2. Check whether all series in each training set share a start.** If not, GluonTS fills
  with the series mean where we fill with zeros.
- **R3. Report clipping at zero as a published practice.** The rescoring exists (results §4.6);
  a sentence there should say Enformer does it.

When training is possible:

- **R4. Run pytorch-ts itself in our harness.** Pin `pytorchts==0.6.0`, score with our
  `rescore.py`, 10 seeds, every run reported. Two settings: the paper's (context 24, 40 epochs,
  no dequantisation) and the example's (context 96, d_model 16, 14 epochs, dequantisation). This
  is the optional part of E0 in the [research plan](research-plan.md#3-experiments), and it is
  the only way to separate codebase from protocol.
- **R5. A ladder of single changes to our Transformer-MAF on Electricity**, in this order: loss
  on the forecast steps only; no gradient clipping; uniform dequantisation in raw units; K = 5;
  encoder–decoder. Each step is one config flag and 10 seeds.
- **R6. A global scale.** Train-series mean, as in TSFlow, instead of the 24-step mean. It
  targets the Electricity explosions directly.
- **R7. A validation split from the training tail**, for choosing epochs, with weight averaging.
  TSFlow and DV-Flow both do this, and it makes "maximum of 40 epochs" a defined procedure.

## 7. Not verified

- Nothing was executed, so "the import fails" (TSFlow) and "`run.py` cannot run" (Enformer) are
  static readings.
- The Solar test-entry lengths (7009 + 24k) behind the MG-TSD coarse-series note are from
  memory of the dataset, not read from it.
- Which code version, settings and run selection produced any paper's table.
- The MG-TSD rerun numbers for Transformer-MAF are quoted from its table as recorded in
  [next-experiments](next-experiments-2026-12.md#published-numbers-to-compare-against).
- darts' default scaler and Lightning's hook names were not read from their sources.
- DV-Flow's EMA handling and the per-dataset hyperparameters of Enformer's noise were read by
  one pass only.
