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

> **Status, 29 Nov 2026.** Everything below was run on one Apple M5 Pro laptop (Apple GPU via
> MPS, plus CPU). The CUDA-only parts of the plan are not run yet. The detailed write-up, with
> every table and caveat, is [docs/results-2026-11.md](docs/results-2026-11.md).

---

## TL;DR

1. **A zero-shot foundation model wins outright.** Chronos-2 gets the best score on both
   datasets and every metric, with no training on these datasets:
   - Solar: CRPS-sum 0.264, against 0.301 for Rasul et al. and 0.394 for V1.
   - Electricity: 0.0150, against 0.0207 and 0.025.

   Caveat: these benchmarks are probably in its pretraining data.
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
4. **Newer components fix stability but don't beat the paper.**
   - A flow-matching head never fails on Solar (0 of 39 runs). The best trained model there
     scores about 0.34, which beats V1's 0.394 but not Rasul et al.'s 0.301.
   - On Electricity, flow matching underfits (0.055 or worse), so MAF stays the best trained
     head.
5. **At 10 seeds, no trained model is significantly better than another.** Early 3-seed "wins"
   were noise: one model moved from 0.314 to 0.355. Seed variance is the dominant effect at
   this scale.

---

## The setup in one paragraph

**Data and protocol:**
- Data: `solar_nips` (137 series) and `electricity_nips` (370 series), hourly, 24-step
  horizon. These are the exact GluonTS versions Rasul et al. and V1 used.
- Evaluation: 7 rolling test windows, 100 sample paths per window.

**Models:** every model is a causal sequence backbone whose output at each time step conditions
an emission head over all N series jointly:
- Backbones: Transformer, Reformer, LSTM, or an SSD backbone (a pure-PyTorch implementation of
  the Mamba-2-style state-space model).
- Heads: MAF or flow matching.

**Metrics:** lower is better for all of them.
- **CRPS-sum**: computed exactly like GluonTS, so numbers are comparable with the papers.
- **Marginal CRPS**: per-series accuracy.
- **Energy score** and **variogram score**: these measure the *joint* distribution, i.e. whether
  cross-series dependence is right.

**Failures:** every seed is reported. A run counts as "failed" if it produced NaN/inf, or
samples more than 100× the largest value in the window.

---

## Results

### 1. Accuracy scoreboard (CRPS-sum)

| Model | Training | Solar | Electricity |
|---|---|---|---|
| Rasul et al. 2021, Transformer-MAF (paper) | per dataset | 0.301 ± 0.014 | 0.0207 |
| V1 2022, Transformer-MAF / Reformer-MAF (best 20 of 30 runs) | per dataset | 0.394 ± 0.036 | 0.025 |
| **This repo, faithful Transformer-MAF** (10 seeds on Elec., 5 on Solar) | per dataset | 1.08, *5/5 failed* | 0.036 [0.029, 0.043], 1/10 failed |
| **Best trained V2 model** (10 seeds) | per dataset | 0.338 [0.308, 0.377] SSD + flow matching, 0/10 failed | 0.030 [0.026, 0.035] Transformer-MAF + jitter, 2/10 failed |
| **Chronos-2, zero-shot + residual copula** | none | 0.266 | 0.0155 |
| **Chronos-2, best coupling** | none | **0.264** (Gaussian copula) | **0.0150** (independent) |
| Seasonal naive + Gaussian copula | none | 0.411 | 0.0255 |

Brackets are 95% bootstrap CIs of the mean over seeds. "±" values are from the papers.

The joint metrics favour Chronos-2 too:

| | Solar energy | Solar variogram | Elec. energy | Elec. variogram |
|---|---|---|---|---|
| Chronos-2 + residual copula | **2.96** | **0.062** | **2.42** | **0.019** |
| Best trained model, 10 seeds | 4.03 (FM, asinh) | 0.091 (MAF + jitter) | 11.8 (MAF + jitter) | 0.123 (MAF) |

### 2. Ten-seed confirmation of the best trained models

| Model | Dataset | Failed | CRPS-sum mean [95% CI] | Median | Energy | Variogram |
|---|---|---|---|---|---|---|
| Transformer + flow matching, asinh targets | Solar | 0/10 | 0.335 [0.281, 0.413] | **0.292** | 4.03 | 0.125 |
| SSD + flow matching | Solar | 0/10 | **0.338** [0.308, 0.377] | 0.314 | 4.16 | 0.131 |
| Transformer + flow matching | Solar | 0/10 | 0.355 [0.318, 0.399] | 0.334 | 4.26 | 0.132 |
| Transformer-MAF + jitter (σ = 0.05) | Solar | 0/10 | 0.377 [0.342, 0.417] | 0.377 | 4.17 | **0.091** |
| Transformer-MAF + jitter (σ = 0.05) | Electricity | 2/10 | **0.030** [0.026, 0.035] | 0.029 | 11.8 | 0.142 |
| Transformer-MAF (faithful) | Electricity | 1/10 | 0.036 [0.029, 0.043] | 0.031 | 13.8 | 0.123 |

How to read this:
- **The intervals overlap everywhere.** The largest gap, SSD + FM against MAF + jitter on
  Solar, is −0.039 [−0.090, +0.013]. That's suggestive, not significant.
- **Single runs vary widely.** On Solar they range from 0.26 to 0.62, so medians are the
  steadier summary.
- **The metrics disagree on Solar.** MAF + jitter is last on CRPS-sum but clearly best on the
  variogram score. It captures cross-series dependence better while its sums are less well
  calibrated. CRPS-sum alone would hide this.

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

| Component | Verdict |
|---|---|
| **Chronos-2 zero-shot** (21 quantiles, coupled by a copula) | Best on everything. The copula matters on Solar: 0.351 independent vs 0.264 coupled, because the series co-move with the weather. The *residual* copula, fitted to Chronos-2's own backtest errors, is near-best on both datasets and is the recommended default. |
| **Flow-matching head** | Never fails on Solar, because it learns a velocity field instead of maximising a density that can collapse. It is also cheap to sample: 32 ODE steps instead of N sequential MAF passes. It underfits Electricity's 370 dimensions (0.055–0.11). |
| **SSD backbone** (pure-PyTorch Mamba-2-style) | Matches the Transformer at context 24, and scales best at long context. Verified against the exact recurrence in the tests. |
| **Dequantisation jitter on MAF** | Fixes the Solar collapse (0.377, 0/10 failed). Leans better on Electricity (bootstrap P = 0.90), but not significantly. |
| **asinh target transform** | Helps flow matching (best Solar median, 0.292). Breaks MAF completely: sinh overflows at sampling time, NaN in 6/6 runs. |
| **Longer context (168)** | Hurt the Transformer on Solar (0.31 → 0.44); helped flow matching on Electricity. |

---

## How confident to be

- **Seeds:** the six headline trained models have 10 seeds each. The replication has 5 seeds
  and the first-pass V2 runs have 3; and Rasul et al. used 20. Only claim differences whose
  intervals separate. Among trained models, none do yet.
- **Contamination:** Chronos-2 has likely seen these datasets, or close variants, during
  pretraining. Treat its numbers as an upper bound on zero-shot skill.
- **Architecture differs from the paper:** every backbone here is decoder-only and causal, over
  context + horizon. Rasul et al. and V1 used encoder-decoders.
- **Hardware:** results are from Apple MPS and CPU, and the two give slightly different
  numbers. The CUDA-only backbones are wired up but untested: Gated DeltaNet, GLA and Mamba-2
  via the `flash-linear-attention` and `mamba-ssm` libraries.
- **Not run yet:** TimesFM-3, Timestral and TiRex adapters; the xLSTM backbone.

## What's next

1. **E4:** Chronos-2 as a frozen backbone with a trained flow head. Chronos-2 already wins on
   the marginals, so the open question is whether a learned head improves the *joint*
   distribution.
2. **The real 2026 efficiency comparison, on a CUDA GPU:** FlashAttention vs Gated DeltaNet vs
   Mamba-2 vs xLSTM.
3. Make flow matching work on Electricity: per-series robust scaling, and a velocity field that
   attends across series.
4. Add TimesFM-3 and Timestral, and check contamination.

The full plan, with research questions and sources, is in
[docs/research-plan.md](docs/research-plan.md).

---

## Reproduce

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[dev,data,reformer,fm]'   # add ,cuda on a Linux + NVIDIA box
pytest -q                                      # 16 tests
```

```bash
# one run (Rasul et al. defaults: context 24, lags 1/24/168, d_model 32, 40 epochs)
fflows-train --dataset electricity --backbone transformer --head maf --seed 0

# experiment grids: resumable, and several worker pools can share one grid
python scripts/run_grid.py v1_exp1 v1_exp2 --workers 4                       # V1 replication
python scripts/run_grid.py v2 v2b confirm10 --workers 3 --device cpu --threads 4 --reverse
python scripts/summarize.py runs/v1_exp1 runs/v1_exp2 runs/v2 --out results/summary.md

# memory / speed sweeps (no data needed)
python scripts/memory_sweep.py --models tmaf rmaf lsh_tmaf rmaf_full ssd lstm_maf \
    --contexts 24 48 96 144 192 --out results/memory_context_v1range.csv
python scripts/memory_sweep.py --models tmaf rmaf_full --layers 3 4 5 6 8 12 --contexts 24 \
    --out results/memory_layers.csv

# zero-shot Chronos-2 with a residual copula
python scripts/zero_shot_fm.py --dataset solar --models chronos2_mv --context 2048 --copula residual
```

| Grid | What it runs |
|---|---|
| `v1_exp1` | V1's main benchmark: 4 models × 2 datasets × 5 seeds |
| `v1_exp2` | Layer count × reversibility on Electricity, 20 fixed epochs |
| `v2`, `v2b` | Flow-matching and SSD variants, jitter, context 168, asinh (3 seeds) |
| `confirm10` | The best six models extended to seeds 0–9 |

Raw per-run outputs go to `runs/` (git-ignored). The aggregated tables are committed in
[`results/`](results/): `summary.md` has the 10-seed tables first, `summary.json` has one row
per run, and the memory sweeps are in `memory_*.csv`.

## Layout

```
src/fflows/
  data.py            GluonTS *_nips loaders (aligned by end time), synthetic data, window sampling
  model.py           FlowForecaster = causal backbone + emission head (generalises TMAF / RMAF)
  backbones/         transformer (SDPA) | lstm | ssd (pure-PyTorch Mamba-2-style) | reformer
                     | gated_deltanet, gla (fla, CUDA, untested) | mamba2 (CUDA, untested)
  heads/             maf (+BatchNorm, as pytorch-ts) | flow_matching | gaussian
  metrics.py         crps_sum (GluonTS-compatible), crps_marginal, energy_score, variogram_score
  copula.py          marginal quantiles -> joint samples (Gaussian / backtest-residual copula)
  profiling.py       allocator-based train-step memory, peak memory / time
  train.py           CLI: train + evaluate one config -> runs/<grid>/<name>/results.json
scripts/             run_grid.py, summarize.py, memory_sweep.py, zero_shot_fm.py
results/             committed result tables (markdown / JSON / CSV)
docs/                results write-up, V2 research plan, V1 summary, V1 thesis PDF
tests/               metrics, MADE masks, flow normalisation, causality, SSD vs recurrence, copula
```

## Docs

- [docs/results-2026-11.md](docs/results-2026-11.md): full results, with every table,
  diagnosis and caveat.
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
- Ansari et al. *Chronos-2.* Amazon, 2025 (`amazon/chronos-2` on Hugging Face).
- Dao, Gu. *Transformers are SSMs (Mamba-2).* ICML 2024.
  [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
- Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023.
  [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
