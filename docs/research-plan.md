# V2 research plan: conditioned-flow forecasting with the 2026 state of the art

**Status, 30 Nov 2026.** E0 and E2 are done, E1 is done on the Mac (CUDA part open), E3 has
Chronos-2 only, and E4 is not started. Results: [results-2026-11.md](results-2026-11.md).
What to try next, from the literature: [improvements-2026-11.md](improvements-2026-11.md) and
[experiment-ideas-2026-11.md](experiment-ideas-2026-11.md); without new training:
[next-experiments-2026-12.md](next-experiments-2026-12.md). Why published numbers differ from
ours: [replication-gap-2026-12.md](replication-gap-2026-12.md).
What V1 did: [v1-summary.md](v1-summary.md).

## 1. What changed between 2022 and 2026

### Attention cost

- **V1 premise:** Transformer attention costs O(N²) memory, so approximations like LSH
  (Reformer) are needed.
- **2026:** IO-aware exact attention (FlashAttention 2/3, via PyTorch
  `scaled_dot_product_attention`) never materialises the N×N matrix. Memory is about linear in
  N; time is still quadratic.
- **For V2:** the baseline to beat is exact attention with fused kernels, not naive attention.
  V1's memory comparison should be rerun on that baseline.

### Efficient backbones

- **V1 premise:** efficient transformers (Reformer, Performer, Linear Transformer).
- **2026:** approximate-attention transformers mostly lost out. The subquadratic models that
  took over are gated linear-recurrent ones: Mamba-2, Gated DeltaNet, GLA and xLSTM, all with
  mature Triton/CUDA kernels (`flash-linear-attention`, `mamba-ssm`). A 2026 comparison finds
  xLSTM ahead in most settings, with Gated DeltaNet often second [6].
- **For V2:** E1 compares SDPA-Transformer, Gated DeltaNet, Mamba-2 and xLSTM, with the
  Reformer kept as the V1 reference.

### Task-specific models vs foundation models

- **V1 premise:** small task-specific models trained per dataset. TMAF was state of the art on
  Solar and Electricity.
- **2026:** zero-shot time-series foundation models dominate the benchmarks (GIFT-Eval,
  fev-bench, TIME):
  - TimesFM-3 (Aug 2026, 330M, multivariate, 9 quantiles) [1];
  - Timestral (Oct 2026, 5M–209M, open weights, 21 quantiles) [2];
  - Chronos-2 (group attention over related series) [3];
  - TiRex / TiRex-2 (xLSTM-based).
- **For V2:** E3 asks whether a small trained conditioned flow still wins, especially on *joint*
  multivariate metrics, which quantile-only foundation models don't target directly.

### Emission models

- **V1 premise:** normalizing flows (MAF, Real-NVP) as the emission model.
- **2026:** flow-matching and diffusion heads are now standard for generative forecasting
  [7, 8]. Some 2025–26 work still finds classic flow heads competitive as lightweight heads
  (FLAME's own ablation [9]).
- **For V2:** E2 compares MAF, flow matching and a Gaussian head on quality *and* sampling
  cost. Round 2 added an energy-score head and a whole-horizon model.

### Metrics

- **V1 premise:** CRPS-sum as the headline metric.
- **2026:** CRPS-sum is known to discriminate poorly between methods. Leaderboard *resolution*
  is now its own research topic: a Nov 2026 paper finds GIFT-Eval's resolution is about 6.8
  rank places, against a median neighbour gap of 0.91 [4].
- **For V2:** report energy and variogram scores, all seeds, and CIs. Only claim wins that are
  larger than the noise.

## 2. Research questions

- **RQ1 (V1's question, asked again):** With 2026 kernels, which causal backbone gives the best
  memory, speed and energy for a conditioned-flow forecaster at equal forecast quality? At what
  context length does a linear-recurrent backbone overtake FlashAttention?
- **RQ2:** Does a flow-matching head match or beat MAF on joint metrics, and how much does it cut
  sampling cost? MAF sampling needs N sequential passes per step (370 for Electricity);
  flow-matching sampling needs a fixed number of ODE steps.
- **RQ3:** On the V1 benchmarks, do zero-shot 2026 foundation models (with their marginals
  coupled by a copula) beat a small trained conditioned flow? What does that comparison look
  like once pretraining contamination is taken into account?
- **RQ4 (stretch):** A hybrid: a frozen foundation-model encoder (e.g. Timestral-5M/28M or
  Chronos-2) as the backbone, with a trained head for the cross-series joint distribution.

## 3. Experiments

All runs use ≥10 seeds, report every seed, and give bootstrap 95% CIs. Each run writes
`results.json` with its config, git revision, device, peak memory and time.

| ID | What | Where | Status |
|---|---|---|---|
| **E0** | Reproduce LSTM-MAF and Transformer-MAF on `solar_nips` and `electricity_nips`, and compare with Rasul et al. and V1 | Mac (MPS) | **Done, 28 Nov.** The faithful MAF is unstable; results §1–2 |
| **E1** | Backbone sweep: memory, step time and energy over backbones × context × N, then CRPS and energy score at feasible contexts | CUDA GPU for the fused kernels | **Mac part done** to context 6144 (results §3). CUDA kernels open |
| **E2** | Emission-head ablation on the best backbones | Mac or GPU | **Done to 10 seeds.** Energy-score head best on Solar; whole-horizon FM ties MAF on Electricity (results §4.2–4.4) |
| **E3** | Zero-shot foundation models on the same 7 test windows, marginals coupled by a copula, plus seasonal naive | Mac (CPU/MPS inference) | **Chronos-2 done**, best on both datasets (results §4.1). TimesFM-3 and Timestral open |
| **E4** | Frozen foundation-model backbone + trained joint head (RQ4) | GPU, or Mac with a small model | Not started |

Details:
- **E0** can optionally also run the original PyTorchTS TMAF, to separate codebase effects from
  model effects.
- **E1** grid: backbones {transformer (SDPA), gated_deltanet, gla, mamba2, xlstm, lstm,
  reformer} × context {48, 192, 768, 3072, 12288} × N {137, 370}, via
  `scripts/memory_sweep.py`. Real data caps context at a few thousand steps, so long-context
  *quality* needs a longer dataset (UCI Electricity at 15-min resolution, or LOTSA/GIFT-Eval
  pretraining series).
- **E2** heads: {maf, flow_matching, gaussian, energy}, flow-matching steps {4, 8, 32}, and the
  whole-horizon series-token model (`fflows/horizon.py`).
- **E3** models: {TimesFM-3, Timestral, Chronos-2, TiRex}, coupled with `fflows.copula`. Flag
  contamination: Electricity and Solar are in several pretraining corpora.

## 4. Design decisions (and deviations from V1)

- **Decoder-only causal backbone, not encoder-decoder.** Every 2026 subquadratic mixer is causal
  and has a recurrent form, so one interface covers all of them. TMAF's encoder-decoder is
  approximated by teacher forcing over context + horizon, as in LSTM-MAF and TimeGrad.
- **No PyTorchTS dependency.** It is effectively unmaintained. GluonTS is used only to download
  the exact `*_nips` datasets.
- **Metrics:** CRPS-sum matches GluonTS' `m_sum_mean_wQuantileLoss`, so numbers are comparable
  with V1 and Rasul et al. It is computed on the 19 quantiles 0.05–0.95 and aggregated over
  windows.
- **Stability:** Adam, grad-norm clip 1.0, soft-clamped MAF log-scales. Failures are recorded,
  not dropped.

## 5. Compute

- **Local (Apple M5 Pro, MPS):** tests, E0, E2, E3 inference.
- **NVIDIA GPU (needed for E1):** `pip install -e '.[cuda]'`. One modern 24–80 GB card is
  enough. Still to decide: a cloud rental or a university or work cluster.

## 6. Next steps

The prioritised list is in [results §6](results-2026-11.md#6-suggested-next-steps), and the
literature behind it in [improvements-2026-11.md](improvements-2026-11.md). Before writing
anything up, re-check the leaderboards: they move monthly, and self-reported claims disagree
with each other (e.g. Timestral's own ranking vs [4]).

## Sources

1. TimesFM-3, Google Research blog, 31 Aug 2026.
   <https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/>
2. Timestral, arXiv:2610.37585 (Oct 2026). <https://arxiv.org/html/2610.37585v1>
3. Chronos-2, fev-bench and GIFT-Eval context: GIFT-Eval, arXiv:2410.10393
   <https://arxiv.org/pdf/2410.10393>; foundation-model fine-tuning survey, arXiv:2607.23146
   <https://arxiv.org/pdf/2607.23146>.
4. *What a Forecasting Leaderboard Can Establish: Resolution Reporting for Zero-Shot
   Time-Series Models*, arXiv:2611.31619 (Nov 2026). <https://arxiv.org/html/2611.31619>
5. *Beyond Point Forecasts: A Survey on Probabilistic Forecasting for Time Series and
   Spatiotemporal Data*, arXiv:2609.13345. <https://arxiv.org/html/2609.13345v1>
6. *On Subquadratic Architectures: From Applications to Principles* (xLSTM vs Mamba-2 vs Gated
   DeltaNet), arXiv:2606.12364. <https://arxiv.org/html/2606.12364v1>
7. TSFlow, conditional flow matching with GP priors (ICLR 2025), arXiv:2410.03024.
   <https://arxiv.org/html/2410.03024v1>
8. *Probabilistic Forecasting via Autoregressive Flow Matching*, arXiv:2503.10375.
   <https://arxiv.org/html/2503.10375v2>
9. FLAME, arXiv:2512.14253. <https://arxiv.org/pdf/2512.14253>
10. DeMa, dual-path delay-aware Mamba for multivariate time series, arXiv:2601.05527.
    <https://arxiv.org/html/2601.05527v1>
11. Rasul et al., *Multivariate Probabilistic Time Series Forecasting via Conditioned
    Normalizing Flows*, arXiv:2002.06103. <https://arxiv.org/abs/2002.06103>

Note: the TimesFM-3 page and other 2026 claims are self-reported. Independent comparisons are
still sparse; see [4].
