# V2 research plan: conditioned-flow forecasting with the 2026 state of the art

Status: Nov 2026. First results: [results-2026-11.md](results-2026-11.md). See [v1-summary.md](v1-summary.md) for what V1 did.

## 1. What changed between 2022 and 2026

| V1 premise (2021–22) | 2026 reality | Consequence for V2 |
|---|---|---|
| Transformer attention costs O(N²) memory, so approximations like LSH (Reformer) are needed | IO-aware exact attention (FlashAttention 2/3, via PyTorch `scaled_dot_product_attention`) never materialises the N×N matrix. Memory is ~linear in N; time is still quadratic | The baseline to beat is now **exact attention with fused kernels**, not naive attention. V1's memory comparison should be rerun on that baseline |
| Efficient transformers: Reformer, Performer, Linear Transformer | Approximate-attention transformers mostly lost out. The subquadratic models that took over are **gated linear-recurrent** ones: Mamba-2, Gated DeltaNet, GLA, xLSTM, all with mature Triton/CUDA kernels (`flash-linear-attention`, `mamba-ssm`). A 2026 comparison finds xLSTM ahead in most settings, with Gated DeltaNet often second [6] | E1 backbones: SDPA-Transformer vs Gated DeltaNet vs Mamba-2 vs xLSTM (Reformer kept as the V1 reference) |
| Small task-specific models trained per dataset (TMAF was SOTA on Solar/Electricity) | **Zero-shot time-series foundation models** dominate the benchmarks: TimesFM-3 (Aug 2026, 330M, multivariate, 9 quantiles) [1], Timestral (Oct 2026, 5M–209M, open weights, 21 quantiles) [2], Chronos-2 (group attention over related series) [3], TiRex / TiRex-2 (xLSTM-based). The benchmarks are GIFT-Eval, fev-bench and TIME | E3: does a small trained conditioned flow still win, especially on *joint* multivariate metrics, which quantile-only FMs don't target directly? |
| Normalizing flows (MAF, Real-NVP) as the emission model | **Flow matching** / diffusion heads are now standard for generative forecasting [7, 8]. Some 2025–26 work still finds classic NF heads competitive as lightweight heads (FLAME's own ablation [9]) | E2: MAF vs flow matching vs Gaussian head, scored on quality *and* sampling cost |
| CRPS-sum as the headline metric | CRPS-sum is known to discriminate poorly between methods. Leaderboard *resolution* is now its own research topic: a Nov 2026 paper finds GIFT-Eval's resolution is ~6.8 rank places against a median neighbour gap of 0.91 [4] | Report energy and variogram scores, all seeds, and CIs. Only claim wins that are larger than the noise |

## 2. Research questions

- **RQ1 (V1's question, asked again):** With 2026 kernels, which causal backbone gives the best
  memory, speed and energy for a conditioned-flow forecaster at equal forecast quality? At what
  context length does a linear-recurrent backbone overtake FlashAttention?
- **RQ2:** Does a flow-matching head match or beat MAF on joint metrics, and how much does it cut
  sampling cost? MAF sampling needs N sequential passes per step (370 for Electricity);
  flow-matching sampling needs a fixed number of ODE steps.
- **RQ3:** On the V1 benchmarks, do zero-shot 2026 FMs (with their marginals coupled by a
  copula) beat a small trained conditioned flow? What does that comparison look like once
  pretraining contamination is taken into account?
- **RQ4 (stretch):** Hybrid: a frozen FM encoder (e.g. Timestral-5M/28M) as the backbone, with a
  trained flow head for the cross-series joint distribution.

## 3. Experiments

All runs use ≥10 seeds, report every seed, and give bootstrap 95% CIs. Each run writes
`results.json` with its config, git rev, peak memory, time and energy.

| ID | What | Where | Status |
|---|---|---|---|
| **E0** | Reproduce LSTM-MAF and Transformer-MAF on `solar_nips` / `electricity_nips` in this codebase and compare with Rasul et al. and V1. Optional: also run the original PyTorchTS TMAF to separate codebase effects from model effects | Mac (MPS) is fine | **done (Nov 28)**: faithful MAF unstable; see results-2026-11.md §1–2 |
| **E1** | Backbone sweep {transformer (SDPA), gated_deltanet, gla, mamba2, xlstm, lstm, reformer} × context {48, 192, 768, 3072, 12288} × N {137, 370}. Peak memory, step time, energy (`scripts/memory_sweep.py`), then CRPS/ES at feasible contexts. Real data caps context at a few thousand steps, so long-context *quality* needs a longer dataset (UCI electricity at 15-min resolution, or LOTSA/GIFT-Eval pretrain series) | **CUDA GPU required** (fla, mamba kernels; peak-memory stats) | **Mac part done**: transformer/reformer/SSD/LSTM memory+speed to ctx 6144 (§3); CUDA kernels TODO |
| **E2** | Head ablation {maf, flow_matching, gaussian} on the best 1–2 backbones from E1, plus flow-matching steps {4, 8, 32} | Mac or GPU | **done to 10 seeds**: the energy-score head is significantly best on Solar (0.277); whole-horizon series-token FM ties MAF on Electricity with no failures (§4.2–4.4) |
| **E3** | Zero-shot FMs {TimesFM-3, Timestral, Chronos-2, TiRex} on the same 7 test windows, marginals coupled with a Gaussian copula (`fflows.copula`), plus seasonal-naive. Flag contamination: Electricity and Solar are in several pretraining corpora | Mac (CPU/MPS inference) | **Chronos-2 done**: best on both datasets (§4.1); TimesFM-3 / Timestral TODO |
| **E4** | Frozen FM backbone + trained flow head (RQ4) | GPU | not started |

## 4. Design decisions (and deviations from V1)

- **Decoder-only causal backbone, not encoder-decoder.** Every 2026 subquadratic mixer is causal
  and has a recurrent form, so one interface covers all of them. TMAF's encoder-decoder is
  approximated by teacher forcing over context+horizon, as in LSTM-MAF and TimeGrad. E0 checks
  that this doesn't cost accuracy.
- **No PyTorchTS dependency.** It is effectively unmaintained. GluonTS is used only to download
  the exact `*_nips` datasets.
- **Metrics:** CRPS-sum matches GluonTS' `m_sum_mean_wQuantileLoss`, so numbers are comparable
  with V1 and Rasul et al. They're computed on the 19 quantiles 0.05–0.95 and aggregated over
  windows.
- **Stability:** AdamW, grad-norm clip 1.0, soft-clamped MAF log-scales. Failures are recorded,
  not dropped.

## 5. Compute

- **Local (Apple M5 Pro, MPS):** tests, E0, E2 at small scale, E3 inference.
- **NVIDIA GPU (needed for E1):** `pip install -e '.[cuda]'`. One modern 24–80 GB card is enough.
  Decide between a cloud rental and a university or work cluster.

## 6. Immediate next steps

1. `pip install -e '.[data]'`, then run E0 on Electricity with the LSTM and Transformer
   backbones and the MAF head, and compare with Rasul et al.'s Table 2 (verify those numbers
   first).
2. On a CUDA box: `pytest`, then `scripts/memory_sweep.py` with the fla/mamba backbones. Fix the
   wrappers if the library APIs have moved.
3. Wire up the E3 adapters, starting with Timestral (small, CPU-friendly) and Chronos-2.
4. Re-check the leaderboards before writing anything up. They move monthly, and
   self-reported claims disagree with each other (e.g. Timestral's own ranking vs [4]).

## Sources

1. TimesFM-3, Google Research blog, 31 Aug 2026. <https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/>
2. Timestral, arXiv:2610.37585 (Oct 2026). <https://arxiv.org/html/2610.37585v1>
3. Chronos-2 / fev-bench / GIFT-Eval context: GIFT-Eval arXiv:2410.10393 <https://arxiv.org/pdf/2410.10393>. Foundation-model fine-tuning survey arXiv:2607.23146 <https://arxiv.org/pdf/2607.23146>
4. *What a Forecasting Leaderboard Can Establish: Resolution Reporting for Zero-Shot Time-Series Models*, arXiv:2611.31619 (Nov 2026). <https://arxiv.org/html/2611.31619>
5. *Beyond Point Forecasts: A Survey on Probabilistic Forecasting for Time Series and Spatiotemporal Data*, arXiv:2609.13345. <https://arxiv.org/html/2609.13345v1>
6. *On Subquadratic Architectures: From Applications to Principles* (xLSTM vs Mamba-2 vs Gated DeltaNet), arXiv:2606.12364. <https://arxiv.org/html/2606.12364v1>
7. TSFlow, conditional flow matching with GP priors (ICLR 2025), arXiv:2410.03024. <https://arxiv.org/html/2410.03024v1>
8. Probabilistic Forecasting via Autoregressive Flow Matching, arXiv:2503.10375. <https://arxiv.org/html/2503.10375v2>
9. FLAME, arXiv:2512.14253. <https://arxiv.org/pdf/2512.14253>
10. DeMa, dual-path delay-aware Mamba for multivariate TS, arXiv:2601.05527. <https://arxiv.org/html/2601.05527v1>
11. Rasul et al., *Multivariate Probabilistic Time Series Forecasting via Conditioned Normalizing Flows*, arXiv:2002.06103. <https://arxiv.org/abs/2002.06103>
12. TimesFM-3 page and other 2026 claims are self-reported. Independent comparisons are still
    sparse; see [4].
