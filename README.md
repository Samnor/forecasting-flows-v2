# forecasting-flows-v2

V2 of my KTH MSc thesis, [*Probabilistic Forecasting through Reformer Conditioned Normalizing
Flows*](https://kth.diva-portal.org/smash/record.jsf?pid=diva2:1643662) (2022), redone with
the 2026 state of the art.

V1 replaced the Transformer in Transformer-MAF (Rasul et al.) with a Reformer and found **no
efficiency gain**: 7–8× more memory, at context lengths under 200. V2 asks the same question with
2026 tools:

- **Backbones:** FlashAttention-backed Transformer vs Gated DeltaNet / GLA / Mamba-2 / xLSTM
  (Reformer kept as the V1 reference), with context swept up to 10⁴+.
- **Emission heads:** MAF vs flow matching vs a Gaussian control.
- **Baselines:** zero-shot foundation models (TimesFM-3, Timestral, Chronos-2, TiRex), with
  their quantiles coupled by a copula so joint metrics can be computed.
- **Evaluation:** CRPS-sum for comparability, plus marginal CRPS, energy score and variogram
  score. All seeds are reported, and memory is measured as peak.

Docs:
- [docs/v1-summary.md](docs/v1-summary.md): what V1 did and found, and what to fix.
- [docs/research-plan.md](docs/research-plan.md): the 2026 landscape, RQs, experiments E0–E4,
  and sources.

## Quickstart

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[dev,data,reformer,fm]'
pytest -q
```

```bash
# one run (Rasul et al. defaults: context 24, lags 1/24/168, d_model 32, 40 epochs)
fflows-train --dataset electricity --backbone transformer --head maf --seed 0

# named grids (resumable, parallel workers): V1 replication and V2 candidates
python scripts/run_grid.py v1_exp1 --workers 3
python scripts/run_grid.py v2 --workers 2
python scripts/summarize.py runs/v1_exp1 runs/v2 --out results/summary.md

# memory / speed sweeps (V1 Exp 2-3, extended); allocator-based, works on MPS and CUDA
python scripts/memory_sweep.py --models tmaf rmaf lsh_tmaf rmaf_full ssd --contexts 24 48 96 144 192 768

# zero-shot foundation model + copula
python scripts/zero_shot_fm.py --dataset solar --models chronos2_mv --context 2048 --copula gaussian
```

Results so far: [docs/results-2026-11.md](docs/results-2026-11.md).

## Layout

```
src/fflows/
  data.py            GluonTS *_nips loaders (aligned by end time), synthetic data, window sampling
  model.py           FlowForecaster = causal backbone + emission head (generalises TMAF/RMAF)
  backbones/         transformer (SDPA) | lstm | ssd (pure-PyTorch Mamba-2-style) | reformer
                     | gated_deltanet, gla, deltanet (fla, CUDA) | mamba2 (CUDA) | xlstm (TODO)
  heads/             maf (+BatchNorm, as pytorch-ts) | flow_matching | gaussian
  metrics.py         crps_sum (GluonTS-compatible), crps_marginal, energy_score, variogram_score
  copula.py          marginal quantiles -> joint samples (Gaussian / backtest-residual copula)
  profiling.py       allocator-based train-step memory, peak memory / time / energy
  train.py           CLI: train + eval one config -> runs/<grid>/<name>/results.json
scripts/
  run_grid.py        named experiment grids (V1 Exp 1-2 presets, V2 candidates)
  summarize.py       results tables (mean ± s.e., medians, failure counts)
  memory_sweep.py    memory / speed vs context length and layer count
  zero_shot_fm.py    Chronos-2 (uni / multivariate) + copula; TimesFM-3 / Timestral TODO
results/             small result files (CSV / JSON / markdown) committed with the code
docs/                V1 summary, V2 plan, results, V1 thesis PDF
```

## Status

| Piece | State |
|---|---|
| Transformer / LSTM / SSD / Reformer backbones, MAF / flow-matching / Gaussian heads, metrics, copulas, training CLI, grids | implemented, tested, used for the Nov 2026 results on Apple M5 Pro (MPS) |
| Chronos-2 zero-shot adapter | working (MPS) |
| Gated DeltaNet / GLA / Mamba-2 wrappers | written against library APIs, **untested** (needs CUDA) |
| xLSTM backbone, TimesFM-3 / Timestral adapters, E4 (FM backbone + flow head) | TODO |
