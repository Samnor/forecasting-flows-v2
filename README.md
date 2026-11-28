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
uv pip install -e '.[dev]'
pytest -q
```

```bash
# smoke run on synthetic data (no downloads)
fflows-train --dataset synthetic --backbone transformer --head maf --epochs 2 --batches-per-epoch 20

# E0 on real data (downloads GluonTS electricity_nips / solar_nips on first use)
uv pip install -e '.[data]'
fflows-train --dataset electricity --backbone lstm --head maf --seed 0

# E1 memory sweep (peak memory needs CUDA; fla/mamba backbones need '.[cuda]')
python scripts/memory_sweep.py --backbones transformer lstm --contexts 48 192 768 3072
```

## Layout

```
src/fflows/
  data.py            GluonTS *_nips loaders, synthetic generator, window sampling
  model.py           FlowForecaster = causal backbone + emission head (generalises TMAF/RMAF)
  backbones/         transformer (SDPA) | lstm | gated_deltanet, gla, deltanet (fla) | mamba2 | reformer | xlstm (TODO)
  heads/             maf | flow_matching | gaussian
  metrics.py         crps_sum (GluonTS-compatible), crps_marginal, energy_score, variogram_score
  copula.py          marginal quantiles -> joint samples (for FM baselines)
  profiling.py       peak memory / time / energy
  train.py           CLI: train + eval one config -> runs/<name>/results.json
scripts/
  memory_sweep.py    E1
  zero_shot_fm.py    E3 (adapters TODO)
docs/                V1 summary, V2 plan, V1 thesis PDF
```

## Status

| Piece | State |
|---|---|
| Transformer / LSTM backbones, MAF / flow-matching / Gaussian heads, metrics, copula, training CLI | implemented, tested on CPU |
| Reformer backbone | implemented (`.[reformer]`), smoke-tested on MPS via the memory sweep |
| Gated DeltaNet / GLA / Mamba-2 wrappers | written against library APIs, **untested** (needs CUDA) |
| xLSTM backbone, FM adapters (E3), E4 | TODO |
