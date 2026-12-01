| # | dataset | metric | A | B | n | mean A | mean B | Δ = A − B [95% CI] | P(A better) | perm p | Holm p | TOST p | MDE (80%) | verdict | window-paired Δ [95% CI], wins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solar | energy_score_path | hz_fm_asinh | tmaf_es | 10/10 | 30.7280 | 28.3679 | 2.3602 [-0.2745, 5.1802] | 0.040 | 0.1268 | 0.3805 | – | 4.1152 | unresolved | 2.3602 [-6.5334, 11.4362], 4/7 |
| 2 | solar | variogram_temporal | hz_fm_asinh | tmaf_es | 10/10 | 0.1433 | 0.1079 | 0.0353 [0.0173, 0.0543] | 0.000 | 0.0021 | 0.0083 | – | 0.0279 | **B better** | 0.0353 [-0.0094, 0.0932], 1/7 |
| 3 | solar | energy_score_path | hz_fm_asinh | tmaf_jit | 10/10 | 30.7280 | 32.8521 | -2.1240 [-5.3440, 1.1557] | 0.897 | 0.2382 | 0.4764 | – | 4.8655 | unresolved | -2.1240 [-10.4792, 6.9670], 4/7 |
| 4 | solar | variogram_temporal | hz_fm_asinh | tmaf_jit | 10/10 | 0.1433 | 0.1418 | 0.0014 [-0.0221, 0.0250] | 0.447 | 0.9132 | 0.9132 | – | 0.0353 | unresolved | 0.0014 [-0.0521, 0.0623], 4/7 |
| 5 | electricity | energy_score_path | hz_fm_asinh | tmaf_jit | 10/10 | 37.6511 | 70.8461 | -33.1950 [-51.9336, -17.4517] | 1.000 | 0.0001 | 0.0005 | – | 26.0070 | **A better** | -33.1950 [-60.6640, -14.7151], 7/7 |
| 6 | electricity | variogram_temporal | hz_fm_asinh | tmaf_jit | 10/10 | 0.0471 | 0.0806 | -0.0335 [-0.0588, -0.0155] | 1.000 | 0.0002 | 0.0011 | – | 0.0336 | **A better** | -0.0335 [-0.0693, -0.0132], 7/7 |
| 7 | electricity | energy_score_path | hz_fm_asinh | tmaf_es | 10/10 | 37.6511 | 213.2409 | -175.5898 [-226.7231, -127.2632] | 1.000 | 0.0000 | 0.0001 | – | 75.8921 | **A better** | -175.5898 [-282.2222, -105.6900], 7/7 |
| 8 | electricity | variogram_temporal | hz_fm_asinh | tmaf_es | 10/10 | 0.0471 | 0.2022 | -0.1551 [-0.1976, -0.1157] | 1.000 | 0.0000 | 0.0001 | – | 0.0622 | **A better** | -0.1551 [-0.2438, -0.0934], 7/7 |

Holm family: the 8 superiority comparisons above. Excluded non-finite runs: 0. Lower is better for every metric.
