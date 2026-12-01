| # | dataset | metric | A | B | n | mean A | mean B | Δ = A − B [95% CI] | P(A better) | perm p | Holm p | TOST p | MDE (80%) | verdict | window-paired Δ [95% CI], wins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solar | energy_score_path | hz_fm_asinh | tmaf_es | 10/10 | 30.7165 | 28.3761 | 2.3404 [-0.2933, 5.1590] | 0.041 | 0.1300 | 0.5199 | – | 4.1156 | unresolved | 2.3404 [-6.5645, 11.3757], 4/7 |
| 2 | solar | variogram_temporal | hz_fm_asinh | tmaf_es | 10/10 | 0.1531 | 0.1100 | 0.0431 [0.0247, 0.0624] | 0.000 | 0.0005 | 0.0024 | – | 0.0284 | **B better** | 0.0431 [-0.0023, 0.1009], 1/7 |
| 3 | solar | energy_score_path | hz_fm_asinh | tmaf_jit | 10/10 | 30.7165 | 32.8188 | -2.1023 [-5.3240, 1.1755] | 0.894 | 0.2431 | 0.7221 | – | 4.8660 | unresolved | -2.1023 [-10.4705, 6.9890], 4/7 |
| 4 | solar | variogram_temporal | hz_fm_asinh | tmaf_jit | 10/10 | 0.1531 | 0.1494 | 0.0037 [-0.0203, 0.0278] | 0.376 | 0.7793 | 0.7793 | – | 0.0362 | unresolved | 0.0037 [-0.0492, 0.0638], 4/7 |
| 5 | electricity | energy_score_path | hz_fm_asinh | tmaf_jit | 10/10 | 62.9723 | 79.0314 | -16.0591 [-39.8937, 3.2458] | 0.939 | 0.2407 | 0.7221 | – | 32.7131 | unresolved | -16.0591 [-57.5290, 6.9287], 4/7 |
| 6 | electricity | variogram_temporal | hz_fm_asinh | tmaf_jit | 10/10 | 0.0947 | 0.1523 | -0.0576 [-0.0913, -0.0324] | 1.000 | 0.0000 | 0.0001 | – | 0.0441 | **A better** | -0.0576 [-0.1116, -0.0281], 7/7 |
| 7 | electricity | energy_score_path | hz_fm_asinh | tmaf_es | 10/10 | 62.9723 | 228.9839 | -166.0116 [-220.9779, -117.5258] | 1.000 | 0.0000 | 0.0001 | – | 78.7304 | **A better** | -166.0116 [-274.9895, -94.6645], 7/7 |
| 8 | electricity | variogram_temporal | hz_fm_asinh | tmaf_es | 10/10 | 0.0947 | 0.4332 | -0.3385 [-0.4353, -0.2543] | 1.000 | 0.0000 | 0.0001 | – | 0.1373 | **A better** | -0.3385 [-0.5282, -0.2111], 7/7 |

Holm family: the 8 superiority comparisons above. Excluded non-finite runs: 0. Lower is better for every metric.
