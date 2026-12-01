| # | dataset | metric | A | B | n | mean A | mean B | Δ = A − B [95% CI] | P(A better) | perm p | Holm p | TOST p | MDE (80%) | verdict | window-paired Δ [95% CI], wins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | electricity | crps_sum | tmaf_jit | tmaf | 10/10 | 0.0304 | 0.0357 | -0.0053 [-0.0137, 0.0029] | 0.900 | 0.2461 | 1.0000 | – | 0.0124 | unresolved | – (no per-window scores) |
| 2 | solar | crps_sum | ssd_fm | tmaf_fm | 10/10 | 0.3379 | 0.3546 | -0.0167 [-0.0720, 0.0361] | 0.732 | 0.5746 | 1.0000 | – | 0.0813 | unresolved | – (no per-window scores) |
| 3 | solar | crps_sum | tmaf_fm_asinh | tmaf_fm | 10/10 | 0.3354 | 0.3546 | -0.0192 [-0.0914, 0.0648] | 0.700 | 0.6707 | 1.0000 | – | 0.1191 | unresolved | – (no per-window scores) |
| 4 | solar | crps_sum | tmaf_fm | tmaf_jit | 10/10 | 0.3546 | 0.3773 | -0.0227 [-0.0767, 0.0334] | 0.791 | 0.4561 | 1.0000 | – | 0.0835 | unresolved | – (no per-window scores) |
| 5 | solar | crps_sum | ssd_fm | tmaf_jit | 10/10 | 0.3379 | 0.3773 | -0.0394 [-0.0892, 0.0126] | 0.933 | 0.1730 | 1.0000 | – | 0.0774 | unresolved | – (no per-window scores) |
| 6 | solar | crps_sum | tmaf_es | tmaf_fm | 10/10 | 0.2771 | 0.3546 | -0.0775 [-0.1309, -0.0287] | 0.999 | 0.0089 | 0.0801 | – | 0.0776 | unresolved | – (no per-window scores) |
| 7 | solar | crps_sum | tmaf_es | ssd_fm | 10/10 | 0.2771 | 0.3379 | -0.0608 [-0.1095, -0.0152] | 0.997 | 0.0228 | 0.1826 | – | 0.0710 | unresolved | – (no per-window scores) |
| 8 | solar | crps_sum | tmaf_es | tmaf_jit | 10/10 | 0.2771 | 0.3773 | -0.1002 [-0.1487, -0.0523] | 1.000 | 0.0012 | 0.0120 | – | 0.0735 | **A better** | – (no per-window scores) |
| 9 | solar | crps_sum | tmaf_es | tmaf_fm_asinh | 10/10 | 0.2771 | 0.3354 | -0.0583 [-0.1388, 0.0081] | 0.951 | 0.1764 | 1.0000 | – | 0.1124 | unresolved | – (no per-window scores) |
| 10 | solar | variogram_score | hz_fm_asinh | tmaf_jit | 10/10 | 0.0758 | 0.0913 | -0.0155 [-0.0230, -0.0082] | 1.000 | 0.0004 | 0.0042 | – | 0.0111 | **A better** | – (no per-window scores) |
| 11 | solar | variogram_score | hz_fm_asinh | tmaf_es | 10/10 | 0.0758 | 0.0973 | -0.0215 [-0.0286, -0.0145] | 1.000 | 0.0000 | 0.0004 | – | 0.0108 | **A better** | – (no per-window scores) |
| 12 | electricity | variogram_score | hz_fm_asinh | tmaf_jit | 10/10 | 0.0998 | 0.1452 | -0.0454 [-0.0736, -0.0236] | 1.000 | 0.0001 | 0.0008 | – | 0.0380 | **A better** | – (no per-window scores) |
| 13 | electricity | energy_score | hz_fm_asinh | tmaf_jit | 10/10 | 11.2787 | 11.8371 | -0.5585 [-2.3437, 1.2101] | 0.732 | 0.5604 | 1.0000 | – | 2.6438 | unresolved | – (no per-window scores) |
| 14 | electricity | crps_sum | hz_fm_asinh | tmaf_jit | 10/10 | 0.0311 | 0.0304 | 0.0006966 [-0.0044, 0.0049] | 0.365 | 0.8111 | – | 0.2120 | 0.0071 | not shown equivalent (±0.003) | – (no per-window scores) |

Holm family: the 13 superiority comparisons above. Excluded non-finite runs: 0. Lower is better for every metric.
