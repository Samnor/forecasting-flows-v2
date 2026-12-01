| # | dataset | metric | A | B | n | mean A | mean B | Δ = A − B [95% CI] | P(A better) | perm p | Holm p | TOST p | MDE (80%) | verdict | window-paired Δ [95% CI], wins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | solar | crps_sum | tmaf_es+gate7 | tmaf_es | 10/10 | 0.2762 | 0.2771 | -0.00092 [-0.0011, -0.0006997] | 1.000 | 0.0020 | 0.0234 | – | 0.0003235 | **A better**, A better in 10/10 seeds | -0.00092 [-0.0013, -0.000649], 7/7 |
| 2 | solar | crps_sum | tmaf_fm+gate7 | tmaf_fm | 10/10 | 0.3489 | 0.3546 | -0.0057 [-0.0077, -0.0039] | 1.000 | 0.0020 | 0.0234 | – | 0.0029 | **A better**, A better in 10/10 seeds | -0.0057 [-0.0090, -0.0034], 7/7 |
| 3 | solar | crps_sum | tmaf_fm_asinh+gate7 | tmaf_fm_asinh | 10/10 | 0.3329 | 0.3354 | -0.0025 [-0.0036, -0.0016] | 1.000 | 0.0020 | 0.0234 | – | 0.0015 | **A better**, A better in 10/10 seeds | -0.0025 [-0.0042, -0.0015], 7/7 |
| 4 | solar | crps_sum | ssd_fm+gate7 | ssd_fm | 10/10 | 0.3343 | 0.3379 | -0.0036 [-0.0047, -0.0027] | 1.000 | 0.0020 | 0.0234 | – | 0.0015 | **A better**, A better in 10/10 seeds | -0.0036 [-0.0055, -0.0025], 7/7 |
| 5 | solar | crps_sum | tmaf_jit+gate7 | tmaf_jit | 10/10 | 0.3754 | 0.3773 | -0.0019 [-0.0026, -0.0013] | 1.000 | 0.0020 | 0.0234 | – | 0.0010 | **A better**, A better in 10/10 seeds | -0.0019 [-0.0036, -0.0011], 7/7 |
| 6 | solar | crps_sum | hz_fm_asinh+gate7 | hz_fm_asinh | 10/10 | 0.3646 | 0.3782 | -0.0136 [-0.0164, -0.0113] | 1.000 | 0.0020 | 0.0234 | – | 0.0039 | **A better**, A better in 10/10 seeds | -0.0136 [-0.0200, -0.0095], 7/7 |
| 7 | solar | energy_score_path | tmaf_es+gate7 | tmaf_es | 10/10 | 28.3749 | 28.3761 | -0.0012 [-0.0019, -0.0005167] | 1.000 | 0.0020 | 0.0234 | – | 0.0010 | **A better**, A better in 10/10 seeds | -0.0012 [-0.0026, -0.0001183], 6/7 |
| 8 | solar | energy_score_path | tmaf_fm+gate7 | tmaf_fm | 10/10 | 32.6411 | 32.6347 | 0.0064 [-0.0075, 0.0189] | 0.176 | 0.3789 | 0.4746 | – | 0.0200 | unresolved, A better in 3/10 seeds | 0.0064 [-0.0160, 0.0358], 3/7 |
| 9 | solar | energy_score_path | tmaf_fm_asinh+gate7 | tmaf_fm_asinh | 10/10 | 31.4471 | 31.4422 | 0.0049 [-0.0008983, 0.0105] | 0.046 | 0.1621 | 0.4746 | – | 0.0085 | unresolved, A better in 2/10 seeds | 0.0049 [-0.0133, 0.0233], 4/7 |
| 10 | solar | energy_score_path | ssd_fm+gate7 | ssd_fm | 10/10 | 31.8686 | 31.8551 | 0.0135 [-0.0022, 0.0310] | 0.050 | 0.1582 | 0.4746 | – | 0.0251 | unresolved, A better in 2/10 seeds | 0.0135 [-0.0095, 0.0410], 2/7 |
| 11 | solar | energy_score_path | tmaf_jit+gate7 | tmaf_jit | 10/10 | 32.8364 | 32.8188 | 0.0176 [0.0099, 0.0228] | 0.000 | 0.0059 | 0.0234 | – | 0.0102 | **B better**, A better in 1/10 seeds | 0.0176 [-0.0091, 0.0476], 3/7 |
| 12 | solar | energy_score_path | hz_fm_asinh+gate7 | hz_fm_asinh | 10/10 | 30.6880 | 30.7165 | -0.0284 [-0.0514, -0.0119] | 1.000 | 0.0039 | 0.0234 | – | 0.0305 | **A better**, A better in 9/10 seeds | -0.0284 [-0.0796, -0.0020], 5/7 |

Holm family: the 12 superiority comparisons above. Excluded non-finite runs: 0. Lower is better for every metric.
