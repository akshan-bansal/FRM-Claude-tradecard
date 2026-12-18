# Field models, Step 2: Laplacian waves, run 2026-12-18

Frozen in `docs/FIELD_STEP2_WAVES_PREREG.md` and run once. Research only: nothing here feeds a gate, a sizer or an order.

**Verdict: FAIL** (primary graph only).

- not met: 1 wave IC interval above zero
- not met: 2 wave minus own_lag interval above zero
- met: 3 dispersion interval above zero
- not met: 4 wave minus free_ar2 lower end above -0.01

Data: 37 assets, 1460 closes 2020-08-31 to 2026-08-26; train returns 2020-09-01 to 2024-03-28 (875), test 2024-04-01 to 2026-08-26 (584). Zero-return cells (repeated closes): 680.

## Primary: raw graph, market mode removed

Graph: `raw`, 1 mode removed, floor 0.0. Laplacian symmetric True, PSD True, 1 connected component(s), eigenvalues 0.000 to 1.297; 257 of 666 pairs linked.

Fit: c = 1.5789 (cap not reached), r = 0.0347, crossover eigenvalue 0.990. Noise modes: 29 of 37. Coupling ||J||_2 = 1.082 (NOT contractive, refused).

| Forecast | Mean IC | 95% interval | Bars |
|---|---|---|---|
| wave | +0.0082 | [-0.0155, +0.0299] | 582 |
| free_ar2 | +0.0140 | [-0.0007, +0.0301] | 582 |
| own_lag | +0.0051 | [-0.0168, +0.0263] | 582 |
| diffusion t=1 (same graph) | +0.0058 | [-0.0185, +0.0294] | 582 |
| lag1_operator | +0.0133 | [-0.0040, +0.0279] | 582 |

| Paired difference | Mean | 95% interval | Bars |
|---|---|---|---|
| wave minus free_ar2 | -0.0058 | [-0.0268, +0.0125] | 582 |
| wave minus own_lag | +0.0031 | [-0.0154, +0.0197] | 582 |
| wave minus diffusion t=1 (same graph) | +0.0024 | [-0.0100, +0.0138] | 582 |
| wave minus lag1_operator | -0.0051 | [-0.0344, +0.0247] | 582 |

Dispersion Spearman: +0.4374 [+0.0685, +0.5891] over 583 test pairs.

Mode energy, mean share: low band train 0.618, test 0.555; high band train 0.098, test 0.134.

Interference (product coefficient, descriptive): interference on side 0 -0.0907 [-0.1954, +0.0635]; interference on side 1 -0.0784 [-0.1094, +0.0811]

| Mode | Eigenvalue | Wave freq | Free freq | Noise | Wave lag-1 pred | Test lag-1 |
|---|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | — | yes | +0.069 | -0.000 |
| 1 | 0.032 | 0.282 | 1.363 | no | +0.067 | +0.069 |
| 2 | 0.117 | 0.539 | — | yes | +0.059 | +0.025 |
| 3 | 0.395 | 0.992 | 1.050 | no | +0.038 | +0.000 |
| 4 | 0.525 | 1.144 | 1.425 | no | +0.029 | +0.120 |
| 5 | 0.721 | 1.341 | — | yes | +0.016 | +0.014 |
| 6 | 0.798 | 1.410 | — | yes | +0.011 | +0.004 |
| 7 | 0.856 | 1.461 | — | yes | +0.008 | -0.011 |
| 8 | 0.931 | 1.524 | — | yes | +0.003 | -0.010 |
| 9 | 0.966 | 1.552 | — | yes | +0.001 | +0.123 |
| 10 | 0.990 | 1.571 | — | yes | -0.000 | +0.070 |
| 11 | 1.010 | 1.587 | 1.534 | no | -0.001 | -0.047 |
| 12 | 1.027 | 1.600 | — | yes | -0.002 | +0.028 |
| 13 | 1.059 | 1.625 | — | yes | -0.004 | +0.019 |
| 14 | 1.075 | 1.637 | 3.142 | no | -0.005 | -0.015 |
| 15 | 1.087 | 1.646 | — | yes | -0.005 | +0.012 |
| 16 | 1.122 | 1.673 | — | yes | -0.007 | -0.044 |
| 17 | 1.125 | 1.675 | 1.519 | no | -0.007 | -0.124 |
| 18 | 1.143 | 1.688 | — | yes | -0.008 | +0.014 |
| 19 | 1.149 | 1.692 | — | yes | -0.008 | -0.021 |
| 20 | 1.163 | 1.703 | — | yes | -0.009 | +0.006 |
| 21 | 1.176 | 1.713 | — | yes | -0.010 | -0.022 |
| 22 | 1.181 | 1.716 | — | yes | -0.010 | -0.082 |
| 23 | 1.186 | 1.719 | — | yes | -0.010 | -0.086 |
| 24 | 1.197 | 1.728 | — | yes | -0.011 | +0.052 |
| 25 | 1.206 | 1.734 | — | yes | -0.011 | -0.104 |
| 26 | 1.217 | 1.742 | 1.731 | no | -0.012 | -0.124 |
| 27 | 1.227 | 1.749 | — | yes | -0.012 | -0.103 |
| 28 | 1.232 | 1.752 | — | yes | -0.013 | -0.028 |
| 29 | 1.239 | 1.758 | — | yes | -0.013 | -0.024 |
| 30 | 1.244 | 1.761 | — | yes | -0.013 | +0.003 |
| 31 | 1.248 | 1.764 | — | yes | -0.013 | +0.020 |
| 32 | 1.256 | 1.769 | — | yes | -0.014 | -0.040 |
| 33 | 1.261 | 1.773 | 3.142 | no | -0.014 | -0.014 |
| 34 | 1.268 | 1.778 | — | yes | -0.014 | -0.032 |
| 35 | 1.275 | 1.783 | — | yes | -0.015 | -0.024 |
| 36 | 1.297 | 1.798 | — | yes | -0.016 | +0.016 |

## Secondary (context, no pass bar): denoised graph, market mode removed

Graph: `denoised`, 1 mode removed, floor 0.0. Laplacian symmetric True, PSD True, 1 connected component(s), eigenvalues -0.000 to 1.266; 255 of 666 pairs linked.

Fit: c = 1.5819 (cap not reached), r = 0.0349, crossover eigenvalue 0.986. Noise modes: 27 of 37. Coupling ||J||_2 = 1.083 (NOT contractive, refused).

| Forecast | Mean IC | 95% interval | Bars |
|---|---|---|---|
| wave | +0.0080 | [-0.0157, +0.0295] | 582 |
| free_ar2 | +0.0126 | [-0.0067, +0.0310] | 582 |
| own_lag | +0.0051 | [-0.0168, +0.0263] | 582 |
| diffusion t=1 (same graph) | +0.0055 | [-0.0189, +0.0290] | 582 |
| lag1_operator | +0.0133 | [-0.0040, +0.0279] | 582 |

| Paired difference | Mean | 95% interval | Bars |
|---|---|---|---|
| wave minus free_ar2 | -0.0046 | [-0.0285, +0.0178] | 582 |
| wave minus own_lag | +0.0029 | [-0.0167, +0.0208] | 582 |
| wave minus diffusion t=1 (same graph) | +0.0025 | [-0.0105, +0.0148] | 582 |
| wave minus lag1_operator | -0.0053 | [-0.0352, +0.0237] | 582 |

Dispersion Spearman: +0.2774 [+0.0280, +0.4275] over 583 test pairs.

Mode energy, mean share: low band train 0.627, test 0.571; high band train 0.139, test 0.189.

Interference (product coefficient, descriptive): interference on side 0 -0.0907 [-0.1954, +0.0635]; interference on side 1 -0.0784 [-0.1094, +0.0811]

| Mode | Eigenvalue | Wave freq | Free freq | Noise | Wave lag-1 pred | Test lag-1 |
|---|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | — | yes | +0.070 | +0.000 |
| 1 | 0.040 | 0.318 | 1.375 | no | +0.066 | +0.068 |
| 2 | 0.127 | 0.564 | — | yes | +0.059 | +0.026 |
| 3 | 0.370 | 0.963 | 1.229 | no | +0.040 | -0.018 |
| 4 | 0.484 | 1.101 | 1.401 | no | +0.032 | +0.115 |
| 5 | 0.719 | 1.341 | — | yes | +0.016 | -0.008 |
| 6 | 0.798 | 1.413 | — | yes | +0.011 | -0.011 |
| 7 | 0.880 | 1.484 | — | yes | +0.006 | -0.016 |
| 8 | 0.955 | 1.546 | — | yes | +0.002 | -0.037 |
| 9 | 0.989 | 1.573 | 1.519 | no | -0.000 | +0.109 |
| 10 | 1.006 | 1.586 | — | yes | -0.001 | +0.135 |
| 11 | 1.064 | 1.632 | — | yes | -0.004 | -0.016 |
| 12 | 1.104 | 1.662 | — | yes | -0.006 | +0.011 |
| 13 | 1.116 | 1.671 | — | yes | -0.007 | -0.040 |
| 14 | 1.127 | 1.680 | — | yes | -0.008 | -0.155 |
| 15 | 1.135 | 1.685 | — | yes | -0.008 | +0.052 |
| 16 | 1.136 | 1.686 | — | yes | -0.008 | +0.004 |
| 17 | 1.138 | 1.688 | — | yes | -0.008 | -0.045 |
| 18 | 1.143 | 1.691 | — | yes | -0.008 | -0.021 |
| 19 | 1.146 | 1.694 | 0.000 | no | -0.009 | +0.038 |
| 20 | 1.156 | 1.701 | — | yes | -0.009 | -0.001 |
| 21 | 1.160 | 1.704 | — | yes | -0.009 | -0.041 |
| 22 | 1.162 | 1.705 | 1.351 | no | -0.009 | -0.073 |
| 23 | 1.178 | 1.717 | 1.663 | no | -0.010 | -0.137 |
| 24 | 1.180 | 1.718 | — | yes | -0.010 | -0.030 |
| 25 | 1.189 | 1.725 | 3.142 | no | -0.011 | -0.055 |
| 26 | 1.192 | 1.727 | 1.696 | no | -0.011 | -0.053 |
| 27 | 1.202 | 1.734 | — | yes | -0.011 | -0.005 |
| 28 | 1.206 | 1.737 | — | yes | -0.012 | +0.092 |
| 29 | 1.218 | 1.746 | — | yes | -0.012 | -0.027 |
| 30 | 1.219 | 1.746 | — | yes | -0.012 | -0.032 |
| 31 | 1.225 | 1.751 | — | yes | -0.012 | +0.050 |
| 32 | 1.229 | 1.753 | — | yes | -0.013 | +0.030 |
| 33 | 1.233 | 1.757 | — | yes | -0.013 | -0.037 |
| 34 | 1.252 | 1.770 | — | yes | -0.014 | -0.149 |
| 35 | 1.256 | 1.773 | — | yes | -0.014 | +0.017 |
| 36 | 1.266 | 1.780 | 1.732 | no | -0.014 | -0.013 |

## Hashes at run start (SHA-256, carriage returns stripped)

- `docs/FIELD_STEP2_WAVES_PREREG.md`: `eaabf5027ee517a937c97ff0a92abe59ddd3a89b48b6d2ca98420fc8b3657ee6`
- `src/trading_live_claude/analysis/laplacian_waves.py`: `236bb436eed2a41fdce111838dd1fa9811e93631bacf9acbf66ac145ca7408cd`
- `scripts/field_step2_waves.py`: `88e27b9f4d1bf7cdb36409426600c1808f2b6a2ad5596ba661660bcdf2f5fcb3`
