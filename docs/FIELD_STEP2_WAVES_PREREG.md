# Field models, Step 2: Laplacian waves. Pre-registration (FROZEN 2026-12-18)

Status: **frozen 2026-12-18, before the first look.** The user chose the values below in session
(data: the equities panel; graph: raw correlation with one market mode removed; pass bar: four
conditions with a no-worse-than bar against the free per-mode AR(2); freeze, commit, then run once).
This file, the module and the run script are committed before the run, and the report records their
SHA-256 (line endings stripped, so a Windows checkout hashes the same). No constant changes on these bars
from here on: any change is a new pre-registration on fresh data.

Code: `src/trading_live_claude/analysis/laplacian_waves.py`, `scripts/field_step2_waves.py`,
`tests/test_laplacian_waves.py` (planted speed and damping recovered, planted wave pattern found, pure
noise gives nothing, no lookahead, a non-contractive coupling refused, planted interference found).

Research only. Nothing here places, sizes or gates an order; the Router and runners never import it.

## Question

Do the graph Laplacian's modes behave as waves, `u_tt = -c^2 L u`? That is, do smooth modes persist and
rough modes reverse in the order the dispersion relation `omega_k = c sqrt(lambda_k)` predicts, and does
the resulting 2-number forecast predict next-bar cross-asset returns?

## Model (fixed in code)

- Graph: the training correlation with its top eigencomponent removed and rescaled to a unit diagonal;
  weights are its positive part above `floor`, zero diagonal; `L = I - D^(-1/2) W D^(-1/2)`.
- Modes: `L = U Lambda U'`; amplitudes `a_k(tau) = u_k' z_tau`, `z` standardised with training mean and std.
- Wave forecast: `a_k(tau+1) = 2 r cos(c sqrt(lambda_k)) a_k(tau) - r^2 a_k(tau-1)`, mapped back by `U`.
  `c` in `[0, pi/sqrt(2)]` (no aliasing), `r` in `[0, 0.95]`, fitted jointly by least squares on the
  training bars over a 1441 x 951 grid, refined on a 21 x 21 grid around its best point.
- Score: per-bar cross-sectional Pearson correlation (IC) against the realised next bar; 95% moving-block
  bootstrap interval of the mean.
- Dispersion: Spearman rank correlation across modes between the wave's predicted lag-1 autocorrelation
  `phi1 / (1 - phi2)` and each mode's realised lag-1 autocorrelation on the test bars, with a 95%
  moving-block bootstrap interval over the test pairs.

## Frozen values

| Item | Value | Why |
|---|---|---|
| Universe | the 37 assets in `reports/rmt_lstm_equities_2026-09-21/panel.parquet` (`close`), daily | unused by this test family; on disk; no gaps |
| Window | 1,460 closes, 2020-08-31 to 2026-08-26; 1,459 log returns; train on the first 875, test on the last 584; one split | about 6 years in all, 2.3 years of test |
| Graph (primary) | `source="raw"`, `remove=1`, `floor=0.0` | the user's choice |
| Graph (secondary) | `source="denoised"`, `remove=1`, `floor=0.0` | context only, no pass bar |
| Block length | 10 bars | two trading weeks |
| Bootstrap | 2000 draws, seed 0 | |
| Baselines | own-lag (`z_tau`), free AR(2) per mode (`2N = 74` numbers) | |
| Context, no bar | diffusion `t = 1` on the same graph (gain fitted on train), lag-1 operator (`N*N`) | |

## Pass bar

All four, on the primary graph only:

1. Wave mean IC above zero, whole interval above zero.
2. Wave minus own-lag, paired: whole interval above zero.
3. Dispersion Spearman: whole interval above zero.
4. Wave minus free AR(2), paired: the interval's lower end above `-0.01` (no worse than the free model
   by more than 0.01 IC). On planted wave data the 2-number model ties the free one, so beating it is
   not the claim; not losing to it is.

Anything else is a fail and is recorded as one. The secondary graph passing while the primary fails is
**not** a pass; it is a lead for a new pre-registration on fresh data.

## Reported, no pass bar

- `c`, `r`, the crossover eigenvalue `(pi / 2c)^2`, and whether `c` sits on its cap (a fit at the cap
  means the data wanted faster waves than the anti-aliasing limit allows).
- Per mode: eigenvalue, wave frequency, free AR(2) frequency (complex-root angle, or 0 / pi for a real
  dominant root), and the noise flag (training lag-1 autocorrelation and lag-2 partial both inside
  `2 / sqrt(n)`). Noise modes are counted, never given a frequency in the text.
- Mode energy: mean low-band and high-band shares (a quarter of the modes each) on train and test.
- Coupling: `||J||_2` of the lag-1 cross-mode coupling left in the training residuals; a `J` that is not
  contractive is refused and never used.
- Interference: the product coefficient of each side's next-bar mean on both sides' means, sides from
  the graph's first non-zero mode (or largest component); an interval excluding zero is interference a
  linear wave field cannot represent.

## Reading it honestly

- Earlier work on this panel: the RMT-LSTM research (`reports/rmt_lstm_equities_2026-09-21/`) fitted
  correlation spectra on it, and TSX names in it fed the spectral VaR breach study. Neither fitted mode
  dynamics, frequencies or ICs. Whether the illustrative 2026-12-17 surfaces read this panel could not
  be checked. The panel is unused by this family's tests, not unseen by the repo.
- The panel mixes TSX and US listings; both close at 16:00 New York time, so the bars are synchronous.
- Six years of daily bars, so no under-two-years flag; the test still covers one regime path only.
- Do not feed any result into a gate or a sizer. Promotion path: shadow 12+ weeks, the §17 gate, then
  your approval.

## Exact definitions

- Returns: `r_b = log(C_b / C_(b-1))`, b = 1..1459. Training rows 0..874, test rows 875..1458.
- Scored pairs: (tau, tau+1) with tau-1, tau and tau+1 all in the test rows: 582 pairs, the same for
  every model.
- Closes are used as stored. Where Canadian and US holidays differ the panel may carry a repeated
  close (a zero return); these are left in, and the report counts them.
- Run: `evaluate_waves(returns, split=875, source="raw", remove=1, floor=0.0, block=10, n_boot=2000,
  seed=0)`, then the same with `source="denoised"`. Verdict from the primary only.
- Run once: the script refuses to write over an existing report.
