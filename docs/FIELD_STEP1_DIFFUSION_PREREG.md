# Field models, Step 1: graph diffusion. Pre-registration (FROZEN 2026-12-17)

Status: **frozen 2026-12-17, before the first look.** The user approved the proposed values below
by asking for the run on the test bars ("Start with step 1 on the test bars, assess whether the
diffusion forecast beats both baselines with its whole interval above zero"). It could not be committed
first, because the repo is mid-merge (`UU` files); the run report records the SHA-256 of this file and
of the code as they stood when the run started, so a later edit to either shows. No constant changes on
these 720 bars from here on: any change is a new pre-registration on fresh data. Code: `src/trading_live_claude/analysis/graph_diffusion.py`; tests:
`tests/test_graph_diffusion.py` (planted effect recovered, pure noise gives nothing, no lookahead).

Research only. Nothing here places, sizes or gates an order; the Router and runners never import it.

## Question

Does a shock diffused over the asset correlation graph predict next-bar cross-asset returns better
than the raw lag-1 cross-correlation operator, or than own-lag persistence alone?

## Model (fixed in code)

- Graph weights: positive part of the training correlation above `floor`, zero diagonal.
- `L = I - D^(-1/2) W D^(-1/2)`; `K(t) = exp(-tL)`.
- Forecast for bar tau+1 at tau: `gain * z_tau K(t)`, where `z` is standardised with training mean and
  std, and `gain` is one scalar fitted by least squares on the training window.
- Score: per-bar cross-sectional Pearson correlation (IC) between forecast and realised next bar.
  Interval: moving-block bootstrap of the mean, 95%.

## Frozen values

| Item | Proposed | Why |
|---|---|---|
| Universe | the 19-asset crypto basket, daily bars, from `reports/rmt_lstm_crypto_2026-09-21/panel.parquet` | no session gaps; the basket the RMT work already used, already on disk |
| Window | the panel's 720 bars (2024-10-01 to 2026-09-20); train on the first 432, test on the last 288, one split | just under 2 years, so the report must flag overfitting risk |
| Graph source (primary) | `denoised` (Marchenko-Pastur), `floor = 0.0` | raw is the secondary run |
| Primary t | `1.0` | one pre-registered primary; the rest are context |
| Secondary t grid | `0.5, 2.0, 4.0` | read with `n_trials = 4` in mind |
| Block length | 10 bars | about two weeks of daily bars |
| Bootstrap | 2000 draws, seed 0 | |
| Baselines | `lag1_operator` (N*N numbers, fitted on train), `own_lag` (t = 0) | |

## Pass bar

All three, on the primary t only:

1. Paired mean IC difference against `lag1_operator` is above zero with its whole interval above zero.
2. Paired mean IC difference against `own_lag` is above zero with its whole interval above zero.
3. Mean IC of the diffusion forecast is above zero with its interval above zero.

Anything else is a fail, and is recorded as one. A secondary t that passes while the primary fails is
**not** a pass; it is a lead for a new pre-registration on fresh data.

## Reading it honestly

- With 19 assets the lag-1 operator has 361 free numbers against the diffusion's two. Beating it is
  not expected on a thin sample, and losing to it is not evidence against diffusion, only against this
  graph. Say so in the report either way.
- A correlation graph with a strong market mode is nearly complete, so diffusion mostly smooths toward
  the market factor. A variant that removes the first eigenmode before building the graph is a **new**
  pre-registration, not a tweak to this one.
- The half-life per symbol (`spread_half_life`) is descriptive only and carries no pass bar.
- Do not feed any result into a gate or a sizer. Promotion path: shadow 12+ weeks, the §17 gate, then
  your approval.

## Exact definitions (frozen with the values above)

- Closes: the 19 `close` columns of the panel, 720 daily bars, 2024-10-01 to 2026-09-20, no gaps.
- Returns: `r_b = log(C_b / C_(b-1))` for bars b = 1..719 (719 rows).
- Split: training is bars 1..431 (431 returns, the first 432 closes); test is bars 432..719 (288
  returns). Nothing from bar 432 on is fitted: not the graph, not the mean and std, not the gain, not the
  lag-1 operator.
- Scored pairs: (tau, tau+1) with both inside the test bars: 287 pairs. The pair across the split is not
  scored.
- Run: `evaluate_diffusion(returns, split=431, t_grid=(1.0, 0.5, 2.0, 4.0), source="denoised",
  floor=0.0, block=10, n_boot=2000, seed=0)` for the primary, the same with `source="raw"` for the
  secondary. Verdict from the primary's t = 1 rows only.
- Run once: the script refuses to write over an existing report.

## What it takes to run

Hourly bars are not on disk: Kraken's public OHLC endpoint returns at most 720 bars per interval, so
the panel is 720 daily bars, and 720 hourly bars would be only 30 days. Two years of hourly bars needs
another source and its own pre-registration. `fit_rmt` needs more bars than assets: 432 training bars
against 19 assets clears that. The run script (read the panel's `close` columns, take log returns, call
`evaluate_diffusion`, write the report under `reports/field_models/`) is not written yet and is the
next small piece.
