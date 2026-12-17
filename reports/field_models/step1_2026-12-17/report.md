# Field models, Step 1: graph diffusion. Result: **FAIL**

Run 2026-12-17 21:02 UTC, once, under the pre-registration frozen 2026-12-17 (`docs/FIELD_STEP1_DIFFUSION_PREREG.md`). Research only: nothing here feeds a gate, a sizer or an order, whatever the result.

## Verdict (primary: denoised graph, t = 1)

| Check | Mean | 95% interval | Passes |
|---|---|---|---|
| beats lag1_operator | +0.0239 | [-0.0177, +0.0736] | no |
| beats own_lag (t=0) | -0.0123 | [-0.0287, +0.0009] | no |
| IC above zero | +0.0177 | [-0.0205, +0.0533] | no |

All three must pass. Result: **FAIL**. Recorded as a fail. The constants are not re-tuned on these bars; a secondary t or the raw graph doing better is a lead for a new pre-registration on fresh data, not a pass.

**Overfitting risk: the window is 1.97 years (< 2).** One split, 287 scored pairs; read the intervals with that in mind.

## Data

- Panel: `reports/rmt_lstm_crypto_2026-09-21/panel.parquet`, 720 daily bars, 2024-10-01 to 2026-09-20, 19 assets.
- Training: bars 1..431 (431 returns). Test: bars 432..719 (288 returns, from 2025-12-07).
- Graph (denoised, training only): 1 connected component(s), symmetric True, PSD True, spectrum [-0.000, 1.082], 98% of asset pairs linked.

## Primary: denoised graph, every row

`n_trials = 4`: four t were looked at; only t = 1 decides.

| Row | Mean IC | 95% interval | Whole interval above 0 | Bars |
|---|---|---|---|---|
| diffusion t=1 | +0.0177 | [-0.0205, +0.0533] | no | 287 |
| diffusion t=0.5 | +0.0237 | [-0.0141, +0.0593] | no | 287 |
| diffusion t=2 | +0.0040 | [-0.0398, +0.0405] | no | 287 |
| diffusion t=4 | -0.0196 | [-0.0764, +0.0274] | no | 287 |
| lag1_operator | -0.0062 | [-0.0425, +0.0213] | no | 287 |
| own_lag (t=0) | +0.0300 | [-0.0073, +0.0664] | no | 287 |

Paired differences (diffusion minus baseline, per bar):

| Row | Mean IC | 95% interval | Whole interval above 0 | Bars |
|---|---|---|---|---|
| t=1 minus lag1_operator | +0.0239 | [-0.0177, +0.0736] | no | 287 |
| t=1 minus own_lag (t=0) | -0.0123 | [-0.0287, +0.0009] | no | 287 |
| t=0.5 minus lag1_operator | +0.0298 | [-0.0125, +0.0820] | no | 287 |
| t=0.5 minus own_lag (t=0) | -0.0063 | [-0.0137, -0.0007] | below | 287 |
| t=2 minus lag1_operator | +0.0102 | [-0.0295, +0.0538] | no | 287 |
| t=2 minus own_lag (t=0) | -0.0259 | [-0.0659, +0.0080] | no | 287 |
| t=4 minus lag1_operator | -0.0134 | [-0.0577, +0.0358] | no | 287 |
| t=4 minus own_lag (t=0) | -0.0495 | [-0.1153, +0.0100] | no | 287 |

## Secondary: raw correlation graph (context, decides nothing)

| Row | Mean IC | 95% interval | Whole interval above 0 | Bars |
|---|---|---|---|---|
| diffusion t=1 | +0.0177 | [-0.0204, +0.0531] | no | 287 |
| diffusion t=0.5 | +0.0237 | [-0.0141, +0.0592] | no | 287 |
| diffusion t=2 | +0.0038 | [-0.0403, +0.0403] | no | 287 |
| diffusion t=4 | -0.0200 | [-0.0773, +0.0266] | no | 287 |
| lag1_operator | -0.0062 | [-0.0425, +0.0213] | no | 287 |
| own_lag (t=0) | +0.0300 | [-0.0073, +0.0664] | no | 287 |

| Row | Mean IC | 95% interval | Whole interval above 0 | Bars |
|---|---|---|---|---|
| t=1 minus lag1_operator | +0.0239 | [-0.0174, +0.0736] | no | 287 |
| t=1 minus own_lag (t=0) | -0.0122 | [-0.0286, +0.0008] | no | 287 |
| t=0.5 minus lag1_operator | +0.0299 | [-0.0125, +0.0818] | no | 287 |
| t=0.5 minus own_lag (t=0) | -0.0063 | [-0.0138, -0.0008] | below | 287 |
| t=2 minus lag1_operator | +0.0100 | [-0.0297, +0.0530] | no | 287 |
| t=2 minus own_lag (t=0) | -0.0262 | [-0.0658, +0.0078] | no | 287 |
| t=4 minus lag1_operator | -0.0138 | [-0.0579, +0.0352] | no | 287 |
| t=4 minus own_lag (t=0) | -0.0500 | [-0.1158, +0.0094] | no | 287 |

## Spread half-life per asset (descriptive, training graph, no pass bar)

Diffusion time at which a unit shock keeps half its size at its own node.

| Asset | Half-life (t) |
|---|---|
| BTC | 0.713 |
| ETH | 0.713 |
| SOL | 0.712 |
| ADA | 0.713 |
| XRP | 0.712 |
| XLM | 0.711 |
| LINK | 0.714 |
| AAVE | 0.712 |
| UNI | 0.712 |
| POL | 0.714 |
| LTC | 0.713 |
| DOT | 0.714 |
| AVAX | 0.714 |
| ATOM | 0.713 |
| ALGO | 0.713 |
| DOGE | 0.714 |
| XMR | 0.704 |
| ZEC | 0.704 |
| PAXG | 0.695 |

## Provenance

SHA-256 when the run started (the pre-registration could not be committed first: the repo was mid-merge):

- `docs/FIELD_STEP1_DIFFUSION_PREREG.md`: `05463458dc43da6575066f0c5590a5c3f96eab7477cc5b7baebec366ccb4ee8c`
- `src/trading_live_claude/analysis/graph_diffusion.py`: `f5682c949245557578637bc5a4420cec3555ec0b4692409e3a4d91018188491f`
- `scripts/field_step1_diffusion.py`: `2333353952b5726ba125c6485134a013ad8fdf8bbbcdfdf29f3432a57a3e8047`
