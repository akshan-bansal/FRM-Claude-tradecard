# BSM spectral code base — reconstruction notes

Rebuilt from the draft paper *Spectral Value-at-Risk for Binary Event Contracts: An Analysis
of the BSM Code Base* (`../Black-Scholes-Merton-Spectral.pdf`). The paper's four modules
weren't in this folder, so they were rewritten from its text. This folder's existing files
(`bsm_parallel_surface.py`, `financial_spectral_filters.py`, `sp100_mp_portfolio_risk.py`)
were left unchanged and used as references.

Dependencies: Python 3.11+, NumPy, SciPy. Nothing else; no network access except the two
Kalshi collectors.

| Module | Paper | Self-test | Other entry points |
|---|---|---|---|
| `bsm_event.py` | §3–7, core engine | `--selftest` | `--demo`, `--backtest --synthetic \| --data DIR`, `--events FILE --data DIR`, `--events-synthetic` |
| `bsm_spectral.py` | §2, predecessor (vanillas, straddles) | `--selftest` | `--demo`, `--backtest --synthetic \| --data DIR` |
| `bsm_microstructure.py` | §8.1 | `--selftest` | `collect`, `analyze`, `signals` subcommands |
| `bsm_cross_asset.py` | §8.2 | `--selftest` | `--demo`, `--data DIR [--balance]` |

Data files are `date,value` CSVs in a directory you pass with `--data`:
- `SP500.csv` and `VIX.csv` for the S&P and VIX.
- `DGS2.csv`, `DGS10.csv`, `DEXUSEU.csv` and `DEXJPUS.csv` for the cross-asset module.

FRED/Yahoo layouts work, and `.` or blank cells are treated as missing. No real data was
supplied, so every backtest has so far run only on synthetic data. That exercises the code
but says nothing about market performance.

## What the self-tests verify (all passing, NumPy 2.4.6 / SciPy 1.17.1)

| Paper claim | Reconstructed result |
|---|---|
| Jet vs finite differences ≈ 2e-6 … 2e-8 | 7.5e-15 … 1.7e-14 against a 60-digit `decimal` finite-difference reference |
| Taylor-4 residual exponent 5.05 (5 expected), degree-6 exponent 7.03 (7) | 5.010 and 6.990, from a two-term fit that removes next-order bias |
| Skewed digital = −∂C/∂K to ≈1e-11 | 1.3e-13 |
| Latent price martingale, mean change ≈1e-17 | 3.1e-17 in double precision (the rounding floor); 8.1e-59 at 60 digits |
| E[(½z′Mz)²] = ¼[(tr M)² + 2 tr M²] vs quadrature, 3e-16 | 3.9e-16 in double precision (2 ulp); 3.6e-60 with 60-digit Gauss–Hermite |
| Diffusion kurtosis ≈3 from 10 s to 1,800 s | 3.01, 2.94, 2.77, 2.62 |
| Jump kurtosis decays like 1/dt (slope −1.09) | 46.5 at 10 s → 2.7 at 1,800 s, slope −1.021 (precision-weighted level fit; −0.95 to −1.06 across six seeds) |
| TSRV within ~11%, raw RV off ≈65× | 1.1% with the plug-in optimal K (16.1% at K = n^(2/3)); raw off 65× |
| OFI regression positive, R² 0.47 | positive, R² 0.65 |
| Almgren–Chriss numerical vs closed form within 9e-4 | 2.4e-15 (exact Newton solve) |
| Kurtosis penalty speeds liquidation (0.118 → 0.033) | 0.161 → 0.134 |

Extra checks, not claimed in the paper:
- Jets agree with the hand-derived Greeks in `bsm_parallel_surface.py` to 1e-13.
- Aitchison powering equals Fisher-z scaling.
- GJR-GARCH QML recovers known parameters.
- The GPD and skew-t laws restandardise to mean 0 and variance 1.
- Kupiec, Christoffersen and Berkowitz tests separate good forecasts from bad ones.
- The PID clamp and anti-windup behave as described.
- Hedge algebra, the logit-power MLE, power de-vig, the store round trip, the LOBSTER parser, MP on pure noise, and the 6-factor JetN derivatives all check out.

Demo results that reproduce the paper's qualitative findings:
- **S&P digital energies by order.** 5.9e-2, 7.4e-4, 3.1e-3, 6.7e-4. The linear term dominates, and order 3 exceeds order 2, so the series is not contracting.
- **S&P digital trust gates.** Long and short positions both fail the ratio gate and are repriced. The latent long position passes it.
- **Latent Greek matrix.** It has rank 2 with condition number ≈8e16. Vega is proportional to gamma, because ∂p/∂s = sτ ∂²p/∂x².
- **Hedging.** Variance-minimising and tail criteria can disagree. A truncated-SVD threshold of 0.1 badly degrades the S&P hedge, with RMS rising from 0.0005 to 0.015.

## Beyond the paper (queue, completed 2026-10-30)

1. **Kalshi model vs market.** Most of the gap is information, not modelling.
   - With the market-implied level, the model's AUC (0.945) nearly matches the market's (0.951). The 09:00 quote knows the overnight futures move; the model only has the prior close.
   - The market prices 1-day S&P volatility at about **0.48 × VIX**.
   - The scorecard now also reports:
     - the prior-close model with GJR 1-day vol;
     - VIX scaled by a ratio learned walk-forward from earlier ladders (Brier 0.133 → 0.127 on above/below contracts);
     - a model curve fitted to each 09:00 ladder.
   - On range ladders, the fitted curve **beats the market's own mids** on log loss: −0.0069, with a 95% interval of [−0.0090, −0.0039] (cluster bootstrap). On above/below contracts it ties.
   - All of these are computed at scoring time from point-in-time data; the frozen forward journal is unchanged.
2. **Cross-asset book VaR.** Every 99% breach is a dollar-up, risk-off move in which all four legs lose together. GJR horizon variance also ran low for FX and rates and high for the mean-reverting S&P and VIX.
   - Fixes:
     - a walk-forward horizon-variance calibration (realised-to-forecast ratio from past windows only);
     - Student-t and GPD-with-t-copula models, with degrees of freedom fitted walk-forward;
     - the paper's PID loop with its default gains.
   - With these, FHS and the walk-forward choice pass Kupiec and Christoffersen at both levels: 5.52% at 95%, and 2.03% at 99% (p 0.091 / 0.072).
   - Spectral sharpening with γ = 1.5 does better at 99% (1.74%), but γ was chosen after seeing the results, so it is not adopted.
3. **Correlation scoring.** A multivariate Student-t, with ν = 5.9 fitted on the tuning windows, beats the Gaussian by 0.35 nats per window. It puts 0.48% of shocks outside its 99% ellipsoid, against 4.35% for the Gaussian. Estimator rankings are unchanged under either law.
4. **Live order book** (454 snapshots over 40 minutes, `KXINXU` 4pm at-the-money contract):
   - fat tails (kurtosis 4–5) without jump scaling (slope −0.19);
   - variance per second falls with the interval, the bid-ask-bounce signature;
   - 1-cent tick discreteness dominates (44 distinct mids);
   - order-flow imbalance R² is only 0.04 over the full sample. The 0.93 seen early came from a few large moves.
5. **Module split: declined.** `bsm_event.py` stays one coherent file, organised by its numbered sections.

## All-purpose extensions (2026-10-30)

- **Any underlying.** `bsm_event.UNDERLYINGS` registers the S&P 500, Nasdaq-100, Dow, WTI, Bitcoin, Ether, EUR/USD and USD/JPY. Underlyings without an implied-vol index use a point-in-time GJR forecast.
  - `bsm_event.py` and `bsm_spectral.py` take `--underlying KEY` for real-data runs.
  - The maturation pipeline journals, matures and scores every enabled underlying. See `MATURATION.md`.
  - **First cross-underlying evidence** (20–41 settled days per Kalshi series):
    - The ladder-fitted model curve beats the market's own mids on log loss, with intervals excluding zero, for the S&P range ladder, the Nasdaq range ladder, WTI, Bitcoin (both series) and Ether. It ties on the S&P and Nasdaq above/below contracts and on FX.
    - Markets price 1-day volatility at about half of the underlying's vol index or GJR forecast: 0.47–0.62×, and 0.26–0.33× for FX.
    - The raw WTI model is poor (Brier 0.39 against the market's 0.07). It uses FRED spot while Kalshi settles on futures, so the futures basis enters directly.
- **Multi-modal threat detection, `bsm_detect.py`.** The same false-alarm-control statistics, applied to screening across three sensor modalities:
  - **Spectroscopy:** matched filter with a Marchenko–Pastur-denoised background.
  - **Dual-energy X-ray:** Reed–Xiaoli pixel anomaly detector.
  - **Trace / vapour time series:** CUSUM.

  Scores are calibrated with GPD tails and fused across modalities with correlation-aware weights. Results on synthetic data with placeholder signatures:
  - Tail calibration holds false-alarm rates of 1e-2, 1e-3 and 1e-4 to within 15% using 5,000 clean items.
  - The MP-denoised background quadruples the matched filter's detection rate (0.05 → 0.20) with 200 training spectra for 128 channels.
  - Fisher fusion, which assumes independent sensors, over-alarms about 9× because shared clutter correlates the modalities.
  - Optimal linear fusion (weights R⁻¹δ, from threat simulants) detects 97.6% of threats against 41% for the best single sensor, at a calibrated false-alarm rate of 9e-4 against a 1e-3 target.
  - The PID loop holds the false-alarm rate under baseline drift, and CUSUM flags the drift.

  This is a statistical framework for calibrating and evaluating detectors. It is not a certified screening system.

## Multi-day horizons: GJR paths (2026-10-31)

The h-day forecasts rescaled one 1-day draw by √`horizon_variance`. That keeps the 1-day law's shape at every horizon. The fitted dynamics say otherwise:
- The h-day return mixes over the variance path.
- The γ term raises that path after the path's own losses.

`gjr_paths` and `horizon_quantiles` run the recursion day by day instead. Simulating each asset's own fitted model puts its standardised 5-day 1% quantile 1–29% beyond the rescaled law (S&P −3.05 against −2.60, Bitcoin −2.63 against −2.04).

**Walk-forward evidence** (`python bsm_event.py --horizon-backtest all --data data --horizon 5`). The setting is a long unit position with 63-day refits and non-overlapping windows; there are 8,071 five-day windows over the eight underlyings.
- **Scoring.** Paths lower the pinball loss by about 1% at 95% and 97.5%, for 6 of the 8 underlyings. At 99% the result is mixed (+0.6%, lower for 5 of 8), and at 10 days it is mixed at every level.
- **Mixed cases.** USD/JPY (persistence 0.998) and Bitcoin breach more with paths.
- **The S&P digital backtest** (`--backtest --paths`) is within noise: gpd's pinball is 2–3.5% worse, while fhs is 5% better at 99%.
- **The larger error is the tail law, not the horizon.** With the Hill tail index (`SemiParamGPD`'s default), both methods breach about twice as often as nominal, already at 1 day. At 1 day:
  - S&P breaches 10.5% at 95% and 1.9% at 99%.
  - Bitcoin breaches 10.8% at 95% and 2.5% at 99%.
  - Hill puts ξ at 0.36–0.45, which squeezes the body after restandardisation (the issue under "Choices made", below).
  - With k = 10, 1-day coverage is close to nominal for every underlying: S&P 6.4/2.4/1.0%, Bitcoin 4.9/2.0/0.8%, USD/JPY 5.5/2.7/1.0%.

The path forecasts therefore enter the forward journal as challengers (`gpd-path`, `fhs-path`, `spectral-path`; cross `gpd-path`, `fhs-path`), by dated amendment. They do not replace the pre-registered models.

## The VaR gate's tail index (2026-12-06)

The trading repo's spectral VaR gate (`src/trading_live_claude/risk/spectral_var.py`) built `SemiParamGPD` with no `k`, so it ran on Hill. It now takes `tail_k`, recorded in its thresholds, so a change moves the Router's `risk_check_version`. **The user chose the defaults per venue: k = 10 on IB, Hill on Kraken** (`spectral_var_tail_k` in `trading.yaml`, `--spectral-var-tail-k` for one run). The gate stays off unless `spectral_var_cap` is set.

**Evidence.** `python scripts/spectral_tail_k_wf.py --panel <closes.parquet> [--horizon h] [--ks hill,10]`, from the repo root. FRED was unreachable in the session that ran this, so it used the close panels committed under `reports/`, not this folder's data:
- 37 TSX names, 2020-08 to 2026-08, with 955 one-day windows each.
- 19 Kraken coins, 2024-09 to 2026-09, with 215 windows each.

Each symbol's test windows are split in time. k is chosen on the first half by the Kupiec LR summed over symbols and levels, then judged on the second half. Names in one market move together, so the pooled rate is not an independent-sample statistic; the per-name Kupiec counts sit beside it.

Held-out 1-day breach % at 95 / 97.5 / 99% (nominal 5 / 2.5 / 1):

| Book | Hill | k = 10 | 99% Kupiec rejects, Hill → 10 |
|---|---|---|---|
| TSX equities (tuning picked 10 of {3, 4, 6, 10, Hill}) | 8.27 / 4.65 / 1.99 | 5.34 / 2.83 / 1.38 | 16/37 → 6/37 |
| Crypto (tuning picked Hill) | 6.15 / 2.75 / 0.79 | 2.51 / 1.18 / 0.39 | 0/19 → 0/19 |

- **Not weaker than Hill.** k = 10's 1-day 99% VaR was at least Hill's on every held-out window in both books. The synthetic test `test_hill_understates_the_99pct_loss_against_k10_on_the_synthetic_market` pins why a heavier tail index gives a smaller loss here: restandardising by the inflated sd squeezes the body.
- **Done-when, partly met.** The 1-day 99% breach rate is not inside the Kupiec band for every equity name on held-out windows: 6 of 37 still reject at k = 10.
- **Crypto is thin.** 215 test days is about two expected breaches per coin at 99%. On the FRED Bitcoin and Ether series above, Hill under-covered instead. That is why the choice is the user's and revisitable, not a finding.

Multi-day, held-out (`path` is the gate's method above one day), 99% breach %:

| Book | 5-day Hill / k = 10 | 10-day Hill / k = 10 |
|---|---|---|
| TSX equities (191 / 95 windows per name) | 2.11 / 1.68 | 1.50 / 1.15 |
| Crypto (43 / 21 windows per coin) | 0.00 / 0.00 | 0.00 / 0.00 |

- On equities k = 10 moves every level toward nominal at both horizons, and the 99% Kupiec rejects drop from 6/37 to 1/37 at 5 days.
- The path VaR at k = 10 was at least Hill's on about 94% of held-out windows, not all: path simulation adds noise. No name had a lower mean VaR than Hill.
- The crypto horizons are too short to judge.

**Still open:** rerun the 1-day choice on FRED's SPX, DJIA, BTC and ETH with this script's split, which needs a closes parquet built from `data/`. If Hill under-covers crypto there again, revisit Kraken's Hill default.

## Regime shocks: a four-variable HMM (2026-12-09)

`bsm_hmm.py` is the first item past GBM: the state shocks come from a regime-switching model instead of one Gaussian circle or one GJR law. It is a separate module. `bsm_event.py` is untouched, so the live gate's `risk_check_version` does not move, and no gate reads the new module.

- **Fed by the engine.** Each day gives four observed variables, all point in time: the return r, the vol index's log change dlogV, the return standardised by the walk-forward GJR forecast made before it (z), and log implied vol minus log GJR forecast vol at the open (vrp).
- **Why the forecast made before the day.** The first version used the forecast made after the day (σ²[t+1]). Through the γ term that is a kinked function of the day's return, and the Gaussian atoms split up days from down days, each lasting about 2 days. Levels such as the vol level, used as change-free variables, were tiled by short atoms for the same reason.
- **Atoms (regimes), at most 10.** They are added one at a time on a chronological 70/30 split. An addition is kept only if:
  - the held-out per-day predictive log density beats the last kept K by 0.005 nats and by two block-bootstrap standard errors (`paired_power`);
  - every atom earns at least 0.005 nats per day held out (the cost of `drop_atom`);
  - every atom holds at least 2% of the days.

  The first addition that fails ends the search. The kept K is chosen once, on the first training window, and refit with a warm start every 252 rows on rows before each origin only.
- **Feeding the engine.** The simulated h-day (dS, dv) are whitened by their own covariance and given to `spectral_var`, beside Gaussian shocks with the same covariance. The series-trust gate, the Taylor-4 P&L and the exact repricing all see the regime mixture.
- **Self-test** (`--selftest`):
  - the likelihood matches enumeration;
  - a known three-regime model is recovered: 3 of 3 atoms kept, vols within 15%, persistence within 0.04 of the sample path, decoded regimes agree on more than 85% of days;
  - simulation reproduces the chain;
  - features and filters never see ahead;
  - the spectral feed is whitened.

  `tests/test_bsm_hmm.py` pins the same, plus that the gate still hashes only `bsm_event.py`.

**Walk-forward evidence: synthetic only.** FRED is blocked from this container and `data/` holds no prices, so nothing here says anything about real markets. The setup is `python bsm_hmm.py --demo`: 5-day VaR of a long unit position, the same 347 non-overlapping windows the engine's `run_horizon_backtest` scores (2016-11-08 .. 2023-07-03), and Gaussian shocks within regimes.

| World | Model | Breach % at 95 / 97.5 / 99 | Kupiec p at 95 / 97.5 | Pinball vs path |
|---|---|---|---|---|
| GJR, skew-t (`synthetic_market`), no regimes | GJR path | 5.48 / 2.88 / 0.86 | 0.69 / 0.66 | — |
| | HMM, 3 atoms | 3.17 / 2.02 / 0.86 | 0.09 / 0.55 | worse at every level, by 1.5–1.9 se |
| Three persistent regimes (`regime_market`) | GJR path | 8.36 / 4.90 / 0.86 | 0.009 / 0.011 | — |
| | HMM, 5 atoms | 4.32 / 2.02 / 1.15 | 0.55 / 0.55 | 95%: −4.0e-5 ± 1.4e-4; 99%: +5.1e-5 ± 3.1e-5 |

- **Where GJR is true, GJR wins.** The HMM covers but is wider, and its pinball is worse. Its atoms there are a mixture for skew-t shocks rather than regimes: one lasts a day (a −0.90 r/dV correlation down-day atom).
- **Where the regimes are true, the HMM fixes coverage that GJR fails.** GJR breaches 8.4% at 95% (Kupiec p 0.009) and 4.9% at 97.5% (p 0.011). Pinball is a draw at 95% and 97.5%, and slightly worse at 99%.
- **Atoms in the regime world:**
  - three regimes lasting 25, 12 and 8 days, at 8.7%, 12.6% and 28.7% annual vol (the truth is 10%, 18% and 45%, lasting 67, 29 and 14 days);
  - two one- to two-day atoms on the days the vol index jumps with a switch (dlogV sd 0.46–0.49). That is how `regime_market` builds V, not a fault of the fit.
- **Residual bootstrap (`--shocks fhs`)** changes little: in the regime world it breaches 4.03 / 1.44 / 0.58% (pinball −6.3e-5 ± 1.4e-4 at 95%), and in the GJR world it is a little wider again (2.88% at 95%, Kupiec p 0.050).
- **Christoffersen.** At 99% in the regime world the HMM's breaches cluster (cc p 0.090). With 4 breaches in 347 windows, that is too few to read.
- **The spectral feed.** Its series-trust gate chose exact repricing in both worlds, and the HMM and Gaussian VaRs of a 21-day ATM digital stay close (0.297 against 0.317 at 95% in the GJR world). At a 5-day horizon the digital's P&L is dominated by where S lands, so the shape of the shocks matters less than for the return itself.

Open: run it on the eight FRED underlyings when the data is reachable (`--data data --underlying SPX`), with `--shocks fhs` beside `gauss`. If it covers where GJR does not, it would enter the forward journal as a challenger by dated amendment, like the path forecasts, never by replacing a pre-registered model.

## Post-GBM dynamics: measured, and scored walk-forward (2026-12-07)

`BSM_Spectral/bsm_voldyn.py`, from `BSM_Spectral/`: `python bsm_voldyn.py --data data --refresh --horizons 1,5,21`. FRED daily series (VIX, VXN, VXD, OVX, the eight prices), full history. It writes nothing to the journal and changes no frozen config; `tests/test_vol_dynamics.py` pins the estimators on synthetic data and that no forecast reads past its origin.

**Measured (12.2 items 1 to 3).**

| | VIX | VXN | VXD | OVX |
|---|---:|---:|---:|---:|
| half-life of log V, days | 34 | 52 | 27 | 51 |
| variance ratio of dV at 21 days | 0.48 | 0.54 | 0.46 | 0.48 |
| vol-of-vol exponent | 1.37 | 1.15 | 1.05 | 1.86 |
| Hurst of log V | 0.36 | 0.38 | 0.33 | 0.42 |

- **Clock.** Weekend variance over weekday variance is 0.45 for BTC (95% CI 0.34 to 0.59) and 0.66 for ETH (0.51 to 0.81). `operational_year_frac` counts a weekend day at that weight; it is not wired into `year_frac` or any journal.
- **Long memory.** The |r| autocorrelation at lag 126 is above the fitted GJR's own median for 7 of 8 underlyings (all but WTI) and outside its 5 to 95% band for NDX, BTC and USDJPY.

**Scored (walk-forward, expanding fits refreshed every 63 days, non-overlapping windows, pinball loss on V[t+h] at 5/25/50/75/95%).** `arith` is what `var_snapshot` does today. Differences from `arith`, negative is better; power is of a paired block-bootstrap test.

- **h = 1: nothing to choose.** Every model is within 0.01 of `arith`, and on VXN `arith` is best (power 0.96 to 1.00).
- **h = 5: small.** `har` is 0.010 to 0.022 better on VIX, VXN, VXD (power 0.14 to 0.72); `three_half` is 0.061 better on OVX (power 0.32). Mostly underpowered.
- **h = 21: the arithmetic walk is worse than all four alternatives.** `har` is 0.110 (VIX), 0.127 (VXN), 0.134 (VXD) better, power 0.99 to 1.00; on OVX `logou` is 0.209 and `three_half` 0.187 better (power 0.77 to 0.80). The floor binds on 0 to 4% of windows.

**What this does and does not say.** The journal's horizons are 1 and 5 days, where the gain is small, so the evidence supports reverting dynamics for v mainly beyond a week. A reverting v is a challenger to propose by dated amendment (as `-path` was), which is the user's call; none is entered. Daily data cannot separate roughness from quote noise, so `har` is a multi-timescale stand-in for long memory, not a claim about it. 12.2 item 4 (WTI, Schwartz-Smith) stays blocked on daily front-month futures.

## Choices made where the paper is silent

- **Skew sign.** The smile is σ_K = v − β ln(F/K), exactly as the paper writes it, so equity skew needs β < 0. The default is −0.3.
- **Tail index.** The Hill estimate at a 10% threshold overstates ξ (0.38 against ~0.2). After restandardisation that squeezes the body: 17.6% breaches at 90%. So k is tuned on the tuning split over {3, 4, 6, 10, Hill}, consistent with the paper listing the tail index among the tuned hyperparameters.
- **Tuning.** The first 40% of evaluation windows are used for tuning, never for scoring. The tail index is tuned first, then the tempering power γ per strike. γ is tied across strikes by a second-difference penalty and solved exactly over the grid.
- **Hedge instruments.**
  - S&P digital: neighbouring strikes at K(1−1%), K(1+1%) and K(1+2%).
  - Latent event: strikes at K−0.25, K+0.25 and K+0.5.
  - Call-put variant: calls and puts at K(1±1%).
  - Hierarchical hedging matches instantaneous delta, gamma and vega.
- **"Spectral" VaR model.** It uses the GPD draws and applies the Taylor-4 polynomial only when the repriced gate trusts it, otherwise exact repricing. The stress radius is the tail-consistent 99% quantile of ‖z‖ rather than the Gaussian 3.035.
- **Almgren–Chriss fourth-moment penalty.** The paper does not give the form. A CARA-consistent fourth-cumulant term is negligible at realistic risk aversion, so the penalty is `kurt_weight × excess_kurtosis × (variance term at full position) × (x/X)⁴`, with `kurt_weight = 0.05`.
- **Daily regime signal.** log(1 + excess kurtosis of 60-second increments), plus a count of liquidity-void alarms.
- **The three missing imports.** `bsm_spectral.py` originally imported `bsm_parallel_surface_4th`, `bsm_signal` and `bsm_direction`, which weren't supplied. They are replaced by the jets, `curvature_signal`, and `direction_track`/`backtest_dipy`. The last two treat the whitened curvature as a diffusion tensor: fractional anisotropy, fibre continuity, crossings.
  - For an ATM straddle that curvature is effectively rank one, so FA ≈ 1 always and is uninformative there.
- **"Alternative level maps."** These are only an affine VIX→ATM-vol map (`BacktestConfig.level_map`). The paper doesn't say what else they covered.

## Engineering issues from the paper's §10, addressed

- Usage lines use the real file names, not `bsm_cross.py` or `bsm_micro.py`.
- There are no drive-letter paths. The Marchenko–Pastur filter is inlined in `bsm_event.mp_filter`, using the same rule as `sp100_mp_portfolio_risk.py`, instead of being loaded from `E:/FRM-Claude-main/...`.
- `bsm_spectral.py` imports nothing that is missing.
- `bsm_event.py` stays one coherent file, about 2,200 lines, matching the paper's four-module layout. It is organised in numbered sections: jets, contracts, spectral risk, GJR, tails, compositional, scoring, control, hedging, calibration, data, backtest, events, self-test.

## Not verified

- Databento-style CSV parsing is untested. LOBSTER parsing is tested on a hand-made three-row file.

## Update 2026-10-30: real data and Kalshi

- **Kalshi collectors.** All three now run against the live public API. Kalshi had moved to `*_dollars` price strings and `*_fp` sizes, so the parsers were fixed; they still accept the old cent format. A `kalshi_markets` source now records a whole strike ladder per request.
- **Real-data runs.** All modules have been run on FRED data (S&P 500 for 10 years, VIX, 2y/10y yields, EUR/USD, USD/JPY).
- **Forward journal.** See `MATURATION.md`.
- **Correlation filters.** The tables now report statistical power, and judge each filter on three things:
  - fit (log-likelihood);
  - realised risk of the minimum-variance portfolio built from it;
  - 99% tail exceedances.
- **Straddle anisotropy across horizons.** `bsm_spectral.anisotropy_by_horizon` tabulates it. Fractional anisotropy now uses curvature magnitudes, so it stays in [0, 1], and saddles are flagged separately.
