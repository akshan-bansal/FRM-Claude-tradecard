# QuantMedia comparison and gap closure (2026-12-03)

Source: https://quantmedia.io (10 pages read: home, methodology, about, reproducibility,
quantum-signals, reports, papers, signal-breadth, PSR calculator, editorial policy) and its code at
https://github.com/certurk23/certurk23.github.io (`quantmedia-research/`, `scripts/daily_update.py`,
`scripts/qm_config.py`). The code is MIT-licensed. Nothing was copied wholesale. Each method below was
re-implemented to this repo's conventions (mypy strict, no scipy in the core install, no lookahead by
default) and then checked against QuantMedia's published numbers or code.

## What QuantMedia is

QuantMedia is a free, single-author research site, not a trading platform. It does not trade, has no
broker integration and sells nothing. It publishes:

- verified reference implementations of five methods (VPIN, HRP, PSR/DSR, spread estimation,
  slippage/impact) on synthetic data with fixed seeds;
- a daily end-of-day scan of 180 US names against 30 binary technical checks, with a BUY flag at
  22 or more;
- two indices derived from that scan, Signal Breadth and Sector Confluence.

It also offers "verification reports" against other people's implementations as a service.

## Side by side

| Area | QuantMedia | This repo before | Now |
|---|---|---|---|
| Execution, brokers, risk gates, audit ledger | none | Questrade / Kraken / IB, 12+ Router gates, hash-chained ledger, card approval | unchanged |
| Backtest overfitting statistics | PSR, DSR, DSR trial experiments | trade floors, WF/WFE, lens permutation audit, HAC effect size; **no PSR/DSR** | **PSR + MinTRL on every backtest; DSR (effective trials) on the tune scoreboard; `sharpe-stats` calculator** |
| Portfolio construction | HRP vs min-var / shrinkage / equal weight | score/vol, correlation de-crowding allocator, RMT denoising; **no HRP** | **HRP (+ optional RMT denoise), baselines, `trading hrp` held-out comparison** |
| Microstructure toxicity | VPIN (BVC + tick rule) on synthetic ticks | L2 books, OFI, A-S market maker; **no VPIN** | **VPIN with BVC / tick / true aggressor side, trailing sigma, CDF; `trading vpin` on Kraken's tape** |
| Cross-sectional breadth | 30-check scan, breadth %, sector confluence, last bar only | per-symbol signals and a regime model; **no breadth** | **per-bar 30-check score, point-in-time breadth history, sector confluence, `confluence_30` strategy** |
| Spread and impact | Roll / Corwin-Schultz paper, square-root impact paper | tick-floor half-spread, flat slippage; **no estimated spread or impact** | **Roll and Corwin-Schultz estimators, square-root impact, `CostModel.from_bars`, `backtest --net-costs`** |
| Methodology versioning | engine version stamped into records | content-addressed strategy and gate versions (`audit/versioning.py`), SessionPlan fingerprint | already covered |
| Stale-data fail-safe | `status.json` freshness states | `brokers/fresh.py`, intel staleness caps, scheduler | already covered |
| Corrections policy | public corrections log | ledger `CORRECTION` rows, never edits | already covered |
| Public site, newsletter, JSON feeds, ads | yes | desk panel behind the shim | out of scope for a private trading desk |

## Gaps filled

Each item lists what was added, how it was checked, and how it is wired. Every addition is
read-only or advisory. None of them adds, removes or changes a Router gate, and none changes what
`tune` writes to `trading.yaml`.

1. **Sharpe inference**: `backtest/sharpe_inference.py`
   - **What:** PSR, expected maximum Sharpe of N no-skill trials, DSR, MinTRL, and the effective
     trial count `rho + (1 - rho) N`.
   - **Checked:** reproduces QuantMedia's published closed-form table to 1e-9 (E[max SR] 1.2653 and
     DSR 0.8736 at N=100). Monte Carlo confirms the expected maximum under the null within 3%. In a
     best-of-50 noise test, PSR passes the winner in more than 50% of runs and DSR in under 10%.
   - **Wired:**
     - `Metrics.psr` and `Metrics.min_trl_bars` appear in every backtest report, and the report
       warns when PSR is below 95%.
     - `tune` prints PSR and DSR columns through a write-only `deflation_sink`. The persisted
       scoreboard does not grow (`tests/test_tune_lens.py` pins this).
     - `trading sharpe-stats` is an offline calculator.
   - **Example:** a 1.2 annualised Sharpe over 3 years, picked from 90 trials, has a PSR of 98%
     but a DSR of 34%.
2. **HRP**: `portfolio/hrp.py`
   - **What:** our own agglomerative clustering (single, average or complete linkage) with no
     scipy dependency. `denoise=True` runs our Marchenko-Pastur filter first. Also included:
     min-variance (with shrinkage), inverse-vol and `portfolio_stats`.
   - **Checked:** the leaf order equals scipy's linkage walked by López de Prado's `getQuasiDiag`
     in all 180 random cases tried. Weights equal QuantMedia's committed `weights.csv` exactly.
   - **Wired:** `trading hrp` fits on the first 70% of the window and reports held-out volatility
     drift and drawdown.
3. **VPIN**: `microstructure/vpin.py`
   - **What:** a vectorised volume clock (straddling prints split pro rata), BVC with a Student-t
     or normal CDF (our own incomplete beta, equal to scipy within 1e-14), the tick rule, the
     venue's aggressor `side`, and a trailing CDF.
   - **Differences from the reference:**
     - sigma is estimated on trailing buckets by default. The paper's full-sample sigma is
       `sigma_window=0` and is labelled as lookahead.
     - before the first price change, prints are left unsigned (a flat tape reads 0, not 1).
     - `side` uses Kraken's real aggressor flag, so the CLI scores BVC and the tick rule against
       ground truth.
   - **Checked:** buckets match a loop reference exactly.
   - **Wired:** `trading vpin`.
4. **Breadth and confluence**:
   - **Code:** `signals/confluence.py` (30 checks, per bar), `analysis/breadth.py` and
     `strategies/examples/confluence.py`.
   - **Checked:** the per-bar score equals a transcription of QuantMedia's `score_ticker` on data
     truncated at bar t, at every sampled bar across four seeds. That one test proves parity with
     the source and that there is no lookahead.
   - **Difference:** unlike the source, breadth can be rebuilt for any past date.
   - **Wired:**
     - `trading breadth` (sector labels come from `--sector-map` or `AssetSpec.sector`).
     - `confluence_30` is registered with a 22/15 hysteresis band, a 2xATR stop and a 60-bar time
       stop. It is in the `momentum` family and has an optimizer grid.
5. **Spread and impact**: `backtest/liquidity.py` plus `CostModel.impact_bps` / `CostModel.from_bars`
   - **What:** Roll, with undefined windows reported rather than floored to zero; Corwin-Schultz,
     with the overnight adjustment and negatives zeroed; square-root impact.
   - **Checked:** Corwin-Schultz recovers 1% and 2% spreads from simulated bid/ask tapes, and Roll
     recovers a 0.4% bounce within 10%.
   - **Wired:**
     - `CostModel.impact_bps` defaults to 0, so every existing cost model and backtest is
       unchanged.
     - `trading backtest --net-costs` estimates costs from the first 63 bars only.

## Incorporated into the desk (second pass, 2026-12-03)

All four are opt-in. With the defaults, every runner, router, allocator, regime reading and
`tune` result is what it was before.

| Follow-up | Where | Turn on | Evidence |
|---|---|---|---|
| **DSR as a tune filter** | `pick_config` / `apply_tune` (`dsr_min`), `walk_forward_dsr_filter` | `tune_dsr_min` in trading.yaml or `trading tune --dsr-min 0.95` | `trading tune-wf` walks the selection forward with and without the filter. A policy with nothing eligible holds cash for that fold |
| **VPIN as a gate** | `risk/toxicity.py`, `Router._gate` step 11b, `audit/replay.py`, `QUOTES_WITHDRAWN`/`QUOTES_RESTORED` ledger events | `vpin_max_cdf` in trading.yaml or `--vpin-max-cdf` (sessions); `trading kraken-mm --vpin-max-cdf 0.9` (paper market maker) | Recorded in `GateDecision.observed["vpin"]` with thresholds under `thresholds.vpin`, and replays exactly |
| **HRP allocator mode** | `PortfolioAllocator(method="hrp", hrp_denoise=...)`, `backtest_books`, `compare_allocators` | `allocator_method: hrp` in trading.yaml or `--allocator-method hrp` (sessions); `PortfolioAllocator(method="hrp")` in the pipeline | `trading book-compare` walks the current allocator and HRP forward on the same ranker fits |
| **Breadth in the regime** | `RegimeClassifier.series/classify(prices, breadth)`, `universe_breadth`, `build_book`/`backtest_book(regime_breadth=...)` | pass `regime_breadth` (needs `regime_benchmark`) | `trading book-compare --benchmark XIC.TO --breadth` |

How each one behaves:

- **VPIN gate:**
  - It never fetches in the order path. A daemon thread keeps an incremental Kraken tape per covered
    symbol, and the gate reads the cached reading.
  - Symbols with no public tape pass, and the record notes `covered: False`.
  - A covered symbol with no usable reading (fetch failing, too few buckets, or older than
    `vpin_max_age_s`) waits. That fail-closed stance matches the spectral VaR gate.
  - It applies to entries only and can only reject.
- **HRP mode:**
  - The score still decides which names get risk. HRP decides how much.
  - Caps, regime and risk scalars are the same as the current allocator.
  - A panel HRP cannot use (one name, a flat column, too few rows) falls back for that call, and
    `AllocationResult.method` records the fallback.
- **Breadth gate:**
  - It sits at the floor at or below `breadth_lo` (10%), at 1 at or above `breadth_hi` (30%), and is
    linear in between.
  - It is matched to the benchmark by calendar day and shifted a bar.
  - It can only lower the regime scalar. A day with no reading leaves it neutral.

Nothing above has been run on real data in this pass. `tune-wf` and `book-compare` need Questrade
history, and the VPIN gate needs a live Kraken tape.
