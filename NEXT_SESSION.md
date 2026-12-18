# Next-session backlog

**Pruned 2026-12-06** to what is still waiting: on a decision of yours, on data, on a test, or on
being built. Everything marked built, fixed, landed, answered or superseded was removed, along with
past session reports, closed-in-session logs and the old QT runbook. The full text before this prune
is `git show 1364cc8:NEXT_SESSION.md`.

Read these first:
- **`origin/main` is 3 commits ahead of this checkout.** It removes Questrade and moves every equity
  listing to IB (`2111b5d`, `1f7df7e`, `faabeb4`). Below, "the QT book" means the equity book, which
  now runs on IB. Items that existed only for Questrade's code were dropped. *(Stale on 2026-12-17:
  `main` and `origin/main` are equal.)*
- **The quantum-state work (QHFT, old §18) is only on `claude/great-thompson-bf1smr`**, not on
  `main`. Its open item is the 2-atom regime forecaster B climbing shadow → promotion gate → approval
  (that branch's §18.6). *(Merged into `main` on 2026-12-17 as `0996965`; the open item stands.)*
- **`.venv` is missing on this machine**, so neither the `.venv/Scripts/python.exe` commands nor `mypy` run here.
  On 2026-12-17 the tests ran in a throwaway venv instead: `uv venv <dir>`, then
  `uv pip install --python <dir>/Scripts/python.exe -r pyproject.toml statsmodels arch fastapi pytest
  mypy ruff`, then `PYTHONPATH=src <python> -m pytest <tests> -o addopts=""` (the repo's addopts need
  `pytest-cov`). `uv sync` would rebuild `.venv` properly.

## Session 2026-12-17 — every branch merged, Port.os on Windows, gap tests (what is still open)

Pushed to `main`: all 13 remote branches merged (`ed91bdc` … `a31bedf`; each merge commit says what it
kept), the Windows device card (`a754d80`), and the breach-feedback fingerprint fix with the gap tests
(`b1c9802`). The local branch `pre-merge-backup` is `main` before the merges. The merged branch heads stay
on GitHub, your call. In this clone `.venv` exists (`uv sync --all-extras --all-groups`).

1. **Review the merge resolutions.** Conflicts were resolved by judgment and no person has reviewed them;
   the suite covers only what it tests (the fingerprint bug below was found by a test written afterwards).
   Riskiest:
   - `execution/router.py`: the gap-risk gate, order styles / working orders and the VPIN gate side by side.
     Both new steps are numbered "11b" in comments (gap first, then VPIN).
   - `monitor/session.py`: plan fields and gate attachment from five branches.
   - The card path: `approval.py`, `approval_asgi.py`, `approval_sqlite.py`. The `X-Card-Id` display record
     now sits beside the poll cursors; the signing path is untouched.
   - `audit/replay.py`: `_Gap` and `_Vpin` replay classes.
2. **Settings the merges switched on by default.** `disaster_watch: true` (a shadow alert, orders nothing)
   and `corr_lead_lag: 1` in the heat gate on every runner. Check both are wanted. New `SessionPlan` fields
   change the settings fingerprint, so any AQO paper count restarts (none was recorded in this clone).
3. **Left out in the merges.** `tests/test_recon_incremental.py` (from `claude/quirky-clarke-ctmks5`) pins
   the other reconcile index's private API, so it was dropped; `tests/test_audit_recon_index.py` covers the
   behaviour on `main`. Where `main`'s pruned notes won a conflict here, the branches' long notes were not
   carried over; they are in each branch's history.
4. **Five tests fail on Windows only; confirm on Linux or CI.** `test_a_sealed_day_cannot_be_appended_to_by_a_strict_writer`
   (`os.geteuid`), `test_concurrent_run_equals_serial_run` (`forkserver`),
   `test_an_installed_package_finds_the_catalogue_through_the_asset_root` (strips to a POSIX `PATH`),
   `test_growth_after_the_last_bytes_read_were_changed_is_rebuilt` (`\r\n`), `test_default_url_and_env`
   (backslashes). `test_a_key_press_decides_the_prompt_on_screen[R-ACCEPT]` failed once and passed on rerun.
   Last full run: 8,881 passed, 5 failed, 19 skipped on `a31bedf`, before `a754d80` and `b1c9802`.
5. **Port.os device card on Windows.** CPU, memory and uptime now read through `ctypes`. The network list
   is still empty, and temperature is unreported (no sensor readable without a driver or admin rights).
6. **Firmware not compiled.** The `X-Card-Id` header in `firmware/tradecard/main/main.c`: run `idf.py build`.
7. **QuantPort.os.** "Render the operating system view in a uniform Port.os and QuantPort.os frontend" was
   asked and only the Port.os HUD was shown. The QuantPort app (`webhud/`) is not built here (no
   `webhud/dist`). Needs a spec of what "uniform" means.
8. **Order-4 Greeks.** Nine entries in `BSM_Spectral/bsm_spacetime.py` `GREEKS` (landed in `e456e91`);
   their tests in `tests/test_spacetime.py` are **uncommitted**. Error against a central difference of the
   order-3 jet, 1,215 cases: median 3e-5, p95 4e-4, max 2.6e-2 (`dS3_dt`, likely a near-zero reference).
   Order-4 terms with two or more time derivatives are not in the table.
9. **Uncommitted and not from this session:** `docs/FIELD_STEP1_DIFFUSION_PREREG.md`,
   `src/trading_live_claude/analysis/graph_diffusion.py`, `tests/test_graph_diffusion.py`, and the
   2026-12-17 venv and drawing notes in this file. Where they come from is unchecked.
10. **A 1×10⁻¹⁹ you asked about** is in neither the repo nor this session's output; its source is unknown.
11. **Lint and types.** `ruff --select F` reports about 28 unused imports and placeholder-less f-strings in
    tests and scripts; `cli.py` has about 14 `mypy` errors. All were there before this session.
12. **Port.os tests.** 3,466 added toward the +5,000 asked, with no padding; the card simulator's prompt
    flow was the next area. The whole-repo garble scan did not finish (`../garble.py` is broken); the
    files changed by the influential-buyer branch were clean.
13. **Influential-buyer alerts:** see §4 below.

## Session 2026-12-03 — QuantMedia research incorporated (code-complete, unit-tested; not run on real data)

The comparison with quantmedia.io and what each piece does is in `docs/QUANTMEDIA_COMPARISON.md`.

**First pass: research tools (read-only).**
- `backtest/sharpe_inference.py`: PSR, DSR, MinTRL and the effective trial count. Every backtest
  report now carries PSR and MinTRL, and `tune` prints PSR and DSR columns.
- `portfolio/hrp.py`: HRP, with an optional RMT-denoised variant.
- `microstructure/vpin.py`: VPIN (BVC, tick rule, true aggressor side).
- `signals/confluence.py` and `analysis/breadth.py`: the 30-check score, breadth and sector
  confluence, plus the `confluence_30` strategy.
- `backtest/liquidity.py`: Roll and Corwin-Schultz spread estimators, square-root impact, and
  `CostModel.from_bars`.
- New commands: `sharpe-stats`, `hrp`, `breadth`, `vpin`, `backtest --net-costs`.

**Second pass: wired into the desk. All of it is opt-in and off by default.**
- **DSR tune filter.**
  - `pick_config(dsr_min=, deflation=)`. Turn it on with `tune_dsr_min` or `tune --dsr-min`.
  - `walk_forward_dsr_filter` and `trading tune-wf` compare selection with and without the filter
    out of sample. Folds with nothing eligible hold cash.
- **VPIN gate.**
  - `risk/toxicity.py`, as `Router._gate` step 11b: entries only, reject only.
  - It is recorded in `observed["vpin"]` and `thresholds.vpin`, and has a replay stub in
    `audit/replay.py`.
  - The new `LedgerEvent`s `QUOTES_WITHDRAWN` and `QUOTES_RESTORED` cover the paper market
    maker's stand-down (`kraken-mm --vpin-max-cdf`, ledger stream `mm`).
  - Session knobs: `vpin_max_cdf`, `vpin_max_age_s`, `vpin_lookback_hours`,
    `vpin_buckets_per_day` and `vpin_window`, all in `SessionPlan.vpin`, plus
    `--vpin-max-cdf` on every runner.
- **HRP allocator mode.**
  - `PortfolioAllocator(method="hrp", hrp_denoise=)`, reached through `allocator_method` /
    `allocator_hrp_denoise` (`SessionPlan`, `--allocator-method`) for the QT, IB and Kraken
    size bias.
  - `backtest_books` and `compare_allocators` run every allocator on one set of ranker fits.
    The command is `trading book-compare`.
- **Breadth in the regime.**
  - The `RegimeClassifier` breadth gate (floor at or below 10%, 1 at or above 30%, shifted a bar).
  - `universe_breadth`, and `regime_breadth=` on `build_book` / `backtest_book`.
  - `trading book-compare --benchmark XIC.TO --breadth`.

**Before relying on any of it:**
- Run `trading tune-wf --dsr-min 0.95` and `trading book-compare --benchmark XIC.TO --breadth` on
  real history. Turning on `tune_dsr_min` or `allocator_method: hrp` is the desk's call after that.
  One history is one draw, and `scripts/risk_guard_analysis.py` rules still apply to judging guards.
- The VPIN gate needs a live Kraken tape. Start a Kraken paper session with `--vpin-max-cdf 0.9`
  and check that the `RISK_CHECK` rows carry `observed.vpin` with `covered: true` and a fresh
  `age_s`.
- **Every risk-check version moved.** `Router._gate` gained step 11b and `gate_thresholds` gained a
  `vpin` key. As with any gate change, ledger rows written before this replay as `code changed`.
  That is the designed signal, not a fault.
- Sessions still do not use the regime classifier at all; their allocators run at
  `regime_scalar=1.0`. Breadth reaches the pipeline, not the live runners. Whether runners should
  read a regime at all is a separate decision.

## Session 2026-09-30 — QuantPort.io basket gate (code-complete, unit-tested; not run live)

---

## 1. Decisions waiting on you  🔴

### Money and risk
1. **Rotate the IBKR OAuth token.** Its value was committed (`638f8d3`) and pushed to
   `origin/feat/multi-scoring-attention-map` and `origin/feat/tradecard-approval`; it is still in git
   history. It also blocks the OAuth1 build (section 4).
2. **Is the kill-switch meant to be 8%?** `trading.yaml` set `max_drawdown_kill_switch: 0.08`, overriding
   the 0.03 default landed 2026-09-08. (`config/trading.yaml` is not present on this machine, so recheck.)
3. **Overlay in an outage, and its unreachable halt.** A full vendor outage loosens a 0.25 trim to the
   0.80 cap, because degraded decisions replace the last good ones. `OverlayConfig` floors the scalar at
   0.25 and halts at ≤ 0.20, so the halt can never fire. You chose "fail open" on a wrong description
   ("keeps the last good read"), so this needs asking again.
   *Recommended:* hold the last good read while degraded. Separately: should the halt be reachable
   (lower the floor below `halt_below`)?
4. **Is `--allow-screened` enough for Kraken money?** The sleeve is in-sample only and marked
   paper-only, and that flag is the only thing in the way once keys are set.
   *Recommended:* stay on paper until the deep-history walk-forward clears it (section 2).
5. **Forced exits.** `forced_exits` is off everywhere. One knob, so turning it on for paper turns it on
   for money unless the file changes between runs. *Recommended:* on for paper now; decide money from
   the risk-guard report.
6. **The daemon's default account.** `AUTONOMOUS_ACCOUNT` defaulted to `practice`, which refused a real
   token, so the default did nothing useful. Upstream now maps `practice` to IB's paper (DU) login;
   recheck after pulling. *Earlier recommendation:* make `paper` the default and reset value.
7. **Card-gated exits.** With `--require-card`, flatten-on-exit sells also need an ACCEPT. If the card is
   offline or declines at stop time, the prompt expires and the book stays open. Exits bypass the card
   (they reduce risk), or wait?
8. **48 orphaned paper books.** All replay cleanly through `resume()`. Resume them to close them (books
   today's prices into old sessions), or leave them marked unfinished? E.g. `4a6ad96a`, `982b7458`,
   `b14e4de0`, `eeefb9e2`, `ca1252ad`, `dbefdbe2`, `e6c192ef`, `1af5bb80`.
9. **TradeCard signs neither the thesis nor the stop**, and the stop isn't displayed.

### Order types (section 4, "Order types")
10. How far may an entry chase before it gives up? A missed trade costs too, and backtests assume a fill.
11. How long does a passive order rest, and then: cross the spread, or drop the signal?
12. Which style per venue and asset class? *Recommended:* decide from a week of `fill-quality`, starting
    with `marketable_limit`.
13. Does the card sign a limit? *Recommended:* the card signs the worst acceptable price; anything beyond
    it goes back to the card.
14. **Cost ceilings per venue** for the cost-aware gate (`max_round_trip_cost_ratio`, built, off by
    default). One ceiling cannot fit all: Kraken's taker fee alone is ~52 bps round trip, so 0.5% fits at
    no size there. Pick per venue from a replay of closed round trips (what 0.25 / 0.5 / 1% would have
    refused, and what those trades netted). Also: does `min_ticket_usd` stay as a floor underneath?

### Intel and theses
15. **Review the thesis direction table, then bump `DIRECTION_TABLE_VERSION` off `draft-2026-11-04`.** It
    decides what phase 5 scores, so settle it before signals accrue; a later change splits the record.
    Constructive logs `confirm` and `entry`, adverse logs `veto` and `exit`, unsigned logs only `watch`.

    | Thesis | Theme | Direction | From its wording |
    |---|---|---|---|
    | Complacency divergence | `volatility_convexity` | constructive | "Favour cheap convexity" |
    | Complacency divergence | `safe_haven` | constructive | **Weakest call:** only implied |
    | Energy event concentration | `energy`, `materials` | unsigned | "in both directions" |
    | Conflict escalation watch | `defense_geopolitical`, `safe_haven` | unsigned | "as a hedge on escalation, not as a directional bet" |
    | Sentiment stretch — greed | `volatility_convexity` | constructive | Greed "thins the buffer against bad news" |
    | Commodity carry-inversion proxy | `energy`, `materials` | constructive | "producers positioned for physical scarcity", but "Do not size on this alone" |
    | Dollar strength divergence | `dollar` | constructive | "the risk asset gives first" |
    | Dollar strength divergence | `materials`, `emerging_markets` | adverse | "Prefer trimming into commodity / EM strength" |
    | Dollar weakness divergence | `dollar` | unsigned | Treats the dollar's fall as a given |
    | Dollar weakness divergence | `materials` | adverse | "the driver is demand destruction" |

16. **WorldMonitor feed.** The client points at `https://worldmonitor.app/mcp`; on 2026-11-02 that host
    answered 403 on three tools with the key, so the overlay runs degraded and the persistence gate gets
    no `elevated_in` edges. Check the key (and confirm you're content for it to go to that host).
17. **Remove the `disaster` thesis and specialist?** `disaster` is out of the persistence domains (the
    desk does not seek to profit on disasters), which leaves the "Disaster / insurance underpricing"
    thesis dormant and the agent layer's `disaster` domain mapping to the same themes. Under the
    no-removals rule both stay unless you say so. The overlay's `_disaster_gate` stays either way (trims only).
18. **Scheduling the record.** `scripts/thesis_shadow.py` builds the forward record only while someone
    runs it, and the data-first rule forbids new scheduled tasks. Lift that for this one job? Separately:
    start `scripts/record_l2.py`? Phase 8 and every L2 item wait on its history.
19. **Graph-weighted interpret default.** Proposal: keep it behind a flag, off, until weeks of graph polls
    can test whether persistence predicts anything.
20. **Should thesis intensity drive anything?** `intel/thesis_intensity.py` grades each firing thesis 0–1;
    display-only today. Options: map it to the confidence band, make the ×0.75 / ×0.5 trim continuous, or
    require a minimum intensity before alerting. Corpus replay: p50 ≈ 0.29–0.39, max 0.50.
21. **Empty overlay rows.** About 89 of 341 rows in `state/intel_overlay.jsonl` are empty or degraded,
    mostly from the old test leak; they diluted the 09-16 base rates. Cleanup needs your approval
    (`state/` is ground truth; the alternative is an `is_real_read(row)` filter at read time, section 4).

### Strategy and research
22. **Phase 5 of the signal plan:** run two equity paper books concurrently (doubles alert volume)?
23. **Futures for the chip + Japan names:** should a Nikkei/TOPIX future *replace* the three Japan ETFs
    (FLJP R² 0.95, JPXN 0.87; EWJ/FLJP/JPXN are one exposure three times) or should /MNQ *hedge* the semi
    basket (needs a short leg; nothing in the book shorts today)? No future proxies a single chipmaker
    (/NQ leaves 39–72% of variance unhedged). Record: `reports/futures_proxy_fit_2026-09-25.csv`.
24. **Off-hours coverage, four options (undecided).** Recommendation: 1, then 2 while deciding 3; buy the
    US futures bundle before any Asia equity data.
    1. Re-test IB data sharing after a *fresh paper login* (free): re-run the IB probe on 7497.
    2. Run IB books on daily bars, fill synthesized from the last bar and marked stale (plumbing evidence
       only, no P&L claim).
    3. Buy subscriptions: US futures bundle first; Tokyo needs one before even its bars work; ASX / LSE /
       HKEX separately. Check prices in Client Portal → Market Data Subscriptions.
    4. Reconsider the goal: futures (~23h) plus 24/7 Kraken may cover most of it for one subscription.
25. **Does a market-data subscription belong in the budget?** Exchange hopping level 2 needs one.
26. **Options (the instrument), if ever wanted:** decide the use first (covered calls / protective puts vs
    directional vs vol). It is a project, not a flag (section 4).

### Repo, audit and process
27. **Check `.env.example` for real credentials.** As of 2026-11-03 it looked to hold two; stage by path
    until it's cleaned. Separately, `logs/trading.log` and `reports/logs/paper_qt_*.log` still hold the
    revoked Telegram token (gitignored, your files): purge or redact.
28. **Scope of the no-removals rule.** Your sentence trailed off ("…for reasons not statistical or those of
    social-policy or competition...."), so it is read conservatively: nothing goes without asking. Is a
    statistical reason ever enough on its own?
29. **Keys to add, and when.** `trading doctor` lists them: Kraken's two, Telegram's two, and
    `ANTHROPIC_API_KEY` (which also needs account credit; section 3).
30. **Ledger anchors and retention** (`audit/anchor.py`, `audit/retention.py`):
    - Which key signs the daily anchors? Git has none configured. `--signing-key`, `--ssh`, or `--no-sign`.
      Earlier recommendation: the TradeCard signs the daily root, published to a private repo.
    - Where does the retention archive go? It should be outside OneDrive.
    - Trusted time: every timestamp is the host's own clock. Options: log `time.monotonic()` beside `ts`
      (catches accidents); publish the daily root remotely; an RFC 3161 token over the daily root.
      Recommendation: RFC 3161 plus remote publication.
    - WORM: set read-only on closed day files? Move the ledger out of `state/`?
    - Don't claim immutability before this lands: the chain makes edits detectable, the anchor makes them
      detectable by someone else, only WORM makes them impossible.
31. **Who holds the copyright for a LICENSE file?** `pyproject.toml` names "pouria", so none was added.
32. **The TFSA trades CSV** for the superficial-loss test (`trading audit export --affiliated <file>`,
    columns `account,symbol,side,quantity,time[,venue]`). The file itself is still needed.
33. **The BSM maturation task dies at its scheduled 09:00 start** (`0xC000013A`; runs fine by hand). It is set
    to "Interactive only"; running it hidden needs your Windows password, so the change is yours.
34. **CI scope:** add a second job running the full offline suite on `ubuntu-latest`
    (`--ignore=tests/test_quantconnect.py`)? The POSIX-only daemon test would run for the first time.
35. **`reports/` tracking polarity.** `reports/*.md` is ignored while PNG/CSV/JSON are tracked (78 PNGs,
    ~11 MB), so committed charts have no committed explanation.
36. **`state/STOP_KRAKEN_FETCH` outlives the run it stopped** and silently stops later scheduled fetches.
    Should the driver clear its own sentinel (risk: losing an intentional "stay stopped")?
37. **Desk display: an 8" 1280×800 touch panel** (your target, 2026-09-24). That is a port to a different
    device class, not a display tweak. Does the card stay a minimal tap-to-approve device with the panel
    as a separate dash (the PWA already shows hash, account and status), or does one device do both?
38. **Unanswered:** "unilateral contract", said during the Kalshi work, was never explained.

---

## 2. Waiting on data or time

The accrual clock restarted at zero: the journals did not survive the repo reconstruction (as of
2026-11-01, `state/intel_graph.jsonl` held 27 `traded` edges, mostly test leftovers, no `elevated_in`).

- **Spectral VaR accuracy and error by 5-year window, 2000–2026** (asked 2026-12-14; downloads deferred).
  Built and tested (`BSM_Spectral/var_windows.py`, `tests/test_var_windows.py`), not yet run on market
  data: none is on disk, and FRED, stooq, Yahoo and Cboe are not allowed in the cloud session. Needs a
  daily close CSV per underlying in one folder, starting by early 1998 (the first 504 days only train);
  FRED `SP500` covers ten years only, so SPX from 2000 comes from `^GSPC` or `SPX.csv`. Then run
  `python BSM_Spectral/var_windows.py --data DIR --underlying SPX` and again with `--tail-k 10`; it
  writes `reports/var_windows_<date>/`. Reports, per window, 1- and 5-day horizon and 95/97.5/99% level:
  breach rate, Kupiec and Christoffersen p, mean pinball loss and mean excess past VaR on breach days.
  The synthetic dry run already breaches about 1.6× nominal with the Hill tail, as the tail-index item
  in section 4 predicts.
- **Risk-guard analysis** (`scripts/risk_guard_analysis.py`). Rerun after a week of paper on two venues;
  under that it recommends nothing, and neither should you. Count `RISK_TRIMMED` ledger rows too.
- **Cross-path tiers 4 and 5.** Realized P&L → thesis calibration (~30 days of fills matched to theses);
  prediction evaluation (21-day forward windows after each fire). Nothing validates tiers 1–3 on real
  data yet; `elevated_in` edges accrue only while an overlay provider or `graph_journal.py` polls.
- **OSINT × commodity-proxy study** (spec frozen 2026-09-05). Does OSINT domain elevation precede
  forward returns in 14 ETF proxies (USO UNG GLD SLV PPLT CPER WEAT CORN SOYB TLT IEF HYG UUP VXX) at
  h ∈ {1, 5, 21}? Features per domain: raw scalar, 90-day z-score, persistence count; controls 21-day
  momentum and realized vol; OLS with Newey-West SE; BH-FDR α = 0.10 over 294 tests; EOD OSINT vs daily
  close. Needs ≥ 3 months of intel journal for h = 1, ≥ 6 for h = 5, ≥ 12 for h = 21, counted from when the
  journal actually accrues. Until then build only the proxy pipeline and the regression harness.
- **Agent accuracy.** `state/intel_agents.jsonl` records every debate (upheld and falsified claims), but
  nothing joins claim → trade → realized P&L yet; `as_of` and domain + thesis are the join keys.
- **Strategy-level risk stops**, each only if it improves `sortino_over_dd` in walk-forward:
  `ts_momentum trail_atr_mult=4.0`; `rsi_meanrevert` / `bb_rsi_combo` / `zscore_ou time_stop_bars=20`;
  `atr_channel` / `macd` / `ema_crossover stop_atr_mult=3.0`.
- **Thesis phase 5, `promotion_gate` and replay.** Can be built on stubs now; cannot judge anything for
  weeks. Score each thesis type and action separately on forward returns over `horizon_days`; reuse
  `analysis/labeling.py` and the `risk_lens.verdict` date-rotation null. Count only `replay = false` rows
  recorded before their outcome, after checking the chain. `watch` is never promotable; `entry` gets the
  strictest bar; gate first, then your approval. Report how many pairs were tested (the lens has run
  with no multiple-testing correction since 2026-10-30). Phases 6 (`ThesisOverlay`) and 7
  (`ThesisStrategy`) need the gate and your approval; phase 8 (`mx_*` in fusion) needs recorded L2 and
  narrowing `assert_no_price_inputs`, and the lens audit redone.
- **Thesis threshold drift.** The 2026-09-16 cutoffs (`STRATEGIC_RISK_STRESSED=73`,
  `CONFLICT_EVENTS_ELEVATED=6`) fit one 18-day regime. Four gates have never fired on observed data.
  See the thesis-layer item in section 4.
- **Paper cost defaults are assumptions.** Replace them from `trading audit query fill-quality` once real
  fills exist; the 5 bps slippage is unmeasured.
- **Order types, step (a):** a week of paper on two venues, then `fill-quality`, before any style.
- **Kraken data chain, in order** (both fetchers share Kraken's ~1 req/s tier: never concurrently;
  `scripts/kraken_interleave.py` serializes them; an unattended schedule needs your consent):
  1. *Fetch.* Deep daily history (`fetch_crypto_history.py`) existed for BTC, ETH, PAXG, with XMR under
     way 2026-09-23; remaining ZEC, LINK, then XRP, XLM, SOL, ADA, POL, UNI, AAVE, hours per pair. Tick
     caches (`deepen_kraken_trades.py`) were up to 12.6 days behind. Done when every sleeve pair has a
     `_daily.parquet` and ticks are < ~1 day behind.
  2. *Graph edges* (design only, gated on step 1): `flow_imbalanced` (weight `buy_vol_share − 0.5`) and
     `vwap_gap`, one edge per pair per batch run, never per tick, behind `--emit-edges`. Add both to the
     `Predicate` Literal **and** `DEFAULT_POLICIES` (fast decay: `half_life_h≈24`, `ttl_h=72`).
  3. *Walk-forward on deep data* (`walk_forward_crypto.py`). The 09-08 run (11 of 13 shallow) is protocol
     validation, not evidence. A human edits `CRYPTO_SLEEVE` tiers from the report.
  4. *Calibration of the crypto cells* (`calibration_sweep.py`): crypto `bollinger n_std` (WFE 0.35) and
     `zscore_ou entry_z` (WFE 6.20, degenerate) stayed on the heuristic with n = 3. Extend RSI
     `oversold` to {40, 45}: 35 won at the grid's edge in both classes. Also from the 09-05 review: crypto
     `n_std` may need a higher-percentile band for fat tails; `entry_z` is suspiciously flat across
     classes (recompute from round-trip cost); consider dropping `bullish_engulfing` on crypto; fixed
     income gets `oversold` 35 whatever its duration. A human folds winners into `analysis/calibration.py`.
- **Held-back equity names:** TSM (7 OOS trades), KLAC (8), ARM (5 over 2 folds), BBJP (8), against a
  10-trade minimum. ITA, NOC and GD trade on defaults with ~388 bars, too few for one fold. Japanese tech: 0 of 9 robust on 5 years; a 10-year pull is the cheap next test, and the
  real names (.T listings) need the TSEJ permission.
- **L2 microstructure (held, not abandoned).** Before activating: an L2 source per venue; evidence that
  cold-liquidity periods cost more (realized slippage cold vs hot, e.g. ≥ 2×); ≥ 90 days of density; ask
  before any scheduled collector. Then: the rolling accumulator → deeper heat maps → `LiquidityGate`
  (size multiplier by hour × weekday, trim-only first, fail-open), and depth-aware controls (impact
  estimates, microprice / OFI gating, depth-scaled sizing).
- **Spectral post-GBM queue, WTI:** a two-factor Schwartz–Smith model needs daily front-month futures,
  which FRED doesn't carry.
- **Eigentensor collector** (`analysis/tensor_collector.py`, `scripts/tensor_collect.py`, built 2026-11-05, run by
  hand, nothing scheduled). The eigen-against-tensor test (`reports/eigen_vs_tensor_2026-11-04/`,
  `BSM_Spectral/bsm_eigentensor.py`) found nothing in coskew or cokurt that survives its nulls on five names and 1,224
  bars, and 252 bars cannot tell a stable tensor direction from noise (0.08 of the way from chance to a perfect match
  with dates shuffled). More history is the only way past that. Where signal was being lost: same-date pairing across
  time zones (US-Sydney correlation 0.05 same-date against 0.27 aligned; the collector pairs each US session with the
  next Sydney one and keeps the same-date figure beside it), the calendar join (3%), and rank truncation (little to
  lose). Up to eight names; the universe is SPY GLD TLT and STW.AX BHP.AX on the IB connector (log in once with
  `scripts/ib_connector_login.py`) and BTC/USD ETH/USD on Kraken's public feed. Eigenfidelity and eigenpersistence
  stay (user, 2026-11-05) until the rows can judge them. Unmeasured: bars a feed never delivered, and how each feed
  stamps a Sydney session.

---

## 3. Built but not yet proven (needs a run or a test)

- **One real agent call.** `debate()` on two or three made-up headlines, `domains=("energy",)`, at most two
  calls; record `stop_reason` and usage. 2026-11-03: the key is set; the request returned 400 "credit
  balance is too low". Needs credit. Tool use (phase 3) is proven only against a mocked API.
- **Equity data feed diff, Questrade vs IB.** Every walk-forward parameter, backtest and calibration was
  fitted on Questrade bars, and equities now trade on IB. `scripts/feed_diff.py` (not built): per symbol
  over the overlap, coverage and missing sessions; close-to-close differences in bps (TSX split from US);
  daily-return differences; high/low/open ranges (stops read them); dividend/split adjustment (ENB.TO,
  VDY.TO, SLF.TO). If TSX or adjustment differs materially, re-run the walk-forward on IB bars before an
  IB-fed book is trusted. Then compare one `ts_momentum` and one `bollinger` backtest on each feed.
- **Full resweep** (item 0): warm the cache, then
  `python scripts/sweep_universe.py --tag resweep_full --min 0 --max 1000000 --wf-top 30 --min-bars 900`
  (~50 min), then a human edits `WALK_FORWARD_VALIDATED`. Held names below top-N are research prompts,
  not sells.
- **Trim mode on the size caps:** no paper session has yet shown trim → accept → position open in the fills.
- **Commission reserve in the leverage cap:** unit-tested, not yet seen live.
- **`paper_ib.py` writeup fix:** mirrors the runtime-verified Kraken fix; never run (no IB gateway).
- **Level entry path:** `entry_level` columns are in, but no level setting is in use and the level path
  has no backtest, so none is walk-forward tested.
- **Standing exit config (V1 + V2 + V3, `ts_momentum` exempt) and V4 oversold entry:** running on paper,
  not walk-forward validated. Judge over weeks against no-change sessions on Sortino, return and time in
  market as well as sortino/DD. In-sample it traded ~5 pp of return for ~1.8 pp less drawdown.
- **`composite` and `confirm_*`:** ENB.TO (confirm_bollinger) and XIU.TO (composite) have never
  signalled, so zero runtime evidence. `confirm_*` pass `symbol=None`, so no asset-aware pattern filter:
  needed before any crypto use.
- **Thesis heartbeat and thesis intensity:** unit-tested, not runtime-exercised.
- **`OverlaidBias` (overlay applied to the allocator bias each call):** unit-tested, not runtime-exercised.
  Its [0.1, 3.0] clamp now applies to bias × overlay rather than to the bias alone.
- **IB paper route (`paper_global.py`), per-currency books:** never runtime-exercised. Next: enable the
  TWS API on 7497, probe one quote per venue (live vs error 354), pick a basket per venue, launch. Still
  open: LSE ETFs list on `LSEETF` but `.L` routes to `LSE` (ISF.L / VUSA.L don't resolve); Tokyo needs
  TSEJ permission. A book stopped while its venue is closed can't flatten.
- **IB news → graph:** `IBBroker(port=7496).list_news_providers()`, then
  `paper_ib.py --transport socket --news-providers BRFG,FLY --news-cadence-s 30`; check `mentioned_by` rows.
- **First runs:** `scripts/screen_futures.py --years 2` (TWS 7496, read-only; little value until futures
  data exists); `scripts/sweep_ib.py` (CP Gateway logged in); `scripts/liquidity_heatmap.py`.
- **Basket gate:** only the simulated card signs baskets. A physical card needs a basket prompt kind on the
  wire (a signed-row POST does not exist yet), a screen with venue, symbol count and fingerprint, and a
  `SPEC_VERSION` bump. IB return statistics aren't wired, and the panel's live render was checked with
  stubbed data only.
- **Firmware:** never compiled (`idf.py build`); the 2026-09-13 and 2026-09-23 changes included.
- **Economy domain can't fire on live data:** `worldmonitor._build_snapshot` never fills
  `category_alert_counts`, so the `economy` edge and `_econ_gate` stay silent. With the feed fixed, read
  the real payload and fill the counts, or hook `get_economic_data` / `get_macro_history`. Don't guess the shape.
- **Test hygiene:** a full test run still added ~33 fake `traded` edges to `state/intel_graph.jsonl`
  through `fill_edge` (last checked 2026-09-18). Untested: the futures pipeline, `microstructure/*`,
  `intel/{apply,chart,worldmonitor}.py`, several scripts.
- **Type checks:** `mypy --strict` has not run on recent work (mypy isn't installed); repo-wide it was
  116 errors in 21 files. `uv.lock` lacks the `graph` extra (`networkx`, `scipy`): run `uv lock`.
- **Shadow VaR stage** (`analysis/shadow_var.py`, `scripts/var_shadow.py`, built 2026-11-05, not recording). The
  tensor methods stay off the trade path and earn a place by forward record: each run forecasts a runner's book one
  day ahead under every method in `bsm_eigentensor.fit_methods`, beside the live gate's per-name figure summed, and
  writes `SHADOW_VAR` rows to the shared `var-shadow` stream. Nothing on the order path imports it (tested by import
  and by source). Run by hand after the runner's cache refreshes: `python scripts/var_shadow.py record --stream ib
  --stream kraken`, then `python scripts/var_shadow.py score`. A row counts only if written on a UTC day before its
  outcome bar. On 2026-11-05 nothing could record: the equity book was empty on its last cached bar, and Kraken's four
  names shared 272 returns against the 312 needed. The gate's own figure needs 500 returns a name.

---

## 4. Queued work (not started)

### Influential-buyer alerts: remaining phases
Spec and build status: `INFLUENTIAL_BUYER_ALERTS_SCOPE.md` (§9 phases, §11 and §12 status). Alerts only,
never orders. Built: US Form 4 (P0) and US House trade reports (part of P1, `--house`).

Close out what is built:
- **Fund weights:** save the VOO and IWM holdings CSVs from the sponsors and run
  `trading disclosures-weights --fund … --file … --as-of …`. No real sponsor file has been through it, and
  Vanguard may not offer a CSV. Until then no fund alerts.
- **House live run:** `trading disclosures-scan --house --no-push`, then hand-check some rows against the
  PDFs. Parser has seen five real reports only. Scanned paper reports are skipped, so those members are not
  covered. Decide whether your use is allowed under 5 U.S.C. 13107(c).
- **Purchase alert end to end:** no live purchase has reached an alert yet.

Still to build:
- **P1 rest:** UK PDMR (RNS / FCA storage mechanism), Australia Appendix 3Y (PDF, check the ASX terms on
  automated access). US Senate reports sit behind a terms agreement: accepting it is your call.
- **P2, corporate holders:** US 13D/G and 13F, UK TR-1, Australia 603, with filer-class labelling read from
  the filing only.
- **P3:** Canada (SEDI, no documented API), Japan (EDINET), Hong Kong (HKEX), holdings-register events, and
  `XIC.TO` look-through.
- **P4:** event study of forward returns from the **filing** date, per regime and tier.
- **Built since:** the Tier A/B watchlist (`config/influencers.yaml`). Fill in real names and CIKs.
- **Built since:** `trading disclosures-watch --every-minutes 60 [--house]`, a foreground loop over the scan (Ctrl-C stops it; not a daemon).
- **Not in any phase yet:** quiet hours, running the watch as a service.
- **Probed 2026-12-16, blocked on you:** UK PDMR (confirm the FCA NSM index and fixture notices), ASX terms,
  and 13D/G / 13F need `EDGAR_USER_AGENT` set to record fixtures.

Each new source: confirm the format at the regulator first, with recorded fixtures and a lookahead guard.

### Spectral VaR gate: fix the tail index  🔴 do first
`estimate_tail` builds `SemiParamGPD(z, tail_frac=0.10)` with no `k`, so the tail index is a Hill
estimate (xi_lo 0.36–0.45, at the cap on BTC and ETH). 1-day breach rates at 95 / 97.5 / 99%:

| Underlying | Hill (current) | k = 10 |
|---|---|---|
| SPX | 10.51 / 6.08 / 1.94 | 6.37 / 2.44 / 1.00 |
| BTC | 10.79 / 5.93 / 2.47 | 4.86 / 1.97 / 0.81 |
| USDJPY | 11.25 / 6.88 / 2.80 | 5.52 / 2.71 / 1.00 |
| ETH | 8.67 / 4.94 / 1.73 | 4.32 / 1.90 / 0.75 |
| DJIA | 10.31 / 5.63 / 2.04 | 6.08 / 2.94 / 1.05 |

Do: add `tail_k` to `SpectralVarGate` / `estimate_tail` / `attach_spectral_gate` / `thresholds()` (moves
`risk_check_version`) and `--spectral-var-tail-k`; choose k over {3, 4, 6, 10, Hill} on a tuning split
only, confirm held-out with `bsm_event.run_horizon_backtest(..., tail_k=k)` (Kupiec, Christoffersen,
`paired_power`); check the new VaR is at least Hill's at 99% everywhere, or say where not; rerun h = 5
and h = 10. Done when the 1-day 99% breach rate is inside its Kupiec band held-out for equities, BTC
and ETH, tests cover it, and `BSM_Spectral/RECONSTRUCTION.md` records k and the evidence.

**Then the post-GBM queue:** (1) vol-index dynamics: log-OU for VXN/VXD, a 3/2-type model for VIX/OVX,
dropping the floor; (2) an operational-time clock (crypto weekends carry 0.54–0.66 of a weekday's
variance); (3) long memory (multi-timescale OU, multifractal, rough vol); (4) WTI (section 2). (0) Regime
shocks landed 2026-12-09 as `BSM_Spectral/bsm_hmm.py`: a four-variable Gaussian HMM (r, dlogV, GJR z,
vrp), with up to 10 atoms, each kept only for its held-out log-likelihood contribution. It is fed by the
engine's walk-forward GJR and feeds `spectral_var`. `bsm_event.py` is unchanged and no gate reads it.
Synthetic only (FRED is blocked here):
- in a regime world it brings 5-day coverage back where GJR fails Kupiec (95%: 4.3% vs 8.4%);
- in a GJR world it is wider, and its pinball is worse.

Next: `--data data` on the eight underlyings, gauss and fhs. See `BSM_Spectral/RECONSTRUCTION.md`.

### Forward-look Monte Carlo: GJR-GARCH into a wider book of simulators, a wider HMM latent space  🔴 next session
Asked 2026-12-10: route the GJR-GARCH through a wider book of stochastic simulations, use them to widen the
HMM's latent-space representation, and embed all of it in one forward-looking Monte Carlo that is
precise as well as powerful. Builds on `bsm_hmm.py` and the post-GBM queue above, and stays research
until you decide a gate reads it.

1. **The book.** One interface for every member, `fit(rows before origin)` and then
   `simulate(fit, origin, H, n, seed)` returning h-day state paths (S, v) in the engine's units:
   - GJR-GARCH(1,1) with filtered historical shocks (`bsm_event.fit_gjr` / `gjr_filter`): the baseline,
     and the route every other member is scored against;
   - the post-GBM members: log-OU for the vol index, 3/2 for VIX/OVX, multi-timescale OU and rough vol,
     and the operational-time clock (crypto weekends);
   - Heston and Bates (jumps), so options reprice off a stochastic-vol law;
   - the 4-D HMM itself.
2. **Wider latent space.** Each member contributes its one-step-ahead standardised residual as an HMM
   observation, as `z` does for GJR today (e.g. `z_ou`, a jump indicator, vol-of-vol). A dimension is
   kept by the rule the atoms already follow: only if it earns held-out log-likelihood beyond two
   block-bootstrap standard errors. Atoms stay capped at 10, and every GJR input stays the forecast made
   before the day.
3. **The forward-look Monte Carlo.**
   - **Mixture:** a mixture over the book, conditioned on the HMM's filtered regime at the origin, with
     member weights set by walk-forward held-out log score (stacking). A member that does not earn its
     weight gets 0 and stays listed, never dropped.
   - **Book revaluation:** paths revalue the journal's actual positions, read from `state/`, never
     recomputed.
   - **Outputs:** P&L fan per horizon, VaR and ES, drawdown distribution, and the probability of reaching
     the kill-switch drawdown before H.
4. **Precision.**
   - **Variance reduction:** common random numbers across members, antithetic draws, a control variate
     from GJR's closed-form h-day variance, and Sobol quasi-random draws for the Gaussian legs.
   - **Reported error:** each VaR and ES comes with its Monte Carlo standard error (sectioning).
   - **Recording:** n and seeds are recorded with every run.
5. **Validation:** walk-forward, non-overlapping windows on the eight underlyings (`--data data`, section
   2). Score Kupiec, Christoffersen, pinball, CRPS and `paired_power` against GJR scaled and path and
   against today's HMM. Synthetic evidence is labelled synthetic; FRED is blocked here.
6. **Wiring:**
   - `bsm_event.py` is untouched (its hash is `risk_check_version`), and no gate reads the Monte Carlo.
   - A CLI command writes a run to `state/` and the WebHUD serves the newest one read-only
     (`/v1/sim/forward`, never computed on request).
   - The web app's Monte Carlo page (`/app/simulations` in `contracts/webhud_routes.v1.json`) draws it,
     marked research.

Done when the mixture's 5- and 10-day 99% VaR is inside its Kupiec band held out on equities, BTC and
ETH, it beats GJR path on pinball (or it says where not), and `BSM_Spectral/RECONSTRUCTION.md` records
the weights and the evidence.

Item (1) was tested 2026-11-06, research only (`BSM_Spectral/bsm_spacetime.py`,
`reports/spacetime_greeks_2026-11-06/`): log-OU has the lowest AIC on VIX, VXN, VXD and OVX, so it, not 3/2, is
the candidate; walk-forward on a digital's 5-day model P&L it beats the random walk by 2.0–5.2% on pinball, each at
Holm-adjusted p < 0.0001. Ship it with the tail fix above as one `bsm_event.py` change, so the gate's version moves once.

### Order types: minimise spread and slippage
Every order is a market order (`Router.submit` hard-codes `OrderType.MARKET`); `PaperBroker` ignores
`orderType`. Styles per venue and asset class in `trading.yaml`: `market`; `marketable_limit` (far touch
plus a cap, IOC); `passive_limit` (join the near touch, reprice, then cross or give up); `venue_algo` (IB
`MIDPRICE` / `PEG MID`). Exits stay marketable. Touches: `order_style` on `OrderIntent` plus a gate check
of the limit; a working-order manager (poll, reprice, cancel, nothing left resting at stop); paper
limit fills only when the market trades through, with a queue haircut; ledger events `ORDER_WORKING`,
`ORDER_REPRICED`, `ORDER_UNFILLED` (add to `LedgerEvent` first); the in-flight guard and once-per-bar
rule; `CostModel` by style; pending orders counted by the allocator and rebuilt on `--resume-session`.
Sequence: baseline (section 2) → `marketable_limit` → working-order manager and `passive_limit` → venue
algos. Done when `fill-quality` all-in cost falls against the market baseline with the miss rate
reported beside it, paper and money agree within a stated band, and every order re-verifies and replays.
Decisions 10–13 first.

### Signal system for the equity book (V-layer)
Goal: one `SignalPolicy` per strategy family deciding which entry/exit legs run, each backed by
pinned-parameter walk-forward net of costs, replacing the `--*-exempt` flags. Ground rules: OOS
`sortino_over_dd` primary, shown with Sortino, return and time in market; realistic costs and a 2×
stress gate; pinned-param WF (`scripts/calibration_sweep.py` protocol); small a-priori grids with a
config count and a noise band; adopt only with WFE ≥ 1.0 and enough OOS trades.
- Phase 0: exit-reason attribution in the backtest engine; the `SignalPolicy` object, journaled per
  intent; widen family baskets with registry equities.
- Phase 3 grids: V1 `arm_atr` {0.75, 1, 1.5} × `giveback_min_atr` {0.75, 1, 1.5} × `full_atr` {3, 4, 6};
  V2 pattern set {8 mirrors, strong 3-bar} × `min_gain_atr` {0.5, 1, 2}; V3 `rsi_level` {70, 75, 80} ×
  `bb_std` {2, 2.5}; V4 (trend only) `rsi_level` {25, 30, 35} × `bb_std` {2, 2.5} × candle confirm.
  Adoption: beat "strategy only" by more than the noise band; Sortino no worse than −0.05; return
  give-up ≤ 3 pp/yr; WFE ≥ 1.0; still ahead at 2× costs. Output
  `reports/signal_policy_calibration_<date>.{csv,md}`.
- Phase 4: resolver picks each symbol's policy; CLI flags become overrides; alerts name the leg.
- Phase 5: concurrent A/B, ≥ 4 weeks (decision 22).
- Params loose ends: journal the resolved params per intent in `paper_orders.jsonl`; `confirm_*` wrappers
  can't take their base strategy's registry params; A/B `--params default` vs `calibrated` (not promotion
  evidence).

### Intel thesis layer: fix inputs and gates before adding theses
Two of eight theses fire, both near-constants; four are gated on values the feed has never reached.
Ordered; 1 blocks 2 and 4.
1. Degraded-row detection: 89 of 336 overlay rows carry no strategic-risk or VIX yet say
   `degraded: false`. Fix where the flag is set and add an `is_real_read(row)` used by every replay.
2. Trailing-percentile gates (top decile of the last ~90 days of real reads, with a minimum sample and the
   current constants as fallback). This changes position sizes via the live-loop trim: measure first.
3. New inputs, each with coverage stats and a percentile distribution first: VIX via IB; VIX term
   structure (VIX vs VIX3M); credit spreads (HYG vs LQD vs IEF); a cross-asset correlation spike (top
   eigenvalue share).
4. Score the layer: thesis onsets vs no-thesis baseline on `THEME_EXEMPLARS` at 1/5/20 days, net of costs.
   If trims show no edge, the answer is fewer theses and a smaller trim.
Also: `THEME_EXEMPLARS` overlaps 8 of 32 validated symbols and one crypto pair, so most names can never
be trimmed by a thesis (accepted as is, 2026-11-03); `enrich_with_agents` calls `debate()`, so it can't see
debate errors (`run_debate()` can).

### RMT eigen representation into the live layers
`analysis/rmt.py` is research-only; every live correlation is a raw sample estimate. In order:
1. Denoise the heat gate's correlation (`portfolio_risk(method="corr")`) with the MP filter. It changes
   when the gate binds, so A/B it and count verdict flips.
2. Eigen-aware entry ranking in the parallel allocator: discount conviction by loading on the top
   eigenvector, so two names on one direction don't take both free slots.
3. Top-eigenvalue share as a thesis input (after the thesis layer earns its keep).
Pin and record the MP estimator and lower cut (sigma² once collapsed 1 → 10 signal modes on crypto).

### Dynamic portfolio holdings, managed every poll
Weights are decided once and left alone (2026-09-23: VDY.TO reached 63% of equity with no gate breached).
Compare held vs target weight each poll on live marks; copy `risk/hedge.rebalance_delta`'s no-trade band;
route through `Router.submit`. Constraints: cost first (each leg clears the round-trip-cost ratio an entry
must); trim-only first; never fight an exit or a re-entry lockout; journal target, held, band and
decision per symbol per poll. Judge by A/B of rebalanced vs not on `sortino_over_dd` net of extra fills,
max single-name weight and turnover. Verify per-session attribution on a live rebalancing session.

### Widening the book (user direction 2026-09-25, none started)
- **A. Strategy capacity.** 44 strategies, the equity map uses 7, crypto 5; the bottleneck is 6 slots, not
  strategies. Inventory which have ever been walk-forwarded (the 17 `candle_*` likely not); pinned-param
  WF per family cell; promote only on WFE ≥ 1.0, enough trades, beating the incumbent beyond the
  fold-to-fold spread, still ahead at 2×; then symbol by symbol.
- **B. Currency sleeves.** Reopens two closed decisions (FX pairs; FX single-name sleeve). Cheap,
  policy-compatible path first: currency ETFs (FXE, FXB, FXA, UUP, CEW.TO) under the equity protocol.
  Native pairs need a pair feed and a real per-pair spread in `execution/venue_costs.py` first. Must
  beat simply running the hedge overlay, net of 2× costs.
- **C. Exchange hopping after the US close.** After 16:00 NY it is Asia first (ASX, Tokyo 20:00, then
  HK), London pre-dawn. Build from `Venue.sessions`, handling DST drift. Blockers in order: live quotes
  (error 354), Tokyo permission, `LSEETF` routing, per-venue costs (UK stamp duty 0.5% on shares, ETFs
  exempt). Then one venue at a time: ASX, SEHK, LSE, Tokyo. No overseas book trades until quotes, lots,
  conversion and costs are each verified. Level 4 (24h scheduler, non-overlapping correlation) is a
  hypothesis until levels 2–3 have live evidence. `_infer_stock_venue` falls back to SMART/USD for an
  unknown suffix (`.T`, `.HK`, `.DE`): fix before level 2. Known limits of what's built: no holiday
  calendar (a holiday reads as open), `SessionRouter`'s intent queue is in memory (lost on restart), and
  the US-centric OSINT overlay gives Asia and Europe names no region-specific intel.
- **Futures proxies, if taken up:** probe whether OSE index futures return data on the paper login; add
  per-contract futures costs to `venue_costs.py`; /NKD (USD) vs OSE Nikkei (JPY); size against the
  vol-scaled cap (micros only on a $100k book).
- **Options:** symbol grammar and chain resolution → multiplier through the paper fill path → Greeks on
  the quote model → an options-aware sizer → a paper book. Needs OPRA (decision 26).

### Audit ledger
Still unemitted: `INTENT_DISPLAYED` (the store must record the card's first fetch: a small
`approval.db` migration plus a touch in `pending()`), `SIZED`, `CARD_REGISTERED`, `CARD_REVOKED`,
`FUTURES_ROLLED`. The firmware fingerprint line waits on decision 37.

### Costs
The backtest engine's `CostModel` and the live gate's `VenueCostModel` are separate, so backtests and the
gate don't share one cost source. Add an FX spread entry when the currency-sleeve work needs one.

### Dependencies
Cap every runtime dependency at the next major from the lockfile; move `ib_insync` (unmaintained) to
`ib_async`; declare PyJWT (used by `ib_web.py::_mint_client_assertion`).

### IB
- **OAuth 1.0a for CP Gateway** (~4–6 hr), blocked on your setup: consumer key, a **rotated** token and
  its secret (decision 1), a local RSA-2048 signing key with its public half uploaded to IBKR, and IB's DH
  constants. Build: `OAuth1Auth` in `brokers/ib_web.py`, `--auth oauth1` on `paper_ib.py`, empty-default
  secret fields, respx tests, `.env.example`. Never put the token in chat.
- **Futures continuous contracts via the socket API (Alt B):** IB Web has no expired-contract data; TWS
  `reqHistoricalData` does. Rewrite `data/ib_futures_history.py` on the socket path; calendar and
  continuous builder are ready.
- **Symbol atlas migration** (sleeve entries onto `canonical_id`, absorbing the `asset_spec` registries),
  only if a cross-venue trade is proposed.
- `LiveMonitor` and the basket gate are still single-broker (numeraire per broker).

### TradeCard (§11)
- `feat/tradecard-settings`: signed `SettingsChangeIntent` → `POST /v1/settings` → mutate `trading.yaml`,
  journaled with verdict `S`; on the card a SETTINGS menu and NVS-enforced Tier-A rules.
- Hardware: no schematic, BOM or PCB; no secure element (key in NVS; target ATECC608A or the S3 DS
  peripheral); no power path or enclosure; no display or input sourcing; no RF certification or antenna.
- Firmware: no TLS card↔WebHUD; no deep sleep; no CENTER detail view (`GET /intel/{ref}`); trust-on-first-use
  pairing; no OTA; no factory reset; no fault UI; no passbook search; no long-press handling.
- VS engine: rules only (no optional LLM narrator); no confidence or attribution; no historical-comparison
  clause; no verdict feedback loop; `state/intel_writeups/` grows unbounded; no FR/EN; strategies don't
  emit `score` / `rank` / `r_multiple`.
- API: no SSE/WebSocket push, admin listing, rate limiting or CORS controls; mTLS per card is the
  production target.
- Card UX (the web app's onboarding is `/signup`, landed 2026-12-10): no on-device onboarding, queue preview, "why" screen, haptics or LED, PIN, timeout warning, passbook filter,
  language or accessibility sizing.
- Connectivity: Wi-Fi only; no status indicator, offline queue, on-device network config, mDNS,
  captive-portal handling, WebHUD handoff or card→WebHUD health telemetry; no scripted remote path.
- Sequencing: firmware → secure element once firmware signs via I²C → strategy `MarketContext` adoption →
  UX and connectivity once the card is physical.
- Port.os bridge (v1 read-only landed 2026-12-09, `docs/PORTOS_BRIDGE.md`): device-side writes (hold,
  cancel; each a scoped token plus a `LedgerEvent` first); a bridge token in `deploy/compose.yaml` and
  `mint-secrets.sh`; the card reporting its own screen; one telemetry and token story across the WebHUD and
  the agent; the EmergentExtraction adapter, once its code is in reach.
- Desk panel ATLAS (landed 2026-12-09, SPEC_VERSION 1.3.0): every meter bound to a chart and a BI function,
  `/v1/atlas/{bindings,meters/{id},query}`, the Port.os Desk Panel rows run (400/400). Open: 13 of 120 meters
  have a journal behind them, the rest draw empty until heat, VaR, IB access and the device are journaled;
  the panel's full token also reaches `POST /v1/basket/propose` (queues a proposal, approves nothing), so a
  desk scope belongs with the token-scope fix; the Desk Assistant could answer from `/v1/atlas/query` with
  the rows, once a read-scoped token opens the atlas routes.
- Published brief: <https://claude.ai/code/artifact/9567c2ac-b2bd-4797-adf5-2edbce2a4d90>
- WebHUD web app (landed 2026-12-10; the shim renamed WebHUD, old names kept as aliases; `webhud/`, 48 pages
  in `contracts/webhud_routes.v1.json`, app database SQLite or Postgres, onboarding at `/signup`). Open:
  - Prove the Intel drawer's focus trap, Esc and focus return in a browser: the test session had no
    `intel_ref` rows, so the drawer never opened. Code is `useFocusTrap`; the check is in the UX audit list.
  - `/app/simulations` names `/v1/sim/forward` as its future source: the forward-look Monte Carlo above.
  - The zip's write controls (live-mode toggle, kill reset, intent buttons) were left out on purpose and
    stay out: each would be a scoped token and a `LedgerEvent` first, like the bridge writes.
  - The full token opens the app's own writes (prefs, layouts, onboarding) as well as everything else; a
    desk scope belongs with the token-scope fix above.
  - Taste nit: on the Command centre a meter card's "Show readings" wraps under its source line when the
    source is long (Drawdown), and sits beside it otherwise (NAV).
- WebHUD, 2026-12-11 follow-up (landed): Day theme for the public site and sign-in, Space theme inside the app
  (server-stamped `data-theme` from the contract; the Settings preference applies to the app only); the app's
  navigation is one vertical list (`shell/AppNav.tsx`: rail from 1024px, slide-over sheet below); the Command
  centre gained panels for approvals, passbook, ledger integrity, refusals, the atlas in plain words
  (`app/AtlasAsk.tsx`), this host and the analyst desk; the **AI analyst paper desk** (`intel/analyst_desk.py`,
  `trading analyst`, `THESIS_FILED`/`THESIS_UPDATED` in the `thesis` stream, `/v1/analysts*`, pages
  `/app/analysts` and `/app/analysts/catalysts`, skill `.claude/skills/analyst-desk`). Open:
  - No analyst has filed on a real host yet: the desk is empty until one does. The render used a labelled
    specimen desk in a scratch ledger, never the repo's `state/`.
  - Nothing scores an analyst on P&L. The roster counts only closed theses and their stated outcomes; a paper
    P&L per thesis needs the linked intents' fills, marked by a source nobody has chosen yet.
  - The thesis drawer proved `useFocusTrap` in a browser (focus enters the dialog, Esc closes it); the Intel
    drawer above still needs a row to open it.
  - `trading backtest` writes markdown only; CLAUDE.md says it writes an equity-curve PNG too.

### Spectral VaR breach feedback: built 2026-12-14, off until turned on
`risk/var_feedback.py`, wired through `SpectralVarGate`, `spectral_var_feedback` / `--spectral-var-feedback`
(needs `spectral_var_cap`), `LiveMonitor(on_symbol_poll=...)`, ledger events `VAR_FORECAST` and `VAR_MATURED`
on the shared `var-feedback` stream. Your choices: factors both ways 0.5x-2x, a daily forecast for every
monitored symbol, one factor per symbol, a CUSUM alarm jumps to 2x, "fast" gains (kp 0.2, ki 0.5), one record
per venue shared by paper and money, a model change starts fresh. Tested (`tests/test_var_feedback.py`), not
yet run on a session. Open: (1) with the Hill tail the factors will mostly sit high, correcting that bias;
ship the tail-index fix above first, which also restarts every factor (new model fingerprint); (2) the gains
were chosen, not fitted: check them on `BSM_Spectral/var_windows.py` once 2000-2026 data is on disk; (3) the
poll fetches ~1100 daily candles per symbol at most hourly, so watch IB Web's rate limit on a wide book.

### Gaps found against the Quant Research Decoded posts (2026-12-14)
From a check of the Instagram account's posts against this repo (research only; nothing here touches
the order path).
- **No SPDE (stochastic partial differential equation) model.** The nearest is the Itô generator and
  Dynkin horizon moments in `BSM_Spectral/bsm_spacetime.py`, and the Kramers-Moyal coefficients in
  `BSM_Spectral/bsm_microstructure.py`. All of these are finite-dimensional; nothing evolves a whole
  surface or density with noise.
- **STARK_5.3 ("where is probability mass flowing?"): compute the Kramers-Moyal D1–D4.**
  `bsm_microstructure.kramers_moyal` already gives D1..D4 on quantile bins of one tick-level series.
  Still to do: compute them across the state on daily and intraday bars (not just ticks), take D1 as
  the drift and D2 as the diffusion of a Fokker-Planck equation, and from them get the probability
  current, i.e. where mass is flowing. Use D4 (Pawula) to say where a diffusion description fails
  because of jumps.
  - **Built 2026-12-16:** `BSM_Spectral/bsm_kramers_moyal.py`, tests in `tests/test_kramers_moyal.py`.
    State: deviation of log price from its trailing moving average, in units of the window's vol
    (past bars only). D1..D6 with standard errors at several bar sizes; Fokker-Planck flow and fixed
    points from smooth fits of D1 and D2; Pawula ratio K = mu4 / (3 mu2^2) with Bonferroni bootstrap
    bounds as the jump flag, and jump size and rate from the cumulants (kappa4, kappa6).
  - The trend state reverts toward 0 even for a random walk (the average catches up), so D1 is read
    net of a surrogate null: the symbol's own returns shuffled in time. The flow uses that excess.
  - First reading, daily (local panels, window 63): MSFT, GLD and BTC show no 1-bar excess drift
    beyond a random walk's in any bin. The jump flag fires above trend for MSFT, far above trend for
    GLD (K about 5.8), and in two BTC bins. Synthetic 1-minute bars give the known answers: a pure
    diffusion flags nothing and has no excess drift; jumps flag every bin and fade by 15-minute bars.
  - Still open: real intraday bars (no data locally; the `vendor_drop` source in
    `bsm_microstructure.py` is the way in), and a cross-section over the whole panel. Small:
    `bsm_microstructure.simulate` draws a bar's jumps as count x one normal rather than a sum of
    normals; harmless at its rate (1/600 a second), wrong if the rate is raised.
  - **Drawn 2026-12-17** as 3D surfaces of p(t, x) and J(t, x) from `flow` (BTC, MSFT, GLD; daily
    panels, window 63, 8 bins, 1-bar increments, 20 bars ahead). The excess drift was within two
    standard errors of zero in every bin for all three. Jump flags: BTC 2 bins, MSFT 2 (above trend),
    GLD 0. GLD's top bin has K 5.47 but its bound did not clear 1 in this run, while the 12-16 reading
    above says the flag fires far above trend for GLD: check which settings that reading used.
- **Note (2026-12-16): "GJR-GARCH process is the only model within the stochastic processes
  dictionary."** The dictionary is not in this repo. To check against it: besides GJR-GARCH
  (`bsm_event.fit_gjr`, the spectral VaR gate's filter), the repo fits state dynamics for implied vol
  in `bsm_spacetime.py` (`fit_log_ou`, `fit_three_halves`, `fit_random_walk`), simulates jump
  diffusion in `bsm_microstructure.simulate`, and uses OU and compound-Poisson jumps as test processes
  in `tests/test_kramers_moyal.py`. None of those is a fitted model of returns on the order path.

### Engine: the series-trust gate checks the wrong draws (found 2026-12-16, bansal_spectre)
- `bsm_event.risk_vector`'s repriced gate trusts Taylor-4 when it is within 5% of exact repricing on
  the Gaussian 99% circle, but `spectral_var` then evaluates the VaR over whatever draws it is given.
  With the gate's GPD tail draws, Taylor-4 understates the exact 99% VaR inside the trusted region:
  up to 16.9% for the 3-month digital (spot 111, 21-day horizon: 0.327 vs 0.393), against at most
  about 6% under Gaussian draws. At the gate's own setting (spot 100, 1 day) the two agree.
- Not on the order path: the live gate (`risk/spectral_var.py`) prices a position in the underlying,
  which needs no Taylor series. Research numbers that use option positions with tail draws are affected.
- Fix to decide: make the gate compare Taylor-4 with exact repricing on the VaR's own draws (or at
  their 99% quantile ray), not on a Gaussian circle. It changes `bsm_event.py`, so the engine hash and
  the Router's `risk_check_version` move: a deliberate change, not a quiet one.
- Seen in `reports/bansal_spectre_2026-12-16/bansal_spectre.png` as the step under the white seam;
  `BSM_Spectral/bansal_spectre.py` saves the grid, exact VaR included, beside it.

### Fix first: the intel feed is down

0. 🔴 **WorldMonitor has moved, so the overlay and persistence gate have no feed.** Checked 2026-11-01:
   `initialize` at `DEFAULT_URL` (`intel/worldmonitor.py`) returns `410 Gone` with "Use
   https://worldmonitor.app/mcp". `__aenter__` raises, so every refresh fails and the provider has no read:
   every runner behaves as if the overlay were off, while its startup line says it is on. No new
   `elevated_in` edges get written either. The key is set. The new host answered a keyless `initialize` and
   `tools/list`; the key has not been sent there, pending the user's OK.

### Fix before any live or autonomous run

### Wealth management layer (user direction 2026-12-12, none started)
Two items, as asked. Item 2 has a first slice (below); item 1 and everything else is undesigned.

1. **LSTM ledger layer for wealth management, per user investment goals.** A ledger-style record of each
   user's goals and holdings, with an LSTM over it that serves those goals.
2. **Inverse-log modelling of transmissions, proportionate to their asset-specific time horizons.** Each
   asset class carries its own horizon, and a transmission's weight is modelled by an inverse-log
   relationship scaled to that horizon.

**Item 2, first slice built (2026-12-13):** `models/transmission.py` + `tests/test_transmission.py`. Pure functions,
advisory only, wired into nothing (no gate, size or order reads it). Your direction: resolution ns for 0DTE and ms
for long-expiry (bonds, equities). Built as: resolution is log-linear in the asset's horizon, 1 ns at <= one
session (6.5 h) and 1 ms at >= 1 year (clipped, so a 10y bond is still 1 ms); the transmission weight is an
inverse-log decay of lag in that asset's own resolution, `w = 1 / (1 + ln(1 + lag/res))`. Confirmed by you
2026-12-13: "inverse log" means this kernel, and the ns/ms anchors are the resolution of the model, not a claim about
measured latency. This framework polls on a seconds cadence with ~ms clocks, so ns lags can only be
modelled on a synthetic or future high-frequency feed, never observed here. **Transmission defined (2026-12-13): overlay class-scalar
changes**, i.e. how a change in one class's overlay scalar spreads to the other classes over time. Built:
`intel/overlay_transmission.py` (+ `tests/test_overlay_transmission.py`, `scripts/overlay_transmission.py`). It reads
`state/intel_overlay.jsonl` via `intel.history.load_journal` (degraded reads dropped) and gives, per ordered class
pair, T = kernel-discounted later response of the target per unit move of the source, weighted in the TARGET's
resolution. Limits: every class comes from one snapshot, so same-read moves are mechanical and excluded (reported as
`coincident_share`); the journal cadence is the overlay refresh (900 s), so nothing finer is observed; under 8 source
changes a pair is `n/a`. Class horizons in `CLASS_HORIZON_S` are ASSUMPTIONS (equity 1y, fixed_income 10y,
precious_metals 1y, future/commodity 30d, fx 2d, crypto 7d): replace with measured holding periods. Next: run
`python scripts/overlay_transmission.py` on the machine that holds the real journal (none in the cloud checkout),
then decide whether any pair is worth a backtest as a research feature. Nothing is wired into a gate.
Item 1 (the LSTM ledger layer) is not started.

Open questions to settle before building (not answered yet):
- "Ledger" here: a new per-user goals and holdings record, or an extension of the audit ledger? The audit
  ledger is hash-chained and order-path; a new event must be added to `LedgerEvent` first and a ledger row
  is never edited. Keeping this separate from it is the cleaner default, but it is your call.
- ~~"Transmissions": what propagates?~~ Answered 2026-12-13: overlay class-scalar changes (see above).
- Inverse log of what: the elapsed time since the shock, or the time horizon itself?
- Per-user scope: how goals are expressed (target, date, risk tolerance) and where they live. The framework
  is single-owner today.

Starting points that already exist: `models/lstm_transformer.py` (needs the optional `deep` extra, `torch`,
which is not installed in the cloud session), `intel/graph.py` edges and `GRAPH_INFLUENCE_SCOPE.md` for
propagation, and `analysis/universe.py` for per-asset tiers.
Constraints: data-first (accrue before wiring anything into gates), the model may only advise and never
bypass `Router`, and no removals without your express permission.

### Field models: diffusion, Laplacian waves, geometric tendencies (user direction 2026-12-17; Step 1 code-complete)

Four research steps (three model families, plus a regime clusterer over them), each in its own module
under `analysis/` and each **research only**: nothing here places, sizes or gates an order, the Router
and runners never import it, and wiring any of it in needs a pre-registered test it has passed plus your
go-ahead (same rule as the quantum engine and the analyst desk). Each step ships a synthetic-data
round-trip test and a lookahead guard (`signals.generator.no_lookahead_check`), and writes a report to
`reports/`, never to `state/`. The five-field and five-granularity surfaces drawn in session on
2026-12-17 are illustrative, not a result.

**Step 1: Diffusion (heat kernel on the asset graph).** ❌ **Failed its pre-registered test,
2026-12-17** (`reports/field_models/step1_2026-12-17/report.md`). Frozen in
`docs/FIELD_STEP1_DIFFUSION_PREREG.md` before the look, run once by `scripts/field_step1_diffusion.py`
on the crypto panel's 288 test bars (2025-12-07 to 2026-09-20; 1.97 years in all, so overfitting risk
flagged). Denoised graph, t = 1, mean per-bar IC with 95% block-bootstrap intervals:
- Diffusion IC +0.018 [-0.021, +0.053]: not above zero.
- Minus lag-1 operator +0.024 [-0.018, +0.074]: not above zero.
- Minus own-lag -0.012 [-0.029, +0.001]: diffusing did slightly *worse* than doing nothing, and at the
  secondary t = 0.5 it was worse with the whole interval below zero (-0.006 [-0.014, -0.001]).
- No forecast on the page had an IC interval above zero, the baselines included: this window held no
  next-day cross-sectional predictability for any of them to find.
- Why it could not have worked here: the training graph linked 98% of asset pairs and every half-life
  sat at 0.70-0.71, so the graph was nearly uniform (market mode). On a uniform graph diffusion only adds
  a common term to every asset, which a cross-sectional IC ignores, so the forecast was close to own-lag
  with a little smoothing. Raw and denoised graphs gave the same numbers to 3 decimals.
- Never re-tune it on these bars. Leads, each a new pre-registration on fresh data: the market-mode
  removed graph (item 4 below), and the news co-mention graph.
1. Build the normalised graph Laplacian `L = I - D^(-1/2) W D^(-1/2)` from the training window's
   correlation (raw, or RMT-denoised by `analysis/rmt.py`), not from `analysis/graph_adapter.py`, whose
   graph is news co-mentions. Check that it is symmetric, PSD, with one zero eigenvalue per connected
   component. (A news-graph variant is a separate pre-registration, below.)
2. Diffuse a shock vector: `u(t) = exp(-tL) u0`. Output per symbol: how much of a shock at A reaches B
   at horizon t, and the half-life of the spread.
3. Test: does the diffused shock predict next-bar cross-asset returns better than the raw lag-1
   correlation? Pre-register t, the horizons and the metric before the first look. Under 2 years of data,
   flag overfitting risk.

**Step 2: Laplacian waves (spectral modes and propagation).** ❌ **Failed its pre-registered test,
2026-12-18** (`reports/field_models/step2_2026-12-18/report.md`). Frozen in `docs/FIELD_STEP2_WAVES_PREREG.md`
and committed (`c0b5642`) before the look, run once by `scripts/field_step2_waves.py` on the equities
panel (37 assets, train 2020-09 to 2024-03, test 2024-04 to 2026-08). Raw graph, market mode removed:
- Met: **dispersion**, Spearman +0.44 [+0.07, +0.59]. Smooth modes persisted and rough modes reversed
  in the order `omega_k = c sqrt(lambda_k)` predicts (c = 1.58, crossover at lambda 0.99).
- Not met: wave IC +0.008 [-0.016, +0.030]; wave minus own-lag +0.003 [-0.015, +0.020]; wave minus free
  AR(2) lower end -0.027, below the -0.01 bar. No forecast on the page, baselines included, had an IC
  interval above zero.
- So the ordering is real but too weak to forecast with: damping r = 0.035, every predicted lag-1
  autocorrelation under 0.07 in size, 29 of 37 modes indistinguishable from white noise.
- The cross-mode coupling was not contractive (||J||_2 = 1.08) and was refused. Interference intervals
  included zero. The denoised graph (context) gave the same picture (dispersion +0.28 [+0.03, +0.43]).
- 680 zero-return cells (repeated closes where Canadian and US holidays differ) were left in, as frozen.
- Never re-tune on these bars. Lead, as a new pre-registration on fresh data: the dispersion ordering
  alone, as a mode-energy feature for Step 4, rather than as a forecast.
Original plan:
1. Eigendecompose `L` (reuse the `analysis/rmt.py` spectrum). Low modes are market-wide and sector
   moves, high modes are idiosyncratic. Report mode energy through time.
2. Wave form `u_tt = -c^2 L u` per mode, so each mode has a frequency `omega_k = c sqrt(lambda_k)`.
   Fit `c` out of sample and see whether the lead-lag in `scripts/lead_lag_measure.py` sits on the
   predicted frequencies. A mode with no stable frequency is reported as noise, not forced.
3. Interference check: where two sources overlap (two sectors shocked together), compare the sum of the
   modes to the realised joint move. No coupling that fails `||J||_2 < 1` (contractive) is accepted.

**Step 3: Geometric algo tendencies (curvature and flow).** 🟡 **Built 2026-12-18, not frozen, not run.** Module
`analysis/graph_curvature.py` (Forman-Ricci primary, Ollivier-Ricci with a transport memory for later),
11 tests; draft pre-registration `docs/FIELD_STEP3_CURVATURE_PREREG.md`. Your choices: run later on unseen
bars, two-sided, the real forecaster B as baseline (its two inputs, GJR stand-in for the vol index), B's
terciles kept.
- The baseline also carries the current cross-cluster level: without it, curvature beat B on pure noise
  by proxying the target's mean reversion.
- **Low power, recorded rather than designed away:** a planted precursor moved Forman by about one sd
  but never survived into a tercile forecast end to end, so the round-trip test is split (curvature
  separates the precursor; a target that follows curvature is found). A fail will say little.
- Ollivier: about 75x slower than Forman, weaker on the precursor (effect 0.2 against 1.0), memory hit 0.9%.
- Removing the market mode erases cluster structure when there is no market factor (synthetic only).
- Before freezing: the unseen bars and test length, window/horizon (lead must match horizon), and when
  Ollivier takes over.
Original plan:
1. Edge curvature (Ollivier or Forman Ricci) on the same graph, from `analysis/curvature.py`'s
   conventions where they apply. Negative curvature marks bridge edges where contagion crosses
   clusters, positive marks tight clusters.
2. Tendencies, derived and never stored: ridge and saddle detection on the return surface (symbol x
   horizon), and drift of the curvature through time as a regime read.
3. Test: does a curvature drop precede a rise in cross-cluster correlation? Compare against the 2-atom
   regime forecaster B (model `"B"` in `quantum/panel.py` on `main`), which it has to beat to count.

**Step 4: Regime-switch k-means (clusters the Steps 2 and 3 readings).**
1. Features per bar, all from Steps 2 and 3 and all lagged one bar (checked with `no_lookahead_check`):
   low-mode energy share, high-mode energy share, mean edge curvature, and the share of
   negative-curvature edges.
   Standardise on the training window only.
2. Fit k-means on a rolling or expanding window for k = 2 to 4, with a fixed seed and several restarts.
   Choose k by silhouette on the training window, never on the test weeks. Label the clusters after
   the fit by their feature centroids (calm, trending, stressed), never by their returns.
3. Switching: a bar's regime is its nearest centroid, with a minimum dwell (pre-registered) so one-bar
   flips don't count as switches. Report the transition matrix, the dwell times, and centroid drift
   between refits, since an unstable centroid means the regimes are not real.
4. Test: the regime has to explain next-period volatility or cross-asset correlation out of sample
   better than the 2-atom forecaster B (model `"B"` in `quantum/panel.py`). If it does not beat B, it
   stays a diagnostic and nothing else.

**Order and gates.** Step 1 first (smallest, and Steps 2 and 3 both need `L`). Step 4 last, since it
reads their outputs. Each step needs its own frozen pre-registration (constants, windows, pass bar)
committed before the run, and a failed test is recorded as failed, with the constants never re-tuned on
the same weeks. Output stays in shadow for 12+ weeks, then the §17 promotion gate, then your approval.

**Left from the 2026-12-17 session, in order.**
1. ✅ **Step 1 frozen and run: FAIL** (above). The freeze could not be a commit, because the repo is
   mid-merge; the report records the SHA-256 of the pre-registration, the module and the script as they
   stood at the start of the run (all three still match). The merge is now resolved: commit them with
   the report, and leave the pre-registration file unedited so its hash still matches.
2. **Data: hourly is not available, daily is.** `reports/rmt_lstm_crypto_2026-09-21/panel.parquet` holds
   exactly 720 daily bars (2024-10-01 to 2026-09-20, 19 assets), which matches Kraken's public OHLC
   endpoint returning at most 720 bars per interval: 720 hourly bars would be 30 days. The draft now
   proposes the daily panel; two years of hourly bars needs another source (trade history rebuilt into
   bars, or the IB side for equities). The equities panel beside it has 1460 daily bars from 2020-08.
3. ✅ **Run script built:** `scripts/field_step1_diffusion.py`. It refuses to overwrite a report, so
   the frozen test runs once.
4. **Later pre-registrations, each its own:** the graph with the market mode removed before building
   `W` (Step 1 showed the plain correlation graph is nearly uniform), and the news co-mention backbone
   from `analysis/graph_adapter.py` as the graph instead of correlation. Fresh data only: the 720 panel
   bars are spent. The only unseen daily bars are those after 2026-09-20 (about 88 by 2026-12-17), too
   few for a test on their own; accrue first, per the data-first rule.
5. **Step 2 run 2026-12-18 (FAIL, above); Step 3 built, not frozen (above); Step 4 not started.**
   - **Step 1's lesson applies to them.** They read the same graph, and the plain correlation graph of
     this basket is nearly uniform (98% of pairs linked, every half-life 0.70-0.71). Its low modes are
     the market and little else. Pre-register them on the market-mode-removed graph, and on fresh bars
     (the 720 panel bars are spent for any test of this family).
   - **Forecaster B is on `main`.** `claude/great-thompson-bf1smr` is fully merged: B is model `"B"` in
     `quantum/panel.py`. The planned move to `analysis/vol_regime.py` (§18.6) was never done, so the
     file does not exist. Steps 3 and 4 can compare against `quantum/panel.py` as it is, or wait for
     that move. Both are research, so reading the quantum package from them breaks no rule (only the
     Router, gates and runners must never import it).
6. **CLAUDE.md names a function that does not exist.** It says to use
   `signals.generator.no_lookahead(df)`; the function is `no_lookahead_check(df, signal_col="entry")`
   (`signals/generator.py:216`). This section uses the real name. Correcting CLAUDE.md is your call,
   since it is the project's instructions.
7. **The `.venv` stand-in is temporary.** The throwaway venv used today lived in a session scratch
   folder that may already be gone. Rebuild with `uv sync` before running anything here.
8. **Merged into `main` 2026-12-17** (`e7c5aeb` on `feat/field-models-step1`, merged as `d5a607b`; not
   pushed): `src/trading_live_claude/analysis/graph_diffusion.py`, `tests/test_graph_diffusion.py`,
   `docs/FIELD_STEP1_DIFFUSION_PREREG.md`, `scripts/field_step1_diffusion.py`,
   `reports/field_models/step1_2026-12-17/` (`report.md`, `results.json`) and this section.
   - **Checking the report's SHA-256 against the files: compare line-ending-free hashes.** The text is
     unchanged, but the endings are not. At run time the module and the script had LF endings and the
     pre-registration had CRLF. Git stores all three with LF (`core.autocrlf=true`), and a Windows
     checkout writes all three back with CRLF. So hash with the carriage returns stripped:
     `tr -d '\r' < <file> | sha256sum`. For the module and the script that gives the report's values
     (`f5682c94…`, `23333539…`). For the pre-registration it gives
     `41e4bf06902381344538ec1a357d86e4048d2ba2e381e334e76317f87482c42b`, because the report hashed its
     CRLF form; `tr -d '\r' < <file> | sed 's/$/\r/' | sha256sum` gives that recorded `05463458…`
     exactly.

### Parked (revisit only on a reason)
- Futures strategy research (QC harness deleted 2026-09-18); LSTM-embedded vol-weighted momentum.
- Interlisted TSX⇄NYSE arb: 0/25 clear at retail FX. If revisited: market hours, a stale-quote filter,
  streaming quotes.
- Live crypto routing through `AssetRouter`, once the go-live decision is made.
- Tick-aware fill prices in `PaperBroker`, alongside tick-aware router sizing.
- Correlation-matrix snapshots to `state/{crypto,equity}_corr.jsonl` on a schedule (needs consent).
- Carry-inversion thesis on a real futures-curve feed instead of the stress + flow proxy.
- GraphRAG growth as the record accrues: more `snapshot_to_edges` shapes (per-event severity, per-actor,
  per-corridor); `daily_budget.snapshot` re-parse revisited past ~100k lines.
- Configurable `starting_equity` and `_INTERPRET_BIAS_FLOOR`.
- Intra-day exit checks, the real path: strategies opt into `should_exit_intraday(bar, position)` on 1h /
  30m bars (only the router-level forced exit exists).
- A vol-weighted per-symbol notional cap (the fixed 0.50 default landed).
- Per-strategy conviction for the desk's conviction matrix: not computed anywhere, a modelling task if
  wanted (the matrix is sparse by construction).

---

## Standing rules (closed decisions: do not reopen unprompted)

- **Data-first (2026-09-08).** Accrue before tuning, promoting or wiring gates. One WF pass validates the
  protocol, never promotes. No new autonomy or scheduled tasks without asking.
- **Alerter: no changes** (no dedup, no HTTP-status check). Verify Telegram delivery out of band
  (`getMe` / `getChat`).
- **FX pair-trading is not tradeable here** (cost drag 25–75% of the daily excursion) and the **FX
  single-name sleeve is dropped**. Revisit only with a sub-pip cost model or `KalmanPairs` / a sub-minute
  FX feed. Programme B above reopens this only because you asked.
- **`LQD`, `MUB`, `DBA` are excluded from selection.** QQQ, EQB.TO, LMT, RTX were omitted from the equity
  book 2026-09-25 (zero OOS trades: evidence of nothing either way).
- **Client Portal Gateway:** never leave it authenticated to the LIVE account (`origin.allowed: "*"`,
  no read-only mode).
- **The "$2,983,231 stranded" figure is retracted.** Never restate it. Leverage, not strategy, explains
  the old loss tail.
- **`disaster` posts no signals** and is out of the persistence domains.
- **TradeCard: zero vendor infrastructure** (GitHub Releases + Pages, user-chosen push relay,
  single-owner WebHUD). Keep the `feat/tradecard-approval` branch and its worktree at
  `C:/Users/PC/Downloads/FRM-Claude-tradecard`; don't propose deleting either.
- **Keep `Components\BSM_Spectral.pre-subtree.git`.**
