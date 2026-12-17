# trading-live-claude

Claude Code–driven algorithmic trading framework for **Interactive Brokers** (equities on every listing, futures) and **Kraken** (crypto). Paper-trading by default. Live trading behind explicit flags + risk gates.

Claude also ships with 5 algorithm tools (skills) — market data, signal generation, backtesting, risk management, and live execution — all wired to the same two brokers for data and execution. Questrade was the original broker; it was retired on 2026-11-16.

---

## Use with Claude Code

Open this repo in Claude Code. There are **two trading modes**:

| Mode | Who decides each buy/sell | Cost | Reliability | Setup |
|---|---|---|---|---|
| **LLM-driven** (`claude-trader` skill) | The Claude Code session itself | LLM API tokens per tick | Only runs while Claude is open (or via `/loop`) | `/trade-check` |
| **Deterministic daemon** (`autonomous`) | Python algorithm, no LLM | $0 | Runs forever, survives Claude closing | `/autonomous start` |

Both share the **same Router and risk gates**.

```mermaid
flowchart TB
    User([User in Claude Code]) -->|/trade-check| LLM
    User -->|/autonomous start| Daemon

    subgraph ModeA["Mode A: LLM-driven (Claude decides)"]
        LLM[Claude Code session] -->|trading signal| Helpers1[Algorithms<br/>indicators + sizing]
        LLM -->|trading status| State1[State<br/>equity + positions]
        LLM -->|web search| Macro[Macro context]
        Helpers1 --> Decide{Claude decides}
        State1 --> Decide
        Macro --> Decide
        Decide -->|trading place-order| Router1[Router + Risk Gates]
    end

    subgraph ModeB["Mode B: Deterministic daemon"]
        Daemon[Background Python process] -->|poll every N min| Loop[Monitor loop]
        Loop --> Algo[Strategy.generate_signals]
        Algo --> Cmp{entry == 1?}
        Cmp -->|yes| Router2[Router + Risk Gates]
        Cmp -->|no| Sleep[Sleep N seconds]
    end

    Router1 --> Broker[IB or Kraken]
    Router2 --> Broker
```

### LLM-driven flow (Claude decides, algorithms help)

```
> /trade-check
```

Claude does: gather state → pull signals from algorithms → analyze regime + cost + fit → decide buy/sell/hold → if buy/sell, call `uv run trading place-order ...` (still gated by Router).

Schedule it:
```
> /loop 10m /trade-check
```

Claude wakes itself every 10 min. **Stops when you close Claude.** For 24/7 trading without Claude open, use the deterministic daemon instead.

### Slash commands

| Command | What it does |
|---|---|
| **`/trade-check`** | **LLM-driven**: gather → analyze → decide → maybe place order |
| **`/trade-now <buy\|sell> <sym> <shares> <stop> [target] [reason]`** | Single order Claude already decided on |
| `/tune` | Backtests 5 strategies × 18 symbols; rewrites `config/trading.yaml` |
| `/backtest <strategy> <symbol> [years]` | One-off backtest, markdown report |
| `/signal-check <strategy> <symbols>` | Snapshot live signals; never places orders |
| `/paper-trade <strategy> <symbols> [iters]` | Paper session vs IB or Kraken quotes |
| `/autonomous` (`status`/`start`/`stop`/`tail`) | Deterministic-daemon manager |
| `/positions` | Current IB and Kraken holdings |
| `/risk-report` | Equity, heat %, kill-switch state |
| `/live-trade-confirm <strategy> <symbols>` | Pre-flight checklist for human-live |
| `/kill <reason>` | Emergency halt — refuses every order until cleared |

### Natural-language requests Claude understands

- *"backtest bollinger on XIC.TO for 5 years"* → `/backtest`
- *"is the bot ok?"* / *"how's the daemon?"* → `/autonomous status` + `autonomous-monitor` agent
- *"pick the best strategy and symbols"* → `/tune`
- *"add a strategy that does X"* → scaffolds new `Strategy` subclass + runs `strategy-reviewer` agent
- *"review my changes before going live"* → `risk-gate` agent
- *"stop trading now"* → `/kill`

### Auto-trading flow (zero ongoing typing)

1. Edit `.env`: paste `TOKEN_ENCRYPTION_KEY` (and Kraken API keys if the daemon trades Kraken). Log in to TWS / IB Gateway for IB.
2. Edit `config/trading.yaml`: set `autonomous_enabled: true`, `autonomous_auto_start_on_session: true`, `autonomous_account: practice` (or `live` after funding), and `autonomous_venue: ib` or `kraken`.
3. `uv sync && uv run trading status --venue ib` (or `--venue kraken`) to check the login.
4. Open Claude Code in the repo. Daemon auto-spawns. Trades every `autonomous_interval_seconds`.
5. Optional: `/tune` weekly to re-pick strategy + symbols from latest data, then `/autonomous stop && /autonomous start` to apply.

### Hard safety boundaries (Claude cannot bypass)

- `Read(.env)` denied — Claude cannot see secrets.
- `trading live --confirm ...` denied — Claude cannot trigger human-live mode.
- `trading clear-kill --ack ...` denied — only you can resume after a kill-switch trip.
- `autonomous_account: practice` → `live` flip requires you editing `config/trading.yaml` by hand.

---

## ⚠️ Risk disclosure

**This software can place real orders against your real Interactive Brokers or Kraken account.** Algorithmic trading carries substantial financial risk. Bugs, network failures, stale tokens, and bad strategies can lose money fast. By using this repo you accept that:

- You are solely responsible for every order placed.
- Paper-mode is the default. `--live` mode requires a typed confirmation phrase + explicit env vars.
- Read [`RISK_DISCLOSURE.md`](RISK_DISCLOSURE.md) before flipping the live switch.
- Test exhaustively on paper (IB's paper login, or a simulated book) before touching real money.

---

## Quick start

```bash
# 1. Install (Python 3.13+ via uv)
uv sync

# 2. Bootstrap config — TWO files
cp .env.example .env                              # secrets only (encryption key, Kraken keys)
cp config/trading.example.yaml config/trading.yaml # trading knobs (Claude can read/write this)
# IB: install TWS or IB Gateway and enable the API (paper port 7497 / 4002); or run Client Portal.
# Kraken: public data needs no key; money sessions need KRAKEN_API_KEY / KRAKEN_API_SECRET in .env.
# Generate the encryption key:  uv run python scripts/generate_encryption_key.py  (paste into .env)

# 3. Validate connection (read-only)
uv run trading status

# 4. Run a backtest (the report now carries PSR and the minimum track record length)
uv run trading backtest --strategy ema_crossover --symbol SHOP.TO --years 3
uv run trading backtest --strategy confluence_30 --symbol AAPL --years 5 --net-costs
#    Research views (read-only, place nothing; see docs/QUANTMEDIA_COMPARISON.md):
uv run trading sharpe-stats --sharpe 1.2 --n 756 --trials 90     # PSR / DSR / MinTRL calculator
uv run trading hrp --symbols XIC.TO,ZAG.TO,VFV.TO,XEF.TO,XEG.TO   # HRP vs inverse-vol vs min-var
uv run trading breadth                                            # 30-check breadth + sectors
uv run trading vpin --pair XBTUSD --hours 6                       # order-flow toxicity, Kraken tape
uv run trading tune-wf --dsr-min 0.95                             # does the DSR filter pick better OOS?
uv run trading book-compare --benchmark XIC.TO --breadth          # current allocator vs HRP; breadth regime
#    Opt-in, off by default (config/trading.yaml): tune_dsr_min, vpin_max_cdf, allocator_method.

# 5. Live-signal monitor (no orders placed)
uv run trading signal --strategy rsi_meanrevert --symbols AAPL,MSFT --interval 60

# 6. Paper trade (default mode)
uv run trading paper --strategy ema_crossover --symbols AAPL,XIC.TO

# 7. Live trade: not shown here on purpose. Live mode is the human's runtime decision.
#    Run the /live-trade-confirm pre-flight (RISK_DISCLOSURE.md, .claude/commands/live-trade-confirm.md);
#    it checks the practice history and prints the exact command for you to run yourself.

# 8. Autonomous mode (Claude-managed daemon, NO typed confirm per order)
#    First, set in .env:    AUTONOMOUS_ENABLED=true   AUTONOMOUS_ACCOUNT=practice
#    Then start the daemon (background process, survives this shell):
uv run trading autonomous start
uv run trading autonomous status
uv run trading autonomous tail
uv run trading autonomous stop

# 9. Let Claude pick strategy + symbols automatically (writes config/trading.yaml)
uv run trading tune                              # full grid (5 strategies x 18 symbols)
uv run trading tune --dry-run                    # just show scoreboard, don't write

# 10. Audit trail (docs/compliance/AUDIT_SCOPE.md). Every runner records to state/ledger by default.
uv run trading audit verify                      # hash chains + every card signature
uv run trading audit trace <intent_id>           # one order, signal to execution
uv run trading audit replay                      # re-run every gate decision from the record
uv run trading audit recon kraken                # pull executions back from the broker (read-only)
uv run trading audit fx-fetch --currency USD --start 2026-01-01
uv run trading audit export --year 2026          # CRA: ACB in CAD, gains, superficial-loss flags
uv run trading audit anchor                      # each closed day's Merkle root -> signed git tag
uv run trading audit archive D:/audit-vault      # retention copy with a verified manifest

# 11. Spectral VaR gate (BSM_Spectral engine): off by default, entries only, trims or rejects.
python scripts/paper_kraken.py --spectral-var-cap 0.005    # 99% 1-day VaR <= 0.5% of equity

# 12. The WebHUD and its web app (read-only desk; deploy/README.md section 5). Build the app once,
#     then open http://127.0.0.1:8787/signup to walk through setup, or /app with the full token.
(cd webhud && npm ci && npm run build)
uv run --extra webhud --extra quant --extra graph webhud --state-dir state --db state/approval.db --auth-token-file secrets/webhud_token
```

## How configuration is split

| File | Contents | Claude access |
|---|---|---|
| `.env` | Secrets (refresh token, encryption key, SMTP/Telegram creds) | **Denied** in `.claude/settings.json`. You set this yourself. |
| `config/trading.yaml` | Strategy, symbols, risk caps, autonomous knobs, daily budgets | **Read + Write allowed**. `trading tune` rewrites it atomically; you and Claude can edit by hand. |
| `config/trading.example.yaml` | Committed template documenting every key | Read-only template; copy to `trading.yaml` on first run. |

Anything Claude needs to "decide" lives in `trading.yaml`. Anything secret lives in `.env`.

## Autonomous mode (Claude-driven loop)

The autonomous daemon runs `trading_live_claude.cli:autonomous_run` in a detached process. Every `AUTONOMOUS_INTERVAL_SECONDS` (default 1200 = 20 minutes) it:

1. Pulls latest quotes + recent bars for `AUTONOMOUS_SYMBOLS` from `autonomous_venue` (IB or Kraken)
2. Re-runs `AUTONOMOUS_STRATEGY` to get entry/exit signals
3. For any new entry/exit signal: sizes via `PositionSizer`, gates via `Router`, places against the account (`AUTONOMOUS_ACCOUNT=practice|live`)
4. Logs to `state/orders.jsonl` / `state/fills.jsonl` / `state/rejected.jsonl`

The autonomous router enforces all standard gates plus:
- Daily trade count cap (`AUTONOMOUS_DAILY_MAX_TRADES`, default 10)
- Daily notional cap (`AUTONOMOUS_DAILY_MAX_NOTIONAL_USD`, default $10,000)

If `AUTONOMOUS_AUTO_START_ON_SESSION=true`, the SessionStart hook auto-spawns the daemon when you open Claude Code in this repo. Otherwise: `/autonomous start`.

**To stop everything immediately:** `uv run trading kill --reason "stop"`. The router will refuse every order until you manually `clear-kill`.

---

## What ships in the box

### Code (`src/trading_live_claude/`)

| Layer | Module | Purpose |
|---|---|---|
| Broker | `brokers/ib_access.py`, `brokers/kraken.py` | IB by region over TWS, Client Portal and the connector; Kraken; accounts, positions, market data, orders |
| Data | `data/market.py`, `data/cache.py` | Historical candles + live quotes (IB, Kraken), parquet cache |
| Risk | `risk/sizing.py`, `risk/var.py`, `risk/kill_switch.py` | ATR sizing, fixed-fractional, portfolio heat, Historical VaR, kill-switch |
| Signals | `signals/indicators.py`, `signals/generator.py` | EMA/SMA/RSI/MACD/ATR/Bollinger, no-lookahead enforcement |
| Strategies | `strategies/` (`STRATEGIES` registry) | 44 registered strategies across 14 families (see below) |
| Backtest | `backtest/engine.py`, `backtest/metrics.py` | Vectorized engine, Sharpe / max DD / win-rate / equity curve |
| Execution | `execution/router.py`, `execution/journal.py`, `execution/daily_budget.py`, `brokers/paper.py` | Risk-gated router (the only order path), order/fill journals, autonomous daily caps, paper simulator |
| Monitor | `monitor/live_loop.py`, `monitor/alerter.py` | Real-time loop, Telegram/email alerts |
| CLI | `cli.py` | `trading` command (Typer) |

### Strategies (`strategies/`, registered in `STRATEGIES`)

45 strategies, grouped by family (registry keys; `uv run trading backtest --strategy <key> …`):

- **Trend / momentum:** `ts_momentum`, `dual_ma`, `high_52w_breakout`, `ema_crossover`, `macd`,
  `momentum_breakout` (Donchian), `confluence_30` (30-check technical confluence, after QuantMedia)
- **Mean reversion:** `bollinger`, `rsi_meanrevert`, `rsi2_connors`, `zscore_ou`, `bb_rsi_combo`
- **Candlestick-confirmed mean reversion:** `confirm_bollinger`, `confirm_rsi_meanrevert`
- **Volatility / channel:** `atr_channel`, `bbwidth_squeeze`, `vol_target`
- **Composite:** `composite` (OR of bollinger, rsi_meanrevert, ema_crossover, momentum_breakout)
- **Candlestick patterns:** 17 `candle_<pattern>` strategies
- **Valuation:** `val_bollinger`, `val_rsi`, `val_gate_bollinger`, `val_composite`
- **Seasonality:** `turn_of_month`, `day_of_week`, `month_of_year`
- **Pairs / model-based:** `pairs`, `kalman_pairs`, `arima_garch`

Optional exit layers on the `signal` command (off by default): `--profit-lock` (V1),
`--candle-exit` (V2) and `--overbought-exit` (V3), each with an `--*-exempt` strategy list. See
`signals/profit_lock.py`, `signals/candle_exit.py` and `signals/overbought_exit.py`.

### Claude skills (`.claude/skills/`)

Seven skills auto-load when this repo is the working directory:

1. **backtest-expert** — turns a plain-English strategy spec into a vectorized backtest (article skill #1, rewired for IB and Kraken)
2. **market-data-pipeline** — standardized OHLCV fetch via IB and Kraken (article skill #2)
3. **signal-generation** — strategy rules → executable signals, lookahead-bias check (article skill #3)
4. **risk-management** — ATR sizing, VaR, portfolio heat, kill-switch (article skill #4)
5. **live-signal-monitor** — polling loop + alerts, no execution (article skill #5)
6. **order-execution** — own skill: signal → risk gate → IB or Kraken order, paper/live aware
7. **claude-trader** — Claude as the trader: weighs the algorithms' signals and decides (`/trade-check`)

### Claude slash commands (`.claude/commands/`)

- `/backtest` — run a backtest interactively
- `/signal-check` — quick live-signal snapshot
- `/paper-trade` — start a paper session
- `/live-trade-confirm` — multi-step live-trade approval ritual
- `/risk-report` — current account exposure, heat, VaR
- `/positions` — show current IB and Kraken positions
- `/kill` — hit the kill-switch immediately
- `/trade-check` — Claude decides whether and how to trade right now (routes through the Router)
- `/trade-now` — place one order Claude already decided on
- `/tune` — backtest a strategy × symbol grid and rewrite `config/trading.yaml`
- `/autonomous status|start|stop|tail` — manage the autonomous daemon

### Claude agents (`.claude/agents/`)

- `risk-gate` — read-only audit of any proposed order set before live submission
- `strategy-reviewer` — checks strategy code for lookahead, survivorship, overfitting smells
- `autonomous-monitor` — periodic health audit of the autonomous daemon (never takes destructive actions)

---

## Architecture

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for full diagrams. System layers:

```mermaid
flowchart TB
    CLI[CLI / Claude slash commands] --> Orch[Orchestration<br/>backtest / monitor / tune]
    Orch --> Strat[Strategies<br/>Bollinger / RSI / MACD / EMA / Donchian / Pairs]
    Strat --> Sig[Signals + Indicators<br/>vectorized, no lookahead]
    Sig --> Risk[Risk<br/>Sizer / Heat / VaR / KillSwitch / DailyBudget]
    Risk --> Router[Execution Router]
    Router --> Paper[Paper Broker<br/>in-memory book]
    Router --> Live[IB or Kraken client]
    Live --> Token[OAuth + Fernet-encrypted<br/>Token Store]
    Live --> Quotes[Quotes + Candles + Orders]
```

The same `Strategy` + `Signal` pipeline runs in four modes:
- **Backtest** — historical OHLCV from IB or Kraken, executes against simulated book
- **Paper** — live quotes from IB or Kraken, executes against in-memory simulated book
- **Live** — live quotes from IB or Kraken, executes against your real account there (human-confirmed)
- **Autonomous** — same as live, but Claude-driven via daemon or LLM session, no per-order typed confirm

### Every order passes the same risk gate chain

```mermaid
flowchart LR
    Intent[OrderIntent<br/>symbol, side, shares, stop] --> G1{Kill switch<br/>tripped?}
    G1 -->|yes| Rejected[REJECTED<br/>rejected.jsonl]
    G1 -->|no| G2{equity &gt; 0?}
    G2 -->|no| Rejected
    G2 -->|yes| G3{shares &gt; 0?}
    G3 -->|no| Rejected
    G3 -->|yes| G4{notional<br/>&ge; min_ticket?}
    G4 -->|no| Rejected
    G4 -->|yes| G5{open positions<br/>&lt; cap?}
    G5 -->|no| Rejected
    G5 -->|yes| G6{portfolio heat<br/>&le; cap?}
    G6 -->|no| Rejected
    G6 -->|yes| G7{stop side<br/>sane?}
    G7 -->|no| Rejected
    G7 -->|yes| G8{daily caps OK?<br/>autonomous only}
    G8 -->|no| Rejected
    G8 -->|yes| Place[Submit to IB or Kraken]
    Place --> BrokerNo{Broker<br/>accepted?}
    BrokerNo -->|no| Rejected
    BrokerNo -->|yes| Filled[fills.jsonl]
```

### Daemon lifecycle (autonomous mode)

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Fetching: tick (every N min)
    Fetching --> Computing: quotes + bars in
    Computing --> Deciding: signals computed
    Deciding --> Gating: entry or exit fired
    Deciding --> Idle: hold
    Gating --> Placing: all gates pass
    Gating --> Rejected: any gate failed
    Placing --> Filled: broker confirms
    Placing --> BrokerError: broker rejected
    Filled --> Idle
    Rejected --> Idle
    BrokerError --> Idle
    Idle --> Halted: kill switch tripped
    Halted --> Idle: clear-kill (manual only)
```

---

## Tokens & security

- The IB connector's tokens are encrypted with `TOKEN_ENCRYPTION_KEY` under `state/` and rewritten atomically on each refresh.
- Lose them → log in to the IB connector again. TWS / IB Gateway and Client Portal logins live in their own apps.
- `.env` is gitignored. Never commit it.

---

## Disclaimer

Not affiliated with Interactive Brokers, Kraken or Anthropic. Educational use. No warranty. Past backtest performance does not predict future results. Read the source before running anything live.

## 12. Paper and money are one build

Every runner goes through `monitor/session.py`, with the same flags and the same `config/trading.yaml` knobs, so
what you practise is what runs. `docs/ENGINE_WIRING.md` goes through it layer by layer, with what still differs.

```bash
trading paper --venue kraken
```

```bash
trading doctor
```

```bash
trading audit query session-plans
```

```bash
trading audit query fill-quality
```

