"""Settings: secrets from .env, trading knobs from config/trading.yaml.

Why split?
  .env is gitignored and Claude's settings.json explicitly denies `Read(.env)`.
  Trading knobs (strategy, symbols, risk caps, daily budgets) are not secret;
  putting them in a YAML file Claude *can* read and rewrite lets the
  `trading tune` command (and Claude during a session) pick configuration
  automatically without ever touching credentials.

Precedence:
  1. config/trading.yaml      (Claude-managed; trading knobs)
  2. environment variables    (escape hatch; useful in CI and one-off shells)
  3. .env                     (secrets only)
  4. dataclass defaults
"""
from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ExecutionMode = Literal["paper", "dry-run", "live", "autonomous"]
# practice is checked against the token and refused if the token is live; paper is a rehearsal: the same
# autonomous gates and budget on a simulated broker.
AutonomousAccount = Literal["paper", "practice", "live"]

DEFAULT_TRADING_YAML = Path("config") / "trading.yaml"
TRADING_YAML_ENV_VAR = "TRADING_YAML_PATH"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # === Secrets (env only) ===
    token_encryption_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    smtp_host: str = ""
    smtp_user: str = ""
    smtp_pass: str = ""
    alert_email_to: str = ""
    quantconnect_user_id: str = ""
    quantconnect_api_token: str = ""
    # Quantpedia Pro API (research data only: strategy metadata, performance curves, source, papers).
    quantpedia_username: str = ""
    quantpedia_api_key: str = ""
    # Kraken private REST API (crypto sleeve execution). Public market data needs none of this;
    # only the future KrakenBroker's private endpoints (balances, orders) do.
    kraken_api_key: str = ""
    kraken_api_secret: str = ""
    # Interactive Brokers — TWS/IB Gateway connection. Credentials live in TWS/Gateway itself
    # (login is done in the desktop app), so we only need connection knobs here. Never inline
    # IB_USERNAME / IB_PASSWORD_AUTH in a committed file — those go in .env only, and only get
    # read by the MCP-launched interactive-brokers subprocess (see .mcp.json).
    ib_host: str = "127.0.0.1"
    ib_paper_port: int = 7497                # paper TWS = 7497; paper IB Gateway = 4002
    ib_live_port: int = 7496                 # live TWS = 7496; live IB Gateway = 4001
    ib_client_id: int = 42
    ib_account: str = ""                     # empty = pick first managedAccounts result
    ib_use_paper: bool = True                # default the paper connection
    # IBKR Web API — Client Portal Gateway defaults. When the Gateway is running (java program
    # from IBKR Campus), it serves the REST surface on https://localhost:5000/v1/api by default.
    # verify_ssl=False because the Gateway ships a self-signed certificate.
    ib_web_host: str = "localhost"
    ib_web_port: int = 5000
    ib_web_verify_ssl: bool = False
    # WorldMonitor OSINT/news MCP (Pro). Sent as the X-WorldMonitor-Key header to the data tools;
    # only get_sources works without it. Not required for any trading path.
    worldmonitor_api_key: str = ""
    # Only exercised when the agent layer is called; never on the deterministic hot path.

    # === Trading knobs (yaml-managed) ===
    execution_mode: ExecutionMode = "paper"

    risk_pct_per_trade: float = Field(default=0.01, ge=0.0001, le=0.05)
    portfolio_heat_cap: float = Field(default=0.05, ge=0.001, le=1.0)
    # Risk estimate the heat gate budgets on. risk_model: "cvar" (Expected Shortfall tail,
    # default) | "var" | "atr" (ATR-stop loss). heat_aggregation: "corr" (covariance-aware,
    # credits diversification, default) | "corr_mp" (the same on a Marchenko-Pastur-denoised
    # correlation, opt-in) | "sum" (correlation-blind total).
    risk_model: str = Field(default="cvar", pattern="^(atr|var|cvar)$")
    heat_aggregation: str = Field(default="corr", pattern="^(sum|corr|corr_mp)$")
    daily_loss_limit_pct: float = Field(default=0.03, ge=0.001, le=0.2)
    # Kill-switch tightened 2026-09-08 from 0.10 → 0.03. Empirical rationale:
    # 8% halted only after $8k paper loss on $100k; 3% catches runaway concentration
    # early (typical single-position adverse move ~1-2% is within noise, 3% signals
    # thesis breakdown or leverage-cap breach). Override in trading.yaml if wanted.
    max_drawdown_kill_switch: float = Field(default=0.03, ge=0.01, le=0.5)
    max_open_positions: int = Field(default=5, ge=1, le=50)
    min_ticket_usd: float = Field(default=100.0, ge=0.0)

    # Portfolio-level gross leverage cap (2026-09-08). Prevents the sleeve as a whole
    # from exceeding available cash — orthogonal to the per-position vol-target
    # leverage cap in PositionSizer, which is per-name only. Surfaced when a single QT
    # paper session took 100% of equity on one VDY position while cash went to -$10k.
    # 1.0 = no gross leverage (paper default); raise to 1.5-2.0 for margin accounts.
    max_gross_leverage: float = Field(default=1.0, ge=0.1, le=5.0)

    # Per-symbol notional cap as fraction of equity (2026-09-08). Prevents any single
    # name from dominating the book even when the allocator's boost × vol-target ×
    # leverage-cap chain would allow it. 0.50 = no single position may exceed half of
    # equity. Weighted variant (by inverse relative vol) deferred to a follow-up.
    max_position_notional_pct: float = Field(default=0.50, ge=0.01, le=1.0)

    # Dynamic per-name cap (risk/position_cap.py), on every runner. 'vol_scaled': cap =
    # max_position_notional_pct x position_cap_ref_vol / realised vol (higher of 20d/60d),
    # clipped to [floor, ceiling]; unknown vol gets the floor. 'static': the flat cap above.
    # The cap also counts notional already held in the name.
    position_cap_mode: Literal["static", "vol_scaled"] = "vol_scaled"
    position_cap_ref_vol: float = Field(default=0.20, gt=0.0, le=2.0)
    position_cap_floor_pct: float = Field(default=0.05, gt=0.0, le=1.0)
    position_cap_ceiling_pct: float = Field(default=0.75, gt=0.0, le=1.0)

    # Router-level intra-day forced-exit trigger (2026-09-08). Independent of the
    # strategy's own exit bar. When a position's unrealized loss exceeds N × ATR_at_entry,
    # Router.check_forced_exits emits a close intent on the next monitor poll. Runs on
    # 5-min poll cadence — closes the gap where daily-bar strategies can't see mid-day
    # drawdowns. Set to 0.0 to disable; typical range 2-4 (higher = more room for noise).
    force_exit_atr_mult: float = Field(default=3.0, ge=0.0, le=10.0)
    # Whether the monitor acts on that trigger. Off by default: it sends SELL orders with no strategy
    # signal behind them, so turning it on is the operator's decision. The user's call, 2026-12-06: on for paper,
    # off for money. ``forced_exits`` is paper's; money (live and the autonomous daemon) reads
    # ``forced_exits_money``, which stays off until the user turns it on from the risk-guard report's evidence.
    forced_exits: bool = False
    forced_exits_money: bool = False

    # Skip a symbol while its venue is outside regular hours (analysis/venue_calendar.py).
    respect_market_hours: bool = True
    # Per-symbol entry channels, for strategies that emit entry_level: event | level | both. A symbol
    # not named takes its strategy family's default (Strategy.level_trigger_default).
    entry_triggers: dict[str, Literal["event", "level", "both"]] = Field(default_factory=dict)

    # Everything else a session runs on, so that what was practised is what runs (monitor/session.py).
    # A runner's flag overrides one of these for that run.
    poll_interval_seconds: int = Field(default=300, ge=5, le=3600)
    strategy_map: str = ""                   # SYM=strategy,SYM=strategy
    intel_overlay: bool = True               # on whenever WORLDMONITOR_API_KEY is set
    intel_refresh_seconds: float = Field(default=900.0, ge=30.0)
    # Shadow market inputs (VIX/VIX3M, HYG/IEF and LQD/IEF z-scores, the watchlist's lambda1/N): computed between
    # polls at the overlay cadence and journaled; no gate reads them. A Kraken session reads IB read-only for them.
    market_inputs: bool = True
    market_inputs_ib_client_id: int = Field(default=43, ge=0)
    require_card: bool = False
    card_shim_port: int = 8787
    card_shim_host: str = "127.0.0.1"        # loopback; a LAN address reaches the card or desk from a device
    card_attach: bool = False                # wrap for the card but bind no port: a WebHUD is already running
    card_ttl_seconds: float = Field(default=90.0, gt=0.0)
    require_basket: bool | None = None       # None: on whenever require_card is on
    # Paper only: close the book when the session stops. A money session never closes itself.
    flatten_on_exit: bool = True
    warmup_interval_seconds: int = Field(default=0, ge=0)   # poll this fast at first; 0 = off
    warmup_minutes: float = Field(default=60.0, ge=0.0)
    # Exits and adds on a held position (signals/*). Each is off unless turned on.
    profit_lock: bool = False
    profit_lock_exempt: str = "ts_momentum"  # comma-separated strategy names
    candle_exit: bool = False
    candle_exit_exempt: str = ""
    overbought_exit: bool = False
    overbought_exit_exempt: str = ""
    oversold_entry: bool = False
    oversold_entry_only: str = "ts_momentum"
    parallel_sizing: bool = True             # each poll's entries sized jointly
    # 0 = off. 0..1: when a poll has more new entries than free position slots, discount each
    # candidate's conviction by its Marchenko-Pastur-denoised correlation to the names already held
    # or picked (conviction * (1 - this * rho)), so slots go to names that add a new direction.
    entry_diversification: float = Field(default=0.0, ge=0.0, le=1.0)
    # Off by default. Trim-only: a held name whose weight at market passes its per-name cap by more than
    # holdings_band (a fraction of the cap) is sold back to the cap. Never buys, never fights an exit.
    holdings_rebalance: bool = False
    holdings_band: float = Field(default=0.20, ge=0.0, le=1.0)
    mute_alerts: str = ""                    # comma-separated symbols: still traded and journaled
    # Influential-buyer alerts (INFLUENTIAL_BUYER_ALERTS_SCOPE.md). Advisory only: they act on no order,
    # so they are knobs here and not part of SessionPlan (whose fingerprint they would reset).
    disclosure_alerts: bool = False          # off until the operator turns the scan on
    disclosure_lookthrough_top_n: int = Field(default=10, ge=0)
    disclosure_lookthrough_min_value: float = Field(default=250_000.0, ge=0.0)  # a purchase, in its own currency
    disclosure_cluster_min_people: int = Field(default=3, ge=2)
    disclosure_cluster_days: int = Field(default=30, ge=1)
    disclosure_cooldown_hours: float = Field(default=24.0, ge=0.0)   # per symbol; 0 = off
    disclosure_daily_cap: int = Field(default=20, ge=0)              # alerts per UTC day; 0 = off
    disclosure_weights_max_age_days: int = Field(default=45, ge=1)   # older fund weights are flagged
    # Shadow layer (intel/disaster_watch.py): alerts, and writes a RISK_ALERT row, when disaster activity is elevated and
    # long positions are held in catastrophe-exposed names, so a human can review them for exit. It orders nothing.
    disaster_watch: bool = True
    max_round_trip_cost_ratio: float = Field(default=0.0, ge=0.0)  # 0 = off
    # Phase 4 of POSITION_SIZING_SCOPE.md: path to a forward-read trade table. Logs the read and the size it
    # would have given beside every entry; the order keeps today's size. Empty = off.
    forward_read_shadow: str = ""
    params: Literal["default", "wf", "calibrated"] = "default"     # where strategy parameters come from
    sizing_v2: bool = True                   # Kraken's own lot rules; refuses to start without them
    ib_futures_only: bool = False            # True narrows an IB book to futures; equities are refused there
    # Which IB transport serves each region (brokers/ib_access.py): {"data": {region: [transports]},
    # "orders": {region: transport}, "account": transport}. Empty keeps the defaults.
    ib_access: dict[str, Any] = Field(default_factory=dict)
    # The hooks' own settings (intel/routing.py, monitor/live_loop.py).
    persistence_min_polls: int = Field(default=5, ge=1)
    persistence_max_age_hours: float = Field(default=6.0, gt=0.0)   # an older run counts as no run, and is logged
    allocator_refresh_seconds: float = Field(default=3600.0, ge=0.0)  # weights recomputed between polls; 0 = boot only
    allocator_bias_floor: float = Field(default=0.1, gt=0.0)
    allocator_bias_cap: float = Field(default=3.0, gt=0.0)
    spectral_var_cap: float | None = Field(default=None, gt=0.0, le=1.0)  # None = gate off
    spectral_var_level: float = Field(default=0.99, gt=0.5, lt=1.0)
    spectral_var_horizon: int = Field(default=1, ge=1, le=60)
    # Breach feedback (risk/var_feedback.py): scale each symbol's VaR 0.5x-2x by its own matured record.
    spectral_var_feedback: bool = False
    # Gap risk (risk/gap_risk.py): size entries for the close-to-open jump a polled stop cannot catch.
    gap_risk_level: float | None = Field(default=0.99, gt=0.5, lt=1.0)   # None = gate off
    gap_risk_min_gaps: int = Field(default=250, ge=20)
    # GPD tail index per venue (risk/spectral_var.py); a venue left out, or null, uses the Hill estimate.
    # User decision 2026-12-06 from the held-out walk-forward in NEXT_SESSION.md section 12.1: 10 on IB,
    # where Hill under-covered; Hill on Kraken, where the crypto tuning split preferred it.
    # Order style per venue: "market" (the default) or "marketable_limit" (an entry is an IOC limit at the decision
    # price moved half of max_round_trip_cost_ratio the wrong way; exits stay market). The user's call, 2026-12-06:
    # IB marketable_limit, Kraken market, but nothing is on until set here, after a week of paper fill-quality.
    order_style: dict[str, str] = Field(default_factory=dict)
    # passive_limit rests an entry at the decision price, then after ``passive_rest_polls`` status checks crosses with
    # an IOC inside the card-signed worst price. A faster timer thread (execution/working_orders.py) does the
    # checking every ``working_order_check_seconds``. Rest time is therefore polls x seconds.
    passive_rest_polls: int = Field(default=3, ge=1, le=100)
    working_order_check_seconds: float = Field(default=5.0, gt=0.0, le=600.0)
    spectral_var_tail_k: dict[str, float | None] = Field(default_factory=lambda: {"ib": 10.0, "kraken": None})
    # VPIN order-flow toxicity gate (risk/toxicity.py): entries wait while a covered symbol's VPIN sits at
    # or above this percentile of its own history. None = gate off. Kraken is the venue with a public tape.
    vpin_max_cdf: float | None = Field(default=None, gt=0.0, le=1.0)
    vpin_max_age_s: float = Field(default=900.0, gt=0.0)        # an older reading rejects, never passes
    vpin_lookback_hours: float = Field(default=6.0, gt=0.0)
    vpin_buckets_per_day: int = Field(default=500, ge=10)
    vpin_window: int = Field(default=50, ge=5)
    # Allocator weighting for the session's size bias: "score_vol" (score / vol, de-crowded) or "hrp".
    allocator_method: Literal["score_vol", "hrp"] = "score_vol"
    allocator_hrp_denoise: bool = False                         # Marchenko-Pastur filter before HRP
    # `trading tune`: only combos whose deflated Sharpe reaches this are eligible. None = off.
    tune_dsr_min: float | None = Field(default=None, gt=0.0, lt=1.0)
    hedge_symbol: str = ""                   # UUP to run the dollar-hedge overlay
    # Set this to the money you plan to trade. Whole-unit rounding, the minimum ticket and fees all scale
    # with it, so a rehearsal at another size does not translate.
    paper_starting_equity: float = Field(default=100_000.0, gt=0.0)
    # Per venue, over the venue's own fee shape (execution/venue_costs.py): any VenueCostModel field.
    paper_costs: dict[str, dict[str, float]] = Field(default_factory=dict)
    # Off: an IB warning prompt on an order rejects it, and its text reaches the journal.
    ib_auto_confirm_prompts: bool = False

    # Behavior when the per-symbol notional cap OR the portfolio gross-leverage cap
    # would be breached (2026-09-09). 'trim' (default) resizes the intent to fit and
    # accepts; 'reject' returns the pre-2026-09-09 behavior of dropping the whole intent.
    # Trim exists because live paper sessions showed a boosted name (VDY.TO ts_momentum
    # × 2.33× allocator) firing entry every poll and getting rejected every poll for 39
    # polls in a row — while a 50%-cap position would have been perfectly tradeable.
    on_size_cap_breach: Literal["trim", "reject"] = "trim"

    # Stale-quote guard on every feed (brokers/fresh.py). A quote is stale when halted,
    # delayed, priceless, crossed, unchanged for stale_quote_frozen_s, or (when set) its last
    # trade is older than stale_quote_max_trade_age_s. 'raise' skips that symbol's entries/
    # exits and rejects a paper fill; 'warn' only logs. 0 disables a check. 900s = three
    # unchanged polls at the 300s cadence; equities read stale outside market hours by design.
    stale_quote_frozen_s: float = Field(default=900.0, ge=0.0)
    stale_quote_max_trade_age_s: float = Field(default=0.0, ge=0.0)
    on_stale_quote: Literal["warn", "raise"] = "raise"

    # Exchange hopping (venues.py, brokers/fx.py). skip_closed_venues: the monitor
    # neither polls nor trades a symbol outside its venue's regular hours. IB paper converts
    # every price into account_currency using IB spot FX (routed through USD), refreshed every
    # fx_rate_ttl_s; past fx_max_rate_age_s without a rate, that symbol's quotes read as stale.
    skip_closed_venues: bool = True
    fx_rate_ttl_s: float = Field(default=60.0, ge=1.0)
    fx_max_rate_age_s: float = Field(default=900.0, ge=1.0)

    # 24-hour global book (execution/scheduler.py, scripts/paper_global.py). Intents for a closed
    # venue queue until its next tradeable window: open + scheduler_open_buffer_min through close
    # - scheduler_close_buffer_min (keeps orders out of auctions), expiring scheduler_intent_ttl_min
    # after release. Entries need a spread under the per-class ceiling; Tokyo rounds to 100-share
    # lots and Hong Kong names need an explicit board_lots entry. corr_lead_lag: Dimson lags for
    # the heat gate's cross-venue correlation (0 = same-day correlation).
    scheduler_open_buffer_min: float = Field(default=5.0, ge=0.0)
    scheduler_close_buffer_min: float = Field(default=10.0, ge=0.0)
    scheduler_intent_ttl_min: float = Field(default=30.0, ge=1.0)
    max_spread_bps_equity: float = Field(default=50.0, gt=0.0)
    max_spread_bps_crypto: float = Field(default=30.0, gt=0.0)
    board_lots: dict[str, int] = Field(default_factory=dict)
    corr_lead_lag: int = Field(default=1, ge=0, le=5)
    # Futures roll: business days before the earlier of last trade and contract-month start.
    futures_roll_bdays: int = Field(default=5, ge=1, le=30)

    default_strategy: str = "ema_crossover"
    default_symbols: str = "AAPL,MSFT,SHOP.TO,XIC.TO"
    timezone: str = "America/Toronto"
    account_currency: Literal["CAD", "USD"] = "CAD"

    autonomous_enabled: bool = False
    autonomous_account: AutonomousAccount = "practice"
    # One broker per daemon (CLAUDE.md). practice = IB's paper login; Kraken has no practice account.
    autonomous_venue: Literal["ib", "kraken"] = "ib"
    autonomous_interval_seconds: int = Field(default=1200, ge=60, le=3600)
    autonomous_strategy: str = "ema_crossover"
    autonomous_symbols: str = "AAPL,MSFT,XIC.TO,VFV.TO"
    autonomous_daily_max_trades: int = Field(default=10, ge=1, le=200)
    autonomous_daily_max_notional_usd: float = Field(default=10_000.0, ge=100.0)
    autonomous_auto_start_on_session: bool = False

    log_level: str = "INFO"
    state_dir: Path = Path("state")
    # Where the audit ledger is written. Empty means state_dir/ledger. The user chose to move it out of state/
    # (2026-12-06), onto the same external drive or NAS as the retention archive; set it once that path exists.
    # A strict (live) session cannot write if the drive is not mounted, and stops rather than trade unrecorded.
    ledger_dir: str = ""
    log_dir: Path = Path("logs")
    data_cache_dir: Path = Path("data/cache")

    @field_validator("order_style")
    @classmethod
    def _order_style_known(cls, v: dict[str, str]) -> dict[str, str]:
        for venue, style in v.items():
            if style not in ("market", "marketable_limit", "passive_limit"):
                raise ValueError(
                    f"order_style[{venue}] must be 'market', 'marketable_limit' or 'passive_limit', got {style!r}")
        return v

    @field_validator("spectral_var_tail_k")
    @classmethod
    def _tail_k_positive(cls, v: dict[str, float | None]) -> dict[str, float | None]:
        for venue, k in v.items():
            if k is not None and not (math.isfinite(k) and k > 0):
                raise ValueError(f"spectral_var_tail_k[{venue}] must be a positive tail index or null (Hill), got {k}")
        return v

    @field_validator("default_symbols", "autonomous_symbols")
    @classmethod
    def _strip_symbols(cls, v: str) -> str:
        return ",".join(s.strip().upper() for s in v.split(",") if s.strip())

    @property
    def symbols_list(self) -> list[str]:
        return [s for s in self.default_symbols.split(",") if s]

    @property
    def autonomous_symbols_list(self) -> list[str]:
        return [s.strip().upper() for s in self.autonomous_symbols.split(",") if s.strip()]

    def ensure_dirs(self) -> None:
        for d in (self.state_dir, self.log_dir, self.data_cache_dir, Path("reports"), Path("config")):
            d.mkdir(parents=True, exist_ok=True)


_TRADING_KNOB_FIELDS: tuple[str, ...] = (
    "execution_mode",
    "risk_pct_per_trade",
    "portfolio_heat_cap",
    "risk_model",
    "heat_aggregation",
    "daily_loss_limit_pct",
    "max_drawdown_kill_switch",
    "max_open_positions",
    "min_ticket_usd",
    "max_gross_leverage",
    "max_position_notional_pct",
    "position_cap_mode",
    "position_cap_ref_vol",
    "position_cap_floor_pct",
    "position_cap_ceiling_pct",
    "force_exit_atr_mult",
    "forced_exits",
    "forced_exits_money",
    "respect_market_hours",
    "entry_triggers",
    "poll_interval_seconds",
    "strategy_map",
    "intel_overlay",
    "intel_refresh_seconds",
    "market_inputs",
    "market_inputs_ib_client_id",
    "require_card",
    "card_shim_port",
    "card_shim_host",
    "card_attach",
    "card_ttl_seconds",
    "flatten_on_exit",
    "warmup_interval_seconds",
    "warmup_minutes",
    "profit_lock",
    "profit_lock_exempt",
    "candle_exit",
    "candle_exit_exempt",
    "overbought_exit",
    "overbought_exit_exempt",
    "oversold_entry",
    "oversold_entry_only",
    "parallel_sizing",
    "entry_diversification",
    "holdings_rebalance",
    "holdings_band",
    "mute_alerts",
    "disclosure_alerts",
    "disclosure_lookthrough_top_n",
    "disclosure_lookthrough_min_value",
    "disclosure_cluster_min_people",
    "disclosure_cluster_days",
    "disclosure_cooldown_hours",
    "disclosure_daily_cap",
    "disclosure_weights_max_age_days",
    "disaster_watch",
    "max_round_trip_cost_ratio",
    "forward_read_shadow",
    "params",
    "sizing_v2",
    "ib_futures_only",
    "ib_access",
    "persistence_min_polls",
    "persistence_max_age_hours",
    "allocator_refresh_seconds",
    "allocator_bias_floor",
    "allocator_bias_cap",
    "require_basket",
    "spectral_var_cap",
    "spectral_var_level",
    "spectral_var_horizon",
    "spectral_var_feedback",
    "gap_risk_level",
    "gap_risk_min_gaps",
    "spectral_var_tail_k",
    "order_style",
    "passive_rest_polls",
    "working_order_check_seconds",
    "vpin_max_cdf",
    "vpin_max_age_s",
    "vpin_lookback_hours",
    "vpin_buckets_per_day",
    "vpin_window",
    "allocator_method",
    "allocator_hrp_denoise",
    "tune_dsr_min",
    "hedge_symbol",
    "paper_starting_equity",
    "paper_costs",
    "ib_auto_confirm_prompts",
    "on_size_cap_breach",
    "stale_quote_frozen_s",
    "stale_quote_max_trade_age_s",
    "on_stale_quote",
    "skip_closed_venues",
    "fx_rate_ttl_s",
    "fx_max_rate_age_s",
    "scheduler_open_buffer_min",
    "scheduler_close_buffer_min",
    "scheduler_intent_ttl_min",
    "max_spread_bps_equity",
    "max_spread_bps_crypto",
    "board_lots",
    "corr_lead_lag",
    "futures_roll_bdays",
    "default_strategy",
    "default_symbols",
    "timezone",
    "account_currency",
    "autonomous_enabled",
    "autonomous_account",
    "autonomous_venue",
    "autonomous_interval_seconds",
    "autonomous_strategy",
    "autonomous_symbols",
    "autonomous_daily_max_trades",
    "autonomous_daily_max_notional_usd",
    "autonomous_auto_start_on_session",
    "log_level",
    "state_dir",
    "ledger_dir",
    "log_dir",
    "data_cache_dir",
)


def _resolve_yaml_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    override = os.environ.get(TRADING_YAML_ENV_VAR, "").strip()
    return Path(override) if override else DEFAULT_TRADING_YAML


def _load_trading_yaml(path: Path | None = None) -> dict[str, Any]:
    resolved = _resolve_yaml_path(path)
    if not resolved.exists():
        return {}
    try:
        data = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}
    for alias, field in _TRADING_KNOB_ALIASES.items():
        if alias in data:
            data[field] = data.pop(alias)    # the WebHUD spelling wins over the recorded one
    return {k: v for k, v in data.items() if k in _TRADING_KNOB_FIELDS}


# trading.yaml spellings that land on a recorded field. The fields keep their names because session
# plans and the AQO settings fingerprint record them: renaming the field would restart the paper count.
_TRADING_KNOB_ALIASES: dict[str, str] = {
    "webhud_port": "card_shim_port",
    "webhud_host": "card_shim_host",
}


def write_trading_yaml(updates: dict[str, Any], path: Path | None = None) -> None:
    """Merge `updates` into the existing trading.yaml and write atomically."""
    resolved = _resolve_yaml_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    current: dict[str, Any] = {}
    if resolved.exists():
        try:
            current = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            current = {}
    merged = {**current, **updates}
    tmp = resolved.with_suffix(resolved.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(merged, sort_keys=False, default_flow_style=False), encoding="utf-8")
    tmp.replace(resolved)


def _file_stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


class _SettingsCache:
    """``get_settings()``: one ``Settings``, rebuilt when something it was built from changes.

    Those are ``trading.yaml``, ``.env`` and the environment variables it reads. Until 2026-11-03 this
    was a plain cache, so ``autonomous_run`` writing to the environment after the first call changed
    nothing. A session keeps the object it started with: nothing here changes a running book.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stamp: object = None
        self._value: Settings | None = None

    @staticmethod
    def _current_stamp() -> object:
        env = tuple(os.environ.get(name.upper()) for name in Settings.model_fields)
        return _file_stamp(_resolve_yaml_path()), _file_stamp(Path(".env")), env

    def __call__(self) -> Settings:
        stamp = self._current_stamp()
        with self._lock:
            if self._value is None or stamp != self._stamp:
                value = Settings(**_load_trading_yaml())
                value.ensure_dirs()
                self._value, self._stamp = value, stamp
            return self._value

    def cache_clear(self) -> None:
        with self._lock:
            self._value, self._stamp = None, None


get_settings = _SettingsCache()
