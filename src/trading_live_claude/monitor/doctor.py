"""What each engine layer has, and what is missing, without ever showing a secret.

Secrets are reported as set or missing, never by value. It reads settings only and calls no broker, so it
says what is configured, not whether a key works.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..audit.paths import ledger_dir_for


@dataclass(frozen=True)
class Row:
    layer: str
    item: str
    state: str
    needed_for: str


def _secret(settings: Any, attr: str) -> str:
    return "set" if getattr(settings, attr, "") else "MISSING"


def _edges(state_dir: Path) -> str:
    try:
        return "present" if "elevated_in" in (state_dir / "intel_graph.jsonl").read_text(encoding="utf-8") else "none yet"
    except OSError:
        return "none yet"


def wiring_rows(settings: Any) -> list[Row]:
    """One row per thing a layer depends on."""
    state_dir = Path(settings.state_dir)
    from ..brokers.ib_access import IBAccessPlan
    try:
        ib_plan = str(IBAccessPlan.from_mapping(settings.ib_access).describe())
    except ValueError as e:
        ib_plan = f"invalid: {e}"
    rows = [
        Row("data", "Kraken public data", "no key needed", "Kraken paper"),
        Row("data", "IB socket", f"{settings.ib_host}:{settings.ib_paper_port if settings.ib_use_paper else settings.ib_live_port}"
            " (TWS or IB Gateway)", "IB, regions the plan sends to it"),
        Row("data", "IB gateway", f"{settings.ib_web_host}:{settings.ib_web_port} (login in the browser)",
            "IB, regions the plan sends to it"),
        Row("data", "TOKEN_ENCRYPTION_KEY", _secret(settings, "token_encryption_key"), "IB connector tokens"),
        Row("data", "ib_access", ib_plan, "which IB transport serves each region"),
        Row("execution", "KRAKEN_API_KEY", _secret(settings, "kraken_api_key"), "Kraken money"),
        Row("execution", "KRAKEN_API_SECRET", _secret(settings, "kraken_api_secret"), "Kraken money"),
        Row("execution", "EXECUTION_MODE", settings.execution_mode, "must be live for `trading live`"),
        Row("execution", "AUTONOMOUS_ENABLED", str(settings.autonomous_enabled), "the autonomous daemon"),
        Row("execution", "AUTONOMOUS_ACCOUNT", settings.autonomous_account, "paper rehearses; live is real money"),
        Row("execution", "AUTONOMOUS_VENUE", settings.autonomous_venue, "the one broker the daemon trades"),
        Row("execution", "IB_USE_PAPER", str(settings.ib_use_paper), "IB socket account"),
        Row("execution", "ib_auto_confirm_prompts", str(settings.ib_auto_confirm_prompts),
            "off: an IB warning prompt rejects the order"),
        Row("intel", "WORLDMONITOR_API_KEY", _secret(settings, "worldmonitor_api_key"), "overlay and thesis trims, every runner"),
        Row("intel", "elevated_in edges", _edges(state_dir), "persistence gate cannot fire without them"),
        Row("intel", "market_inputs / market_inputs_ib_client_id",
            f"{settings.market_inputs} / {settings.market_inputs_ib_client_id}",
            "shadow only: VIX term, credit z, lambda1/N journaled each overlay refresh; Kraken reads IB read-only"),
        Row("risk", "limits", f"heat {settings.portfolio_heat_cap:.1%}, drawdown {settings.max_drawdown_kill_switch:.1%}, "
            f"daily loss {settings.daily_loss_limit_pct:.1%}, leverage {settings.max_gross_leverage:.2f}x", "every runner"),
        Row("risk", "forced_exits (paper / money)", f"{settings.forced_exits} / {settings.forced_exits_money}",
            "paper only unless money is set"),
        Row("risk", "require_card / require_basket", f"{settings.require_card} / {settings.require_basket}", "every runner but autonomous"),
        Row("risk", "spectral_var_cap", str(settings.spectral_var_cap), "off unless set"),
        Row("risk", "gap_risk_level", str(settings.gap_risk_level), "null turns it off"),
        Row("risk", "disaster_watch", str(settings.disaster_watch), "shadow alert to review held insurers for exit; orders nothing"),
        Row("risk", "order_style", str(settings.order_style or {"all": "market"}),
            "per venue; marketable_limit and passive_limit need max_round_trip_cost_ratio > 0"),
        Row("risk", "passive_rest_polls / working_order_check_seconds",
            f"{settings.passive_rest_polls} / {settings.working_order_check_seconds:g}s",
            "passive_limit: rest this long, then cross inside the signed worst price"),
        Row("risk", "spectral_var_tail_k", str(settings.spectral_var_tail_k), "per venue; null = Hill"),
        Row("risk", "vpin_max_cdf", str(getattr(settings, "vpin_max_cdf", None)),
            "off unless set; Kraken's public tape only, entries only"),
        Row("sizing", "allocator_method", str(getattr(settings, "allocator_method", "score_vol")),
            "score_vol unless set; hrp weights the size bias by Hierarchical Risk Parity"),
        Row("risk", "position_cap_mode", settings.position_cap_mode, "every runner"),
        Row("risk", "max_round_trip_cost_ratio", str(settings.max_round_trip_cost_ratio), "0 = off"),
        Row("data", "on_stale_quote", settings.on_stale_quote, "every runner: raise skips a frozen symbol"),
        Row("sizing", "parallel_sizing / sizing_v2", f"{settings.parallel_sizing} / {settings.sizing_v2}",
            "sizing_v2 is Kraken's lot rules"),
        Row("sizing", "forward_read_shadow", settings.forward_read_shadow or "off",
            "phase 4: logs the read and the size it would give; orders keep today's size"),
        Row("risk", "heat_aggregation / corr_lead_lag", f"{settings.heat_aggregation} / {settings.corr_lead_lag}",
            "every runner; lag 0 reads venues that close hours apart as near-independent"),
        Row("sizing", "holdings_rebalance / holdings_band", f"{settings.holdings_rebalance} / {settings.holdings_band:g}",
            "trim-only: sells a name back to its cap once past the band; off unless set"),
        Row("sizing", "entry_diversification", f"{settings.entry_diversification:g}",
            "0 = off; acts only when new entries outnumber free slots, and needs parallel_sizing"),
        Row("exits", "profit_lock / candle_exit / overbought_exit / oversold_entry",
            f"{settings.profit_lock} / {settings.candle_exit} / {settings.overbought_exit} / {settings.oversold_entry}",
            "off unless set; a flag turns one on for a run"),
        Row("rehearsal", "paper_starting_equity", f"{settings.paper_starting_equity:,.0f}",
            "set this to the money you plan to trade, or sizes will not translate"),
        Row("alerts", "TELEGRAM_BOT_TOKEN", _secret(settings, "telegram_bot_token"), "phone alerts"),
        Row("alerts", "TELEGRAM_CHAT_ID", _secret(settings, "telegram_chat_id"), "phone alerts"),
        Row("alerts", "SMTP_HOST", _secret(settings, "smtp_host"), "email alerts (optional)"),
        Row("audit", "ledger", f"{ledger_dir_for(state_dir)}: " + ("present" if ledger_dir_for(state_dir).is_dir() else "none yet"),
            "written by every session; set ledger_dir to move it out of state/"),
    ]
    return rows


def missing_for_money(settings: Any) -> dict[str, list[str]]:
    """Per venue, the keys a money session still lacks."""
    need = {"kraken": ["kraken_api_key", "kraken_api_secret"], "ib": []}
    return {venue: [k.upper() for k in keys if not getattr(settings, k, "")] for venue, keys in need.items()}
