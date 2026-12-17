"""Notification formatters — deeper informational storytelling for push alerts.

Every notification the system pushes to Telegram/email/stdout comes through one of these
formatters so the reader sees a consistent shape across sources: entry, exit, thesis fire,
persistence hit, wash event, heartbeat.

Design goals, in order:

1. **What happened** first — a one-line header the phone will surface even before the body.
2. **Asset context** — for trading events, name the class + strategy + sizing chain so the reader
   sees WHY this trade was this size, not just that a trade occurred. For intel events, name the
   implicated exposures with tickers so the message is actionable, not academic.
3. **Interpretive gloss** — what the numbers *mean*, in the words interpret.py already uses. The
   overlay's mitigation scalars and the interpret theses that trimmed conviction both get a plain
   sentence, not a dict dump.
4. **Phone-readable** — sections separated by blank lines, bullets only when they help, no emoji
   (per the project style rule), no tables (Telegram / SMS lose column alignment anyway).

Every formatter returns ``(title, body)`` so the caller can hand them to ``Alerter.send`` unchanged.
Callers stay dumb: the storytelling logic lives here.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

# ---- helpers ------------------------------------------------------------------------------------

def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f}%"


def _theme_label(theme: str) -> str:
    """Human-readable theme label for the thesis body."""
    return {
        "energy": "Energy",
        "materials": "Materials",
        "defense_geopolitical": "Defense / geopolitical",
        "safe_haven": "Safe-haven",
        "volatility_convexity": "Volatility / convexity",
        "dollar": "Dollar",
        "insurance": "Insurance",
        "emerging_markets": "Emerging markets",
    }.get(theme, theme.replace("_", " ").capitalize())


def _bullet(items: list[str]) -> str:
    return "\n".join(f"  · {item}" for item in items)


def format_risk_alert(*, kind: str, detail: dict[str, Any]) -> tuple[str, str]:
    """A watch layer's risk alert. Today the one kind is ``disaster``: review these holdings for exit.

    States what was read, what is held in exposed names, and that nothing was ordered. It never suggests a
    purchase: the desk does not seek to profit on disasters."""
    if kind != "disaster":
        return f"RISK ALERT {kind}", "\n".join(f"{k}: {v}" for k, v in sorted(detail.items()))
    active = int(detail.get("natural_disasters_active", 0) or 0)
    accel = float(detail.get("disaster_accel", 1.0) or 1.0)
    severity = str(detail.get("severity", "elevated"))
    flagged = [f"{f['symbol']} ({float(f['quantity']):g} held)" for f in (detail.get("flagged") or [])]
    head = f"{active} active natural disasters" + (f", event flow {accel:.1f}x its baseline" if accel > 1.0 else "")
    if flagged:
        body = (f"{head}.\n\nHeld in catastrophe-exposed names, for you to review for exit:\n{_bullet(flagged)}\n\n"
                "No order has been placed and none will be: this alert is for exits only.")
    else:
        body = (f"{head}.\n\nNothing is held in catastrophe-exposed names, so there is nothing to review.\n\n"
                "No order has been placed and none will be.")
    return f"RISK ALERT: disaster activity {severity}", body


# ---- trading events -----------------------------------------------------------------------------


def format_entry(
    *, strategy_name: str, symbol: str, price: float,
    detail: dict[str, Any], is_transition: bool = True, poll_count: int = 1,
    wf_record: Any = None, live_params: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Entry alert — sizing story + statistical evidence for the selection.

    ``wf_record`` is the :class:`analysis.universe.WFValidated` row for this symbol (or None if
    it isn't walk-forward validated). When present, the alert body carries the OOS score, WFE,
    OOS return, OOS max drawdown, and OOS trade count — the actual numbers that put this
    strategy+params on the pool. When absent, the body says so plainly rather than pretending
    the position has walk-forward evidence when it doesn't.
    """
    state = "NEW" if is_transition else f"persisting {poll_count} polls"
    sized = float(detail.get("sized", 0) or 0)
    title = f"ENTRY  {symbol}  {strategy_name}  ({state})"

    lines: list[str] = []
    lines.append(f"Signal: entry at {price:.4f}. State: {state}.")

    # --- Statistical evidence block — the WHY of the selection.
    if wf_record is not None:
        lines.append("")
        lines.append("Why this trade (walk-forward evidence):")
        wfe = float(getattr(wf_record, "wfe", 0.0))
        oos = float(getattr(wf_record, "oos_score", 0.0))
        oos_ret = float(getattr(wf_record, "oos_return", 0.0))
        oos_dd = float(getattr(wf_record, "oos_max_drawdown", 0.0))
        oos_tr = int(getattr(wf_record, "oos_trades", 0))
        oos_wr = getattr(wf_record, "oos_win_rate", None)
        tier = str(getattr(wf_record, "tier", "?"))
        cls = str(getattr(wf_record, "asset_class", "?"))
        strat_wf = str(getattr(wf_record, "strategy", "?"))
        params = getattr(wf_record, "params", {}) or {}
        param_str = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "defaults"
        wfe_gloss = ("OOS beat in-sample" if wfe > 1.0 else
                       "OOS held ~in-sample" if wfe >= 0.75 else
                       "OOS fell below in-sample but still cleared the gate")
        # Win rate rendered adjacent to OOS trades so the reader sees the count AND its
        # quality on one line. Kept off the tier/strategy/score lines because those speak to
        # gate clearance, and win rate is a hit-rate qualifier, not a gate.
        oos_trade_line = f"OOS trades: {oos_tr}"
        if oos_wr is not None:
            oos_trade_line += f"  ·  win rate: {oos_wr * 100:.1f}% ({int(round(oos_wr * oos_tr))}/{oos_tr})"
        rows = [
            f"Tier: {tier} ({cls}) — cleared WF gate: WFE>=0.5, OOS>0, trades>=class-min",
            f"Evidence is for: {strat_wf} with {param_str}",
            f"OOS score: {oos:.2f}  ·  WFE: {wfe:.2f}  ({wfe_gloss})",
            f"OOS return: {_pct(oos_ret)}  ·  OOS max drawdown: {_pct(oos_dd)}",
            oos_trade_line,
        ]
        # The running instance's params, shown beside the evidence (2026-09-18: alerts used to
        # show only the registry's, which the live path did not run).
        if live_params is not None:
            shown = {k: v for k, v in live_params.items() if k in params} if params else live_params
            running = ", ".join(f"{k}={v}" for k, v in shown.items()) or "defaults"
            rows.append(f"Running: {strategy_name} with {running}")
            if params and (strat_wf != strategy_name
                           or any(live_params.get(k) != v for k, v in params.items())):
                rows.append("MISMATCH: the running config differs from the one the evidence is for")
        lines.append(_bullet(rows))
    else:
        lines.append("")
        lines.append("Why this trade:")
        lines.append("  Symbol is NOT in WALK_FORWARD_VALIDATED. This entry is a live-strategy "
                     "signal without walk-forward evidence — treat with corresponding caution.")

    # --- Sizing chain — the WHAT of the sized position.
    mitig = detail.get("mitigation") or {}
    interp = detail.get("interpret") or {}
    if mitig or interp or sized:
        lines.append("")
        lines.append("Sizing chain:")
        rows = []
        rows.append(f"Position size: {sized:g} shares (notional ~${sized * price:,.0f})")
        if mitig:
            cls = mitig.get("class") or "-"
            scal = mitig.get("scalar")
            osint = mitig.get("osint")
            srisk = mitig.get("strategy")
            if osint is not None and osint < 1.0:
                rows.append(f"OSINT overlay ({cls}): x{osint:.3f} — live intel de-risking this class")
            if srisk is not None and srisk < 1.0:
                rows.append(f"Strategy-vol gate: x{srisk:.3f} — recent-return volatility trim")
            if scal is not None and scal < 1.0:
                rows.append(f"Combined mitigation scalar: x{scal:.3f}")
            if mitig.get("halt"):
                rows.append(f"HALT: {detail.get('halt_reason', 'overlay stood the class down')}")
        if interp and interp.get("bias", 1.0) < 1.0:
            theses = ", ".join(interp.get("theses", [])) or "(unnamed)"
            rows.append(f"Interpret bias: x{interp['bias']:.3f} — theses implicating this symbol: {theses}")
        lines.append(_bullet(rows))

    return title, "\n".join(lines)


def format_exit(
    *, strategy_name: str, symbol: str, price: float, shares: float,
    detail: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Exit alert. ``detail`` is the monitor event's detail dict; its ``reason`` (``stop``,
    ``profit_lock``, ``flatten``) replaces the default strategy-signal wording when present."""
    d = detail or {}
    reason = d.get("reason")
    title = f"EXIT  {symbol}  {strategy_name}" + (f"  ({reason})" if reason else "")
    if reason == "profit_lock":
        why = (f"profit lock. Price fell to {price:.4f}, through the lock level "
               f"{float(d.get('lock_level') or 0):.4f} set below the peak of "
               f"{float(d.get('peak') or 0):.4f}. The allowed giveback shrinks as the gain grows, "
               f"and the lock never sits below entry.")
    elif reason == "candle_exit":
        pats = ", ".join(str(x).replace("_", " ") for x in (d.get("patterns") or [])) or "bearish reversal"
        why = (f"candle exit. A bearish reversal ({pats}) completed on the last daily bar, which "
               f"closed at {float(d.get('pattern_bar_close') or 0):.4f} with the position in profit "
               f"past 1 ATR and past 2x round-trip costs.")
    elif reason == "overbought_exit":
        trig = {"close_above_upper_bb": "close above the upper Bollinger band",
                "rsi_overbought": "RSI(14) at or above 70"}
        what = " and ".join(trig.get(str(x), str(x)) for x in (d.get("patterns") or [])) or "overbought"
        why = (f"overbought exit. The last daily bar (close {float(d.get('pattern_bar_close') or 0):.4f}) "
               f"showed {what}, a mean-reversion sell signal, with the position in profit past 1 ATR "
               f"and past 2x round-trip costs.")
    elif reason == "stop":
        why = f"protective stop at {float(d.get('stop') or 0):.4f} was traded through."
    elif reason == "flatten":
        why = "session stop. The book is closed out on exit; this is not a strategy signal."
    else:
        why = "strategy generated an exit signal on the latest bar."
    body = (f"Signal: exit at {price:.4f}. Closing {shares:g} units.\n\n"
            f"Reason: {why} "
            f"Realized P&L will land in the session's paper_equity.csv row for this fill.")
    return title, body


def format_hold(
    *, strategy_name: str, symbol: str, price: float, poll_count: int,
) -> tuple[str, str]:
    title = f"HOLD  {symbol}  {strategy_name}"
    body = f"No entry/exit signal. Level-mode poll {poll_count}. Price {price:.4f}."
    return title, body


def format_hedge(*, symbol: str, detail: dict[str, Any]) -> tuple[str, str]:
    """Dynamic hedge rebalance alert."""
    weight = detail.get("weight", 0.0)
    delta = detail.get("delta", 0.0)
    drawdown = detail.get("drawdown", 0.0)
    action = "BUY" if delta > 0 else "SELL"
    title = f"HEDGE  {symbol}  {action}  x{abs(delta):.2f}"
    body = (f"Dollar-hedge overlay rebalance.\n\n"
            f"Target weight: {_pct(weight)}  ·  drawdown: {_pct(drawdown)}\n"
            f"Action: {action} {abs(delta):.2f} units of the hedge sleeve.")
    return title, body


# ---- intel events -------------------------------------------------------------------------------


def format_thesis(thesis: Any, *, theme_exemplars: dict[str, tuple[str, ...]] | None = None,
                    graph_context: dict[str, Any] | None = None,
                    intensity: Any = None) -> tuple[str, str]:
    """Thesis-fire alert — the interpretive story with exposures called out.

    ``thesis`` is a :class:`intel.interpret.Thesis` (duck-typed, so this stays testable without
    importing interpret at module load). ``theme_exemplars`` maps a theme to its exemplar tickers,
    used to render the "implicated tickers" block. ``graph_context`` is an optional dict for
    corroboration/persistence gloss (source count, consecutive-polls count). ``intensity`` is an
    optional :class:`intel.thesis_intensity.ThesisIntensity` (informational grading, 0-1).
    """
    title = f"THESIS  {thesis.name}  ({thesis.confidence})"
    lines: list[str] = []
    if thesis.evidence:
        lines.append("What the feed shows:")
        lines.append(_bullet(list(thesis.evidence)))
        lines.append("")
    if intensity is not None:
        lines.append("How strong (0-1, bounded log of value x time):")
        lines.append(f"  {intensity.summary()}")
        lines.append("")
    if thesis.inference:
        lines.append("What it means:")
        lines.append(f"  {thesis.inference}")
        lines.append("")
    if thesis.action:
        lines.append("What to do:")
        lines.append(f"  {thesis.action}")
        lines.append("")
    if thesis.themes and theme_exemplars:
        lines.append("Implicated exposures:")
        rows: list[str] = []
        for theme in thesis.themes:
            tickers = theme_exemplars.get(theme, ())
            if tickers:
                rows.append(f"{_theme_label(theme)}: {', '.join(tickers)}")
        if rows:
            lines.append(_bullet(rows))
            lines.append("")
    if graph_context:
        lines.append("Graph context:")
        rows = []
        if "consecutive_polls" in graph_context:
            rows.append(f"Thesis-fire streak: {graph_context['consecutive_polls']} consecutive polls")
        if "source_count" in graph_context:
            rows.append(f"Distinct sources corroborating: {graph_context['source_count']}")
        if rows:
            lines.append(_bullet(rows))
    return title, "\n".join(lines).rstrip()


def format_persistence(
    *, domain: str, run_length: int, threshold: int,
    class_scalars: dict[str, float] | None = None,
) -> tuple[str, str]:
    """Persistence-hit alert — a regime-detected story with class-scalar impact."""
    title = f"PERSISTENCE  {domain}  elevated {run_length} polls"
    lines: list[str] = []
    lines.append(f"Signal: 'elevated_in' for the '{domain}' domain has held for "
                  f"{run_length} consecutive polls (threshold {threshold}).")
    lines.append("")
    lines.append("What it means:")
    lines.append("  A single high acceleration ratio is noise. This many consecutive polls at the "
                  "same level is a regime — the graph journal is treating this as an active "
                  "condition rather than a spike.")
    if class_scalars:
        lines.append("")
        lines.append("Current class scalars (multiplicative sizing gate):")
        rows = [f"{cls}: {scal:.3f}" for cls, scal in sorted(class_scalars.items())]
        lines.append(_bullet(rows))
    return title, "\n".join(lines)


def format_wash(*, before: int, after: int, pruned: int,
                 per_predicate: dict[str, int] | None = None) -> tuple[str, str]:
    pct = (pruned / before * 100.0) if before else 0.0
    title = f"WASH  {pruned} edges pruned ({pct:.1f}%)"
    lines: list[str] = []
    lines.append(f"Temporal-gate wash swept {before:,} -> {after:,} edges in "
                  f"state/intel_graph.jsonl.")
    lines.append("Backup at state/intel_graph.jsonl.bak (last wash undo-able).")
    if per_predicate:
        lines.append("")
        lines.append("Per-predicate pruning:")
        rows = [f"{pred}: -{n}" for pred, n in sorted(per_predicate.items(), key=lambda kv: -kv[1])]
        lines.append(_bullet(rows))
    lines.append("")
    lines.append("Next wash: at least 72h from now (--wash-min-hours default).")
    return title, "\n".join(lines)


# Descriptive labels for the shadow market inputs. They name an observed state; no gate reads them.
VIX_CURVE_INVERTED = 1.0          # VIX above VIX3M
CREDIT_LAGGING_Z = -2.0           # credit ETF / IEF this many standard deviations under its year
NAMES_TOGETHER_PCT = 0.90         # lambda1/N in the top tenth of its year
MARKET_INPUTS_STALE_HOURS = 24.0  # daily bars: a day without a refresh is stale


def _age(seconds: float) -> str:
    if seconds < 2 * 3600:
        return f"{max(seconds, 0) / 60:.0f} min"
    if seconds < 48 * 3600:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


def format_market_inputs(payload: Mapping[str, Any] | None, *, now: datetime | None = None,
                         stale_hours: float = MARKET_INPUTS_STALE_HOURS) -> list[str]:
    """Heartbeat lines for the newest shadow market inputs, with their age; research context, read by no gate.

    ``payload`` is a journal ``market_inputs`` value (``monitor.market_inputs_feed.latest_market_inputs``), or
    ``None`` when no session has recorded one. A missing reading shows its reason; a label is added only where
    the reading crosses a descriptive line, and it describes, never directs.
    """
    if not payload:
        return ["none recorded: no session has journaled the market inputs yet."]
    inputs: Mapping[str, Any] = payload.get("inputs") or {}

    def _pct(row: Mapping[str, Any]) -> str:
        p = row.get("percentile")
        return f" (pct {p:.2f})" if isinstance(p, (int, float)) else ""

    def _row(name: str, label: str, body: Any) -> str:
        row = inputs.get(name) or {}
        value = row.get("value")
        if not isinstance(value, (int, float)):
            return f"{label} n/a: {row.get('reason') or 'not recorded'}"
        return str(body(row, float(value)))

    def _vix(row: Mapping[str, Any], v: float) -> str:
        return f"VIX/VIX3M {v:.2f}{_pct(row)}" + (" — VIX curve inverted" if v > VIX_CURVE_INVERTED else "")

    def _credit(label: str) -> Any:
        def _f(_row: Mapping[str, Any], v: float) -> str:
            return f"{label} z {v:+.1f}" + (" — credit lagging treasuries" if v <= CREDIT_LAGGING_Z else "")
        return _f

    def _corr(row: Mapping[str, Any], v: float) -> str:
        n = len((row.get("detail") or {}).get("names") or [])
        p = row.get("percentile")
        together = isinstance(p, (int, float)) and p >= NAMES_TOGETHER_PCT
        return f"λ1/N {v:.2f} over {n} names{_pct(row)}" + (" — names moving as one" if together else "")

    lines = [_row("vix_term", "VIX/VIX3M", _vix), _row("hyg_ief_z", "HYG/IEF", _credit("HYG/IEF")),
             _row("lqd_ief_z", "LQD/IEF", _credit("LQD/IEF")), _row("corr_lambda1", "λ1/N", _corr)]
    bars = sorted({str(r.get("as_of")) for r in inputs.values() if isinstance(r, Mapping) and r.get("as_of")})
    when = "computed at an unknown time"
    stale = ""
    try:
        computed = datetime.fromisoformat(str(payload["as_of"]))
        age = ((now or datetime.now(UTC)) - computed).total_seconds()
        when = f"computed {_age(age)} ago"
        if age > stale_hours * 3600:
            stale = f"STALE: no session has refreshed them in {_age(age)}."
    except (KeyError, ValueError, TypeError):
        pass
    span = "" if not bars else f", bars to {bars[0]}" if len(bars) == 1 else f", bars to {bars[0]}..{bars[-1]}"
    lines.append(when + span)
    if stale:
        lines.append(stale)
    return lines


def format_heartbeat(
    *, snapshot: Any, theses: list[Any], poll: int, polls_total: int, edges: int,
    strategic_risk_gate: float, conflict_gate: int, interval_hours: float,
    intensities: dict[str, Any] | None = None, market_inputs_lines: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Periodic liveness read — lets a silent thesis channel be told apart from a broken pipeline.

    ``snapshot`` is an :class:`intel.overlay.IntelSnapshot` and ``theses`` the named
    :class:`intel.interpret.Thesis` list (quiet-tape null already dropped), both duck-typed. The
    gates are passed in by the caller from ``interpret``'s constants so the message tracks any
    recalibration instead of hard-coding today's cutoffs.
    """
    title = ("HEARTBEAT  quiet tape" if not theses
             else f"HEARTBEAT  {len(theses)} {'thesis' if len(theses) == 1 else 'theses'} firing")
    lines: list[str] = [f"Graph journal is polling: poll {poll}/{polls_total}, "
                        f"journal {edges:,} edges."]
    readings_missing = not snapshot.strategic_risk and not snapshot.market
    if snapshot.degraded:
        lines.append("Snapshot is DEGRADED — the readings below are partial, so silence here is "
                     "missing data, not a quiet tape.")
    elif readings_missing:
        lines.append("Snapshot carries no readings although it is not flagged degraded — check "
                     "the feed before reading silence as calm.")
    lines.append("")
    lines.append("Theses firing:")
    def _thesis_row(t: Any) -> str:
        r = (intensities or {}).get(t.name)
        return f"{t.name} ({t.confidence})" + (f", intensity {r.intensity:.2f}" if r else "")

    lines.append(_bullet([_thesis_row(t) for t in theses]) if theses
                 else "  none — no configuration cleared its gate.")
    lines.append("")
    lines.append("Readings vs thesis gates:")
    vix = snapshot.market.get("equity_vol")
    fg = snapshot.fear_greed
    accel = snapshot.event_acceleration or {}
    rows = [
        f"strategic-risk index {snapshot.strategic_risk:.0f}/100 "
        f"(complacency gate >= {strategic_risk_gate:.0f})",
        f"active conflict escalations {snapshot.conflict_events_active} "
        f"(conflict gate >= {conflict_gate})",
        f"VIX {vix:.1f}" if vix is not None else "VIX n/a",
        f"fear/greed {fg:.0f}" if fg is not None else "fear/greed n/a",
    ]
    if accel:
        rows.append("event flow vs baseline: " + ", ".join(
            f"{dom} {accel[dom]:.1f}x" for dom in ("energy", "conflict", "military") if dom in accel))
    lines.append(_bullet(rows))
    lines.append("")
    lines.append("These are the inputs the interpret layer reads — research context, not a signal.")
    if market_inputs_lines is not None:
        lines.append("")
        lines.append("Market inputs (shadow; recorded for measurement, read by no gate):")
        lines.append(_bullet(list(market_inputs_lines)))
    lines.append(f"Next heartbeat in ~{interval_hours:g}h.")
    return title, "\n".join(lines)


def format_disclosure(
    *, symbol: str, purchases: list[dict[str, Any]], held: bool, via_fund: str | None = None,
    weight: float | None = None, weights_as_of: Any = None, weights_stale: bool = False,
    cluster_people: int | None = None, sales_in_window: int = 0, max_listed: int = 3,
    influence_notes: list[str] | None = None,
) -> tuple[str, str]:
    """An influential-buyer alert: a public filing of a past purchase, reported, never advised on.

    Every ``purchases`` row is a dict of plain values (``filer_name``, ``filer_role``, ``quantity``,
    ``price``, ``value``, ``currency``, ``transaction_date``, ``filed_at``, ``lag_days``,
    ``filing_url``, ``amended``) so this formatter imports nothing from the disclosure package. The
    title carries the fixed ``DISCLOSURE`` tag that tells it apart from a trade alert on a phone.
    """
    n = len(purchases)
    officials = sum(1 for p in purchases if p.get("official"))
    kind = "insider" if not officials else "official" if officials == n else "insider and official"
    buyers = "buyers" if officials else "insiders"
    if cluster_people:
        title = f"DISCLOSURE  {symbol}  {cluster_people} {buyers} have filed purchases"
    else:
        title = f"DISCLOSURE  {symbol}  {n} {kind} purchase{'s' if n != 1 else ''} filed"

    lines: list[str] = ["What was filed:"]
    for p in purchases[:max_listed]:
        who = p["filer_name"] + (f" ({p['filer_role']})" if p.get("filer_role") else "")
        size = ""
        if p.get("quantity") is not None:
            size = f" of {p['quantity']:,.0f} shares"
            if p.get("price") is not None:
                size += f" at {p['price']:,.2f} {p['currency']}"
            if p.get("value") is not None:
                size += f", about {p['value']:,.0f} {p['currency']}"
        if p.get("value_low") is not None:
            high = p.get("value_high")
            size = (f" worth {p['value_low']:,.0f} to {high:,.0f} {p['currency']} (a range)" if high is not None
                    else f" worth over {p['value_low']:,.0f} {p['currency']}")
        if p.get("stake_percent") is not None:
            stake = f"{p['stake_percent']:g}% of the class"
            if p.get("filer_class"):
                stake += f"; the filing's own type code reads as {str(p['filer_class']).replace('_', ' ')}"
            lines.append(
                f"  · {who} filed a stake notice of {stake} (the filing states a holding, not a trade size). "
                f"Event {p['transaction_date']}, filed {p['filed_at']:%Y-%m-%d}, {p['lag_days']} days later."
                + (" This is an amended filing." if p.get("amended") else "")
            )
            continue
        lines.append(
            f"  · {who} reported a purchase{size}. Traded {p['transaction_date']}, filed "
            f"{p['filed_at']:%Y-%m-%d}, {p['lag_days']} days later."
            + (" This is an amended filing." if p.get("amended") else "")
        )
    if n > max_listed:
        lines.append(f"  · and {n - max_listed} more in this scan.")
    lines.append("")

    if via_fund:
        pct = f"{weight * 100:.1f}%" if weight is not None else "a weight not stated"
        lines.append(f"Reached through {via_fund}, where {symbol} is {pct} of the fund"
                     + (f" as of {weights_as_of}." if weights_as_of else "."))
        if weights_stale:
            lines.append("Those weights are older than the configured age, so the fund may now hold more or less.")
        lines.append(f"This is a filing about {symbol}, not about {via_fund} itself.")
    elif held:
        lines.append(f"The desk holds {symbol}.")
    else:
        lines.append(f"{symbol} is watched by the desk and not held.")
    lines.extend(influence_notes or [])
    if cluster_people:
        lines.append(f"{cluster_people} different {buyers} have filed purchases in {symbol} within the cluster window.")
    if sales_in_window:
        lines.append(f"In the same window {sales_in_window} sale filing{'s were' if sales_in_window != 1 else ' was'} "
                     f"also reported, which changes how the purchases read.")
    lines.append("")
    lines.append("This reports a past purchase from a public filing. It does not say why it was made.")
    for p in purchases[:max_listed]:
        lines.append(f"Filing: {p['filing_url']}")
    return title, "\n".join(lines)
