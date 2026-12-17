"""One scan: read filings for the symbols in scope, remember them, decide, tell the operator.

Alerts only. This module imports nothing from ``execution`` and writes no order, size or gate input. A source
that fails for one symbol is recorded and the rest carry on; an alert that cannot be delivered is logged and
never raised, because an alerting outage must not break anything else.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from ...audit.ledger import Ledger
from ...logging_setup import get_logger
from ...monitor.alerter import Alerter
from ...venues import venue_for
from ..notification import format_disclosure
from .edgar import SourceError, default_since
from .influencers import load_influencers
from .lookthrough import FundWeights, load_weights
from .models import Disclosure
from .policy import AlertDecision, PolicyConfig, Scope, evaluate
from .store import DisclosureStore

log = get_logger(__name__)

LEDGER_STREAM = "thesis"
SHADOW = "shadow"


class DisclosureSource(Protocol):
    def fetch(self, symbol: str, *, since: Any) -> list[Disclosure]: ...


class CombinedSource:
    """Several regimes as one. One failing is recorded in ``errors`` and the others are still read."""

    def __init__(self, sources: Iterable[DisclosureSource]) -> None:
        self.sources = list(sources)
        self.errors: list[str] = []

    def fetch(self, symbol: str, *, since: Any) -> list[Disclosure]:
        out: list[Disclosure] = []
        for source in self.sources:
            try:
                out.extend(source.fetch(symbol, since=since))
            except SourceError as e:
                if str(e) not in self.errors:
                    self.errors.append(str(e))
        return out


@dataclass
class ScanResult:
    observed: int = 0
    alerted: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    scanned: list[str] = field(default_factory=list)


def _names(text: str) -> frozenset[str]:
    return frozenset(p.strip().upper() for p in (text or "").split(",") if p.strip())


def _is_us_equity(symbol: str) -> bool:
    """P0 reads US filings only: an unsuffixed ticker. Futures, crypto and other listings are not covered yet."""
    return venue_for(symbol)[0].code == "US" and not symbol.startswith("/") and "/" not in symbol


def build_scope(settings: Any, held: Iterable[str]) -> Scope:
    held_set = frozenset(s.strip().upper() for s in held if s.strip())
    universe = _names(settings.default_symbols) | _names(settings.autonomous_symbols)
    funds: dict[str, FundWeights] = {}
    for sym in sorted(held_set | universe):
        w = load_weights(settings.state_dir, sym)
        if w is not None:
            funds[sym] = w
    return Scope(held=held_set, universe=universe, muted=_names(settings.mute_alerts), funds=funds,
                 influencers=load_influencers())


def policy_config(settings: Any) -> PolicyConfig:
    return PolicyConfig(
        cluster_min_people=settings.disclosure_cluster_min_people, cluster_days=settings.disclosure_cluster_days,
        cooldown_hours=settings.disclosure_cooldown_hours, daily_cap=settings.disclosure_daily_cap,
        top_n=settings.disclosure_lookthrough_top_n, min_value=settings.disclosure_lookthrough_min_value,
        weights_max_age_days=settings.disclosure_weights_max_age_days,
    )


def candidates(scope: Scope) -> list[str]:
    """Issuers to read: held and watched single names, and every constituent of a fund in scope.

    A fund itself files nothing, so it is not read. Constituents are read in full, not only the top
    holdings, because the large-purchase rule can admit any of them.
    """
    names = (scope.held | scope.universe) - set(scope.funds)
    for w in scope.funds.values():
        names |= set(w.weights)
    return sorted(s for s in names if _is_us_equity(s) and s not in scope.muted)


def _row(d: Disclosure) -> dict[str, Any]:
    return {
        "filer_name": d.filer_name, "filer_role": d.filer_role, "quantity": d.quantity, "price": d.price,
        "value": d.value, "currency": d.currency, "transaction_date": d.transaction_date,
        "filed_at": d.filed_at, "lag_days": d.lag_days, "filing_url": d.filing_url, "amended": d.amended,
        "official": d.filer_type == "official", "stake_percent": d.stake_percent, "filer_class": d.filer_class, "value_low": d.value_low, "value_high": d.value_high,
    }


def same_purchase(purchases: Iterable[Disclosure]) -> list[dict[str, Any]]:
    """One alert line per trade. A joint filing reports one trade once per owner; the line names them all."""
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for d in purchases:
        row = rows.get((d.filing_id, d.line_no))
        if row is None:
            rows[(d.filing_id, d.line_no)] = _row(d)
        else:
            row["filer_name"] += f" and {d.filer_name}"
            row["filer_role"] = "joint filing"
    return list(rows.values())


def render(a: AlertDecision) -> tuple[str, str]:
    return format_disclosure(
        symbol=a.symbol, purchases=same_purchase(a.purchases), held=a.held, via_fund=a.via_fund,
        weight=a.weight, weights_as_of=a.weights_as_of, weights_stale=a.weights_stale,
        cluster_people=a.cluster_people, sales_in_window=a.sales_in_window, influence_notes=list(a.influence_notes),
    )


def scan_once(
    settings: Any,
    source: DisclosureSource,
    alerter: Alerter,
    held: Iterable[str] = (),
    *,
    store: DisclosureStore | None = None,
    ledger: Ledger | None = None,
    now: datetime | None = None,
    since_days: int = 14,
    only: Callable[[str], bool] | None = None,
) -> ScanResult:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    result = ScanResult()
    scope = build_scope(settings, held)
    own_store = store is None
    store = store or DisclosureStore(settings.state_dir)
    ledger = ledger or Ledger(Path(settings.state_dir) / "ledger", stream=LEDGER_STREAM, mode=SHADOW, shared=True)
    since = default_since(since_days, now)
    try:
        fetched: list[Disclosure] = []
        for symbol in candidates(scope):
            if only is not None and not only(symbol):
                continue
            result.scanned.append(symbol)
            try:
                fetched.extend(source.fetch(symbol, since=since))
            except SourceError as e:
                result.errors.append(f"{symbol}: {e}")
                log.warning("disclosures.scan.symbol_failed", symbol=symbol, error=str(e))

        new = store.add_many(fetched)
        result.observed = len(new)
        for d in new:
            ledger.append("DISCLOSURE_OBSERVED", {
                "regime": d.regime, "filing_id": d.filing_id, "filer_id": d.filer_id, "line_no": d.line_no,
                "symbol": d.symbol, "side": d.side, "transaction_date": d.transaction_date.isoformat(),
                "filed_at": d.filed_at.isoformat(), "filing_url": d.filing_url, "amended": d.amended,
            }, at=d.ingested_at)

        decisions, skipped = evaluate([*store.take_pending(), *new], store, scope, policy_config(settings), now)
        for s in skipped:
            result.skipped[s.reason] = result.skipped.get(s.reason, 0) + 1

        for a in decisions:
            title, body = render(a)
            try:
                alerter.send(title, body)
            except Exception as e:     # an alerting outage must not break the scan
                log.warning("disclosures.scan.alert_failed", symbol=a.symbol, error=str(e))
                result.errors.append(f"{a.symbol}: alert not delivered: {e}")
                store.mark_pending(a.purchases)    # tried again on the next scan, not lost
                continue
            store.record_alert(a.symbol, now)
            result.alerted += 1
            ledger.append("DISCLOSURE_ALERTED", {
                "symbol": a.symbol, "triggers": list(a.triggers), "held": a.held, "via_fund": a.via_fund,
                "constituent_weight": a.weight, "weights_as_of": a.weights_as_of.isoformat() if a.weights_as_of else None,
                "cluster_people": a.cluster_people, "filing_ids": [d.filing_id for d in a.purchases],
            }, at=now)
    finally:
        if own_store:
            store.close()
    return result
