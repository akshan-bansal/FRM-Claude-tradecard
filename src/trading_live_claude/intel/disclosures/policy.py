"""Which new disclosures become an alert, and why the rest do not.

The symbol gate runs first, for every disclosure: an alert is only for a symbol the desk holds, has in its
universe, or reaches through a fund by the look-through rule. Everything else is ``out_of_scope`` and is
recorded, never pushed. A muted symbol is never pushed either.

Only purchases alert. A sale is counted as context inside a purchase alert and never alerts on its own.

This module imports nothing from ``execution``: it can inform the operator and cannot touch an order.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from .influencers import Influencers
from .lookthrough import FundWeights, qualifies
from .models import Disclosure
from .store import DisclosureStore


@dataclass(frozen=True)
class PolicyConfig:
    cluster_min_people: int = 3
    cluster_days: int = 30
    cooldown_hours: float = 24.0       # per symbol; 0 = off
    daily_cap: int = 20                # per UTC day; 0 = off
    top_n: int = 10
    min_value: float = 250_000.0
    weights_max_age_days: int = 45


@dataclass(frozen=True)
class Scope:
    held: frozenset[str]
    universe: frozenset[str]
    muted: frozenset[str]
    funds: Mapping[str, FundWeights]
    influencers: Influencers = field(default_factory=Influencers)


@dataclass(frozen=True)
class AlertDecision:
    symbol: str
    primary: Disclosure
    purchases: tuple[Disclosure, ...]
    triggers: tuple[str, ...]
    held: bool
    via_fund: str | None
    weight: float | None
    weights_as_of: date | None
    weights_stale: bool
    cluster_people: int | None
    sales_in_window: int
    influence_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Skipped:
    disclosure: Disclosure
    reason: str     # out_of_scope | muted | amendment_of_known_trade | cooldown | capped


def independent_buyers(rows: Sequence[Disclosure]) -> int:
    """How many separate buyers are behind ``rows``. Owners who file one trade jointly are one buyer, and so
    are any two groups that share an owner."""
    group: dict[str, str] = {}

    def root(filer: str) -> str:
        while group.setdefault(filer, filer) != filer:
            filer = group[filer]
        return filer

    first: dict[str, str] = {}
    for d in rows:
        group[root(d.filer_id)] = root(first.setdefault(d.filing_id, d.filer_id))
    return len({root(d.filer_id) for d in rows})


def _scope_reason(d: Disclosure, scope: Scope, cfg: PolicyConfig) -> tuple[list[str], str | None, FundWeights | None]:
    """The triggers that put ``d`` inside the gate, and the fund it came through (if it came through one)."""
    triggers: list[str] = []
    if d.symbol in scope.held:
        triggers.append("held")
    elif d.symbol in scope.universe:
        triggers.append("universe")
    via: str | None = None
    via_weights: FundWeights | None = None
    for fund, weights in sorted(scope.funds.items(), key=lambda kv: -kv[1].weights.get(d.symbol, 0.0)):
        why = qualifies(d, weights, top_n=cfg.top_n, min_value=cfg.min_value)
        if why:
            triggers.append(f"lookthrough:{why}")
            via, via_weights = fund, weights
            break
    return triggers, via, via_weights


def evaluate(
    new: Sequence[Disclosure],
    store: DisclosureStore,
    scope: Scope,
    cfg: PolicyConfig,
    now: datetime | None = None,
) -> tuple[list[AlertDecision], list[Skipped]]:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    skipped: list[Skipped] = []
    grouped: dict[str, list[tuple[Disclosure, list[str], str | None, FundWeights | None]]] = defaultdict(list)

    for d in new:
        if d.side != "buy":
            continue                      # a sale is context, never an alert of its own
        if d.symbol in scope.muted:
            skipped.append(Skipped(d, "muted"))
            continue
        if d.amended and store.earlier_report_of(d):
            skipped.append(Skipped(d, "amendment_of_known_trade"))
            continue
        triggers, via, via_weights = _scope_reason(d, scope, cfg)
        if not triggers:
            skipped.append(Skipped(d, "out_of_scope"))
            continue
        listed, _notes = scope.influencers.notes_for(d)
        triggers = [*triggers, *listed]
        grouped[d.symbol].append((d, triggers, via, via_weights))

    decisions: list[AlertDecision] = []
    for symbol, rows in grouped.items():
        rows.sort(key=lambda r: (-(r[0].comparable_value() or 0.0), r[0].filed_at))
        primary, _t, via, via_weights = rows[0]
        triggers = list(dict.fromkeys(t for _d, ts, _v, _w in rows for t in ts))
        until = max(d.filed_at for d, *_ in rows)
        # Windowed on filed_at, the moment each filing became knowable, never on the trade's own date.
        people = independent_buyers(store.window(symbol, "buy", until=until, days=cfg.cluster_days))
        cluster = people >= cfg.cluster_min_people
        if cluster:
            triggers.append("cluster")
        decisions.append(AlertDecision(
            symbol=symbol, primary=primary, purchases=tuple(d for d, *_ in rows), triggers=tuple(triggers),
            held=symbol in scope.held, via_fund=via,
            weight=via_weights.weights.get(symbol) if via_weights else None,
            weights_as_of=via_weights.as_of if via_weights else None,
            weights_stale=bool(via_weights and via_weights.is_stale(cfg.weights_max_age_days, now.date())),
            cluster_people=people if cluster else None,
            sales_in_window=len(store.window(symbol, "sell", until=until, days=cfg.cluster_days)),
            influence_notes=tuple(dict.fromkeys(n for d, *_ in rows for n in scope.influencers.notes_for(d)[1])),
        ))

    # The strongest first, so a daily cap keeps those: a cluster, then a held name, then the larger value.
    decisions.sort(key=lambda a: ("cluster" not in a.triggers, not a.held, -(a.primary.comparable_value() or 0.0), a.symbol))

    sent_today = store.alerts_on(now.date())
    kept: list[AlertDecision] = []
    for a in decisions:
        last = store.last_alert(a.symbol)
        if cfg.cooldown_hours and last and now - last < timedelta(hours=cfg.cooldown_hours):
            skipped.extend(Skipped(d, "cooldown") for d in a.purchases)
            continue
        if cfg.daily_cap and sent_today + len(kept) >= cfg.daily_cap:
            skipped.extend(Skipped(d, "capped") for d in a.purchases)
            continue
        kept.append(a)
    return kept, skipped
