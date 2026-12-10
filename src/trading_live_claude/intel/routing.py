"""Route monitored symbols to overlay asset classes, and provide a refreshing overlay callable.

The live monitor asks ``overlay_for(symbol)`` for the current de-risk decision that applies to a
symbol. That needs two things: a map from symbol to overlay asset class (``classify_symbol``), and a
periodically-refreshed set of :class:`~trading_live_claude.intel.overlay.OverlayDecision`s built from
a live snapshot (:class:`OverlayProvider`). The provider is deliberately fail-safe: if a refresh
raises it keeps the last good decisions, and if it has never had a good read it returns ``None`` so
the monitor behaves exactly as if no overlay were configured. A vendor outage usually does not raise:
``WorldMonitorClient.snapshot`` catches each failed call and returns a degraded snapshot, whose
decisions replace the last good ones at no more than ``degraded_cap``.

This module also provides :class:`PersistenceGate`, an entry-side halt built on the intel graph's
``edge_persistence`` query. The rule it enforces: an entry in a symbol whose overlay class is
exposed to domain X only fires if X has NOT been persistently elevated for N or more consecutive
polls. This turns the difference between "one 6x event-acceleration spike is noise" and "the same
6x reading across five polls is a regime" from a docstring into an enforceable check.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_live_claude.data.futures_calendar import ROOT_CALENDARS
from trading_live_claude.intel.graph import (
    Edge,
    _age_hours,
    default_graph_journal,
    edge_persistence,
    load_edges,
)
from trading_live_claude.intel.history import append_snapshot
from trading_live_claude.intel.overlay import (
    IntelSnapshot,
    OverlayClass,
    OverlayDecision,
    RiskOverlay,
)
from trading_live_claude.logging_setup import get_logger

log = get_logger(__name__)

# Bare tickers that are crypto even without a pair separator.
_CRYPTO_BASES = {"BTC", "XBT", "ETH", "XMR", "XRP", "XLM", "LINK", "SOL", "ADA", "DOGE", "PAXG"}
# ETFs / symbols that track a physical commodity broad basket (not the miners, which trade as
# equities). Precious metals split into their own class below — they carry a distinct safe-haven
# character (strong dxy inverse correlation, muted risk-off trimming) that the broad-commodity
# overlay does not model.
_COMMODITY_SYMBOLS = {"USO", "UNG", "DBC", "GSG", "DBA"}
# Physical precious-metals ETFs. Safe-haven behaviour distinct from broad commodities: rallies on
# conflict / disaster / weakening USD, still gets partial trimming in a global risk-off squeeze.
_PRECIOUS_METALS_SYMBOLS = {"GLD", "IAU", "SLV", "PSLV", "SGOL", "SIVR", "PPLT", "PALL",
                              "CGL.TO", "CGL-C.TO"}
# Fixed-income ETFs — treasuries, munis, corporate bonds, aggregates. Rate/credit exposure has its
# own overlay branch: bonds usually rally in risk-off (flight-to-quality), so their scalar de-risks
# more gently than equity for the same news.
_FIXED_INCOME_SYMBOLS = {
    "TLT", "IEF", "SHY", "TLH", "IEI", "GOVT",              # US treasuries by duration
    "BND", "AGG", "MBB",                                     # aggregates + mortgage
    "LQD", "HYG", "JNK", "EMB",                              # corporate + EM debt
    "XBB.TO", "ZAG.TO", "VAB.TO", "ZFL.TO", "ZDB.TO",       # Canadian bond ETFs
    "MUB", "TFI",                                            # US municipal
}
# Common FX quote/base codes, for detecting 6-letter pairs like EURUSD / USDCAD.
_FX_CODES = {"USD", "CAD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "MXN", "CNH", "SEK", "NOK"}


def classify_symbol(symbol: str, overrides: Mapping[str, OverlayClass] | None = None) -> OverlayClass:
    """Best-effort overlay asset class for a symbol. Explicit ``overrides`` always win.

    Heuristics (in order): a Kraken-style ``BASE/QUOTE`` or crypto base -> ``crypto``; a 6-letter
    FX pair of known currency codes -> ``fx``; a leading ``/`` futures root -> ``future``; a known
    fixed-income ETF -> ``fixed_income``; a known precious-metals ETF -> ``precious_metals``; a
    known broad-commodity ETF -> ``commodity``; everything else -> ``equity`` (the common case here).
    """
    s = symbol.strip().upper()
    if overrides and s in {k.upper(): v for k, v in overrides.items()}:
        return {k.upper(): v for k, v in overrides.items()}[s]
    if s.startswith("/"):
        return "future"   # futures root notation (/ES) — before the crypto "/" check
    if "/" in s:
        # BASE/QUOTE is crypto (Kraken) unless both legs are fiat codes: EUR/USD is FX. Checked
        # here because the 6-letter FX test below never sees the slash form (fixed 2026-09-18).
        base, _, quote = s.partition("/")
        return "fx" if base in _FX_CODES and quote in _FX_CODES else "crypto"
    if s.split("-")[0] in _CRYPTO_BASES:
        return "crypto"
    if len(s) == 6 and s[:3] in _FX_CODES and s[3:] in _FX_CODES:
        return "fx"
    # Bonds and precious metals are checked BEFORE broad commodity — TLT is not a commodity, GLD
    # is not a broad-basket commodity even though it was previously bucketed there.
    if s in _FIXED_INCOME_SYMBOLS:
        return "fixed_income"
    if s in _PRECIOUS_METALS_SYMBOLS:
        return "precious_metals"
    if s in _COMMODITY_SYMBOLS:
        return "commodity"
    return "equity"


def futures_overrides(roots: Iterable[str]) -> dict[str, OverlayClass]:
    """``class_overrides`` for roots a session trades as futures (paper_ib/sweep_ib ``--futures``)."""
    return {r.strip().upper(): "future" for r in roots if r.strip()}


def classify_instrument(symbol: str, venue: str,
                        overrides: Mapping[str, OverlayClass] | None = None) -> OverlayClass:
    """Overlay class when the venue is known. Use this, not :func:`classify_symbol`, wherever the venue
    is in hand, so every consumer agrees.

    The venue settles what the ticker cannot: every Kraken pair is crypto, and on IB a registered futures
    root (GC, SIL) is a future even though the same letters are also a stock or ETF ticker. Everything
    else goes through :func:`classify_symbol`; explicit ``overrides`` win over both.
    """
    s = symbol.strip().upper()
    if overrides and s in {k.upper() for k in overrides}:
        return classify_symbol(symbol, overrides)
    v = venue.strip().lower()
    if v == "kraken":
        return "crypto"
    if v == "ib" and s.lstrip("/") in ROOT_CALENDARS:
        return "future"
    return classify_symbol(symbol, overrides)


class OverlayProvider:
    """Callable ``(symbol) -> OverlayDecision | None`` backed by a refreshing live snapshot.

    ``snapshot_fn`` is a *synchronous* zero-arg callable returning a fresh :class:`IntelSnapshot`
    (the CLI wraps the async WorldMonitor client in one). Decisions are recomputed at most every
    ``refresh_seconds``; failures are swallowed so the monitor loop never breaks on intel I/O.

    ``background=True`` refreshes stale decisions on a daemon thread and keeps serving the previous
    ones until it lands (stale-while-revalidate). Only the very first fetch blocks, since there is
    nothing to serve yet. 2026-09-18: synchronous refresh ran inside the trading loop's first entry
    evaluation after each TTL, stalling the whole poll for the snapshot fetch (measured 3.2 s).
    Default False keeps the synchronous behaviour for existing callers.
    """

    def __init__(self, snapshot_fn: Callable[[], IntelSnapshot], *, refresh_seconds: float = 900.0,
                 overlay: RiskOverlay | None = None,
                 class_overrides: Mapping[str, OverlayClass] | None = None,
                 journal: bool = True,
                 background: bool = False) -> None:
        self._snapshot_fn = snapshot_fn
        self._background = background
        self._inflight_lock = threading.Lock()
        self._inflight = False
        self._refresh = refresh_seconds
        self._overlay = overlay or RiskOverlay()
        self._overrides = class_overrides
        self._journal = journal
        self._decisions: dict[OverlayClass, OverlayDecision] | None = None
        self._last_snapshot: IntelSnapshot | None = None
        self._ts = 0.0
        self._own_loop = False       # start_background: refreshes come from its thread, never a poll
        # Shadow market inputs, computed on the trading thread and offered here; the next journal row takes them.
        self._inputs_lock = threading.Lock()
        self._pending_inputs: dict[str, Any] | None = None

    def start_background(self) -> threading.Thread:
        """Read once now, then refresh on a daemon thread, so a slow vendor cannot hold up a poll.

        Otherwise the refresh runs inside ``LiveMonitor.step`` on an entry evaluation, and several vendor
        calls in sequence could delay the rest of the poll, exits included. The first read is synchronous
        so a session's first entries are not evaluated with no overlay at all.
        """
        self.refresh(force=True)
        self._background = self._own_loop = True

        def _loop() -> None:
            while True:
                time.sleep(self._refresh)
                self.refresh(force=True)

        thread = threading.Thread(target=_loop, daemon=True, name="overlay-refresh")
        thread.start()
        return thread

    def offer_market_inputs(self, payload: Mapping[str, Any]) -> None:
        """Hand over the latest shadow market inputs; the next journal row carries them, under their own key.

        Called on the trading thread, which made the broker reads; this thread makes none. The latest offer
        wins: one not yet journaled when the next arrives is replaced, and that is logged.
        """
        with self._inputs_lock:
            if self._pending_inputs is not None:
                log.warning("overlay.market_inputs_superseded", as_of=self._pending_inputs.get("as_of"))
            self._pending_inputs = dict(payload)

    def _take_market_inputs(self) -> dict[str, Any] | None:
        with self._inputs_lock:
            taken, self._pending_inputs = self._pending_inputs, None
            return taken

    @property
    def last_snapshot(self) -> IntelSnapshot | None:
        """Last successfully-fetched snapshot, or None if no refresh has succeeded yet.

        Exposed so downstream consumers (interpret, agents, thesis alerters) can act on the
        exact same snapshot the overlay decided on — no second fetch, no drift between the
        decision layer and the reasoning layer.
        """
        return self._last_snapshot

    def refresh(self, *, force: bool = False) -> None:
        if not force and self._decisions is not None and (time.monotonic() - self._ts) < self._refresh:
            return
        if self._background and self._decisions is not None:
            with self._inflight_lock:
                if self._inflight:
                    return
                self._inflight = True
            threading.Thread(target=self._refresh_bg, name="overlay-refresh", daemon=True).start()
            return
        self._fetch()

    def _refresh_bg(self) -> None:
        try:
            self._fetch()
        finally:
            with self._inflight_lock:
                self._inflight = False

    def _fetch(self) -> None:
        try:
            snap = self._snapshot_fn()
            decisions = self._overlay.evaluate(snap)
            if snap.degraded and self._decisions is not None:
                decisions = self._tighter_of_prior(decisions, self._decisions)
            self._decisions = decisions
            self._last_snapshot = snap
            self._ts = time.monotonic()
            # Every live read goes into the journal — the monitor is the highest-frequency consumer
            # of the feed, so it is where the point-in-time history actually accrues.
            if self._journal:
                append_snapshot(snap, self._decisions, market_inputs=self._take_market_inputs())
            log.info("overlay.refreshed", degraded=snap.degraded,
                     scalars={c: d.scalar for c, d in self._decisions.items()})
        except Exception as e:  # keep last good decisions; never break the monitor
            log.warning("overlay.refresh_failed", error=str(e))

    @staticmethod
    def _tighter_of_prior(new: dict[OverlayClass, OverlayDecision],
                          prior: dict[OverlayClass, OverlayDecision]) -> dict[OverlayClass, OverlayDecision]:
        """An outage may tighten the overlay and never loosen it (user decision, 2026-12-06).

        A degraded read rests on missing readings, so each class takes the lower of its capped scalar and
        the previous decision's, and stays halted if it was. A clean read replaces it as before.
        """
        out: dict[OverlayClass, OverlayDecision] = {}
        for cls, d in new.items():
            p = prior.get(cls)
            if p is None or (p.scalar >= d.scalar and not p.halt_new_entries):
                out[cls] = d
                continue
            out[cls] = replace(
                d, scalar=min(d.scalar, p.scalar), halt_new_entries=d.halt_new_entries or p.halt_new_entries,
                reasons=[*d.reasons, f"held at the prior read's x{p.scalar:.2f} while the feed is degraded"])
        return out

    def __call__(self, symbol: str) -> OverlayDecision | None:
        if not self._own_loop:
            self.refresh()
        if self._decisions is None:
            return None
        return self._decisions.get(classify_symbol(symbol, self._overrides))


# ============================================================================================
# Persistence gate — cross-path tier 3
# ============================================================================================


# Class-to-domain mapping. Each overlay class is exposed to a subset of the graph's watched
# domains (energy / conflict / military / economy). The mapping mirrors the ``_compose``
# branches in :class:`~trading_live_claude.intel.overlay.RiskOverlay` — anything that shows up in
# a class's gate list is a candidate for the persistence gate. Ordering is not significant; the
# gate short-circuits on the first persistent domain it finds. ``disaster`` is left out on purpose,
# by the user's decision (2026-11-01): this desk does not seek to trade on disasters.
_CLASS_TO_DOMAINS: Mapping[OverlayClass, tuple[str, ...]] = {
    "equity":          ("conflict", "military"),
    "future":          ("conflict", "military", "energy"),
    "commodity":       ("energy", "conflict"),
    "crypto":          ("conflict", "military"),
    "fx":              ("conflict", "energy", "economy"),
    "fixed_income":    ("economy", "conflict"),
    "precious_metals": ("conflict", "energy"),
}


class PersistenceGate:
    """Callable ``(symbol) -> (halt: bool, reason: str)`` — refuses new entries when the symbol's
    overlay-class domains have been elevated across at least ``min_polls`` consecutive polls.

    Reads ``state/intel_graph.jsonl`` fresh on each poll (bounded — the file is append-only and
    the query is O(edges) per call). Refresh cadence caps the disk-read rate so a tight monitor
    loop doesn't re-read a hundred-thousand-edge file every 60 seconds; between refreshes the
    last computed decision is reused.

    A gate that cannot read the graph (missing file, parse error) fails OPEN — treats every
    symbol as clear. This matches the framework's rule that a broken intel path never causes an
    unexpected halt. So does a stale journal: a run whose newest poll is older than
    ``max_age_hours`` counts as no run, because a stopped poller says nothing about today.

    Wire like :class:`OverlayProvider`::

        gate = PersistenceGate(min_polls=5, refresh_seconds=60.0)
        monitor = LiveMonitor(..., persistence_for=gate)
    """

    def __init__(self, *, min_polls: int = 5, refresh_seconds: float = 60.0,
                 max_age_hours: float | None = 6.0,
                 graph_path: str | Path | None = None,
                 class_overrides: Mapping[str, OverlayClass] | None = None) -> None:
        self.min_polls = int(min_polls)
        self._refresh = float(refresh_seconds)
        self._max_age_hours = max_age_hours
        self._graph_path = Path(graph_path) if graph_path is not None else default_graph_journal()
        self._overrides = class_overrides
        # Precomputed per-domain persistence, refreshed on cadence. None → not yet read.
        self._persistence_by_domain: dict[str, int] | None = None
        self._ts = 0.0
        self._stale_noted: str | None = None       # the newest poll we already warned about

    def refresh(self, *, force: bool = False) -> None:
        if not force and self._persistence_by_domain is not None and (
            time.monotonic() - self._ts
        ) < self._refresh:
            return
        try:
            edges = load_edges(self._graph_path)
            self._persistence_by_domain = {
                dom: edge_persistence(edges, predicate="elevated_in", object=("domain", dom),
                                      max_age_hours=self._max_age_hours)
                for doms in _CLASS_TO_DOMAINS.values() for dom in doms
            }
            self._ts = time.monotonic()
            self._warn_if_stale(edges)
            log.info("persistence_gate.refreshed",
                     persistence=self._persistence_by_domain, min_polls=self.min_polls)
        except Exception as e:                          # fail-open: never halt on graph I/O errors
            log.warning("persistence_gate.refresh_failed", error=str(e))
            self._persistence_by_domain = {}

    def _warn_if_stale(self, edges: Sequence[Edge]) -> None:
        """A run older than the limit counts as no run, which looks just like a calm market. Say so,
        once per poll it is stuck on, so a dead poller is visible."""
        if self._max_age_hours is None:
            return
        polls = [e for e in edges if "poll" in (e.subject[0], e.object[0]) and e.as_of]
        if not polls:
            return
        newest = max(polls, key=lambda e: e.as_of)
        age_hours = _age_hours(newest, datetime.now(UTC))
        if age_hours is not None and age_hours > self._max_age_hours and newest.as_of != self._stale_noted:
            self._stale_noted = newest.as_of
            log.warning("persistence_gate.stale_run", age_hours=round(age_hours, 1),
                        max_age_hours=self._max_age_hours, graph=str(self._graph_path))

    def __call__(self, symbol: str) -> tuple[bool, str]:
        self.refresh()
        if not self._persistence_by_domain:
            return (False, "")
        cls = classify_symbol(symbol, self._overrides)
        domains = _CLASS_TO_DOMAINS.get(cls, ())
        # Halt if ANY of the class's exposed domains has persistently been elevated. Report the
        # domain with the longest run so the alert names the actual driver, not just "some domain".
        offenders = [(d, self._persistence_by_domain.get(d, 0)) for d in domains
                     if self._persistence_by_domain.get(d, 0) >= self.min_polls]
        if not offenders:
            return (False, "")
        driver, run = max(offenders, key=lambda p: p[1])
        return (True, f"{cls}: '{driver}' elevated {run} consecutive polls (>= {self.min_polls})")
