"""Order-flow toxicity gate: stand down new entries, and paper quotes, while VPIN is extreme.

VPIN (``microstructure.vpin``) measures how one-sided recent volume has been. When it sits in its
own extreme tail, liquidity providers are being run over and fills are adversely selected: a new
position opened then pays for information someone else already has. This module turns that reading
into a gate, after the ``risk.spectral_var`` pattern:

* **Opt-in.** ``Router.vpin_gate`` is None by default and every existing router behaves as before.
  Sessions turn it on with ``vpin_max_cdf`` in ``trading.yaml`` (or ``--vpin-max-cdf``).
* **Entries only, reject only.** It never trims and never touches an exit: getting out of a
  position must not depend on the tape.
* **Reads, never fetches, in the order path.** :class:`TapeVpinFeed` keeps an incremental trade tape
  per covered symbol, refreshed off the order path by a daemon thread. The gate reads the cached
  reading, so a slow venue API cannot hold an order.
* **Coverage is explicit.** A symbol the feed does not cover (no public tape, e.g. a Questrade
  equity) passes with ``covered: False`` recorded. A covered symbol with no usable reading (fetch
  failing, too few buckets, reading older than ``max_age_s``) is rejected. That is the same
  fail-closed stance as the spectral gate: an opt-in safety gate that cannot see must not wave
  entries through.
* **Replayable.** Every number the decision used goes into ``GateDecision.observed["vpin"]``, and
  :func:`toxicity_reason` is the single function that turns those numbers and the thresholds into a
  verdict, shared with ``trading audit replay``.

The CDF, not the raw VPIN level, is what is thresholded. Raw levels depend on bucket size and the
classifier and are not comparable across symbols; the trailing percentile is (Easley, López de
Prado & O'Hara 2012 alert at CDF > 0.9).

The paper market maker uses the same verdict through :meth:`VpinGate.check` to withdraw both
quotes, and the CLI journals each withdrawal and restoration as ``QUOTES_WITHDRAWN`` /
``QUOTES_RESTORED`` ledger rows.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from ..logging_setup import get_logger
from ..microstructure.vpin import default_bucket_size, vpin_from_trades

log = get_logger(__name__)

Clock = Callable[[], datetime]
# (pair, since_ns) -> trades with columns time, price, volume[, side]
TapeFetch = Callable[[str, str], pd.DataFrame]

__all__ = [
    "TapeVpinFeed",
    "ToxicityCheck",
    "ToxicityReading",
    "VpinGate",
    "attach_vpin_gate",
    "toxicity_reason",
]


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ToxicityReading:
    """One symbol's latest VPIN, and when the tape behind it was last confirmed current."""

    vpin: float
    cdf: float
    n_buckets: int
    bucket_size: float
    method: str
    refreshed_at: datetime
    last_trade_at: datetime | None


@dataclass(frozen=True)
class ToxicityCheck:
    reason: str | None
    observed: dict[str, Any]


def toxicity_reason(symbol: str, observed: Mapping[str, Any], thresholds: Mapping[str, Any]) -> str | None:
    """The gate's verdict from what it observed. The one place the rule lives (live and replay)."""
    if not observed.get("covered"):
        return None
    if "error" in observed:
        return f"VPIN unavailable for {symbol}: {observed['error']}"
    n, need = int(observed.get("n_buckets", 0)), int(thresholds["min_buckets"])
    if n < need:
        return f"VPIN: {n} volume buckets for {symbol}, need {need}"
    age, max_age = float(observed["age_s"]), float(thresholds["max_age_s"])
    if age > max_age:
        return f"VPIN for {symbol} is {age:,.0f}s old (max {max_age:,.0f}s)"
    cdf, cap = float(observed["cdf"]), float(thresholds["max_cdf"])
    if not math.isfinite(cdf):
        return f"VPIN CDF undefined for {symbol}"
    if cdf >= cap:
        return (f"order flow toxic on {symbol}: VPIN {float(observed['vpin']):.3f} at its "
                f"{cdf:.0%} percentile >= {cap:.0%}")
    return None


class VpinGate:
    """``check(symbol)`` → reject reason or None, with everything it read."""

    def __init__(self, reading_for: Callable[[str], ToxicityReading | None], *, max_cdf: float = 0.9,
                 max_age_s: float = 900.0, min_buckets: int = 70, clock: Clock = _now,
                 feed_params: Mapping[str, Any] | None = None) -> None:
        if not 0.0 < max_cdf <= 1.0:
            raise ValueError("max_cdf must be in (0, 1]")
        self.reading_for = reading_for
        # How the readings are made (venue, tape span, bucket sizing). Not compared against, but it
        # shapes every number that is, so it belongs in the version of the check.
        self.feed_params = dict(feed_params or {})
        self.max_cdf = max_cdf
        self.max_age_s = max_age_s
        self.min_buckets = min_buckets
        self.clock = clock

    def thresholds(self) -> dict[str, Any]:
        return {"max_cdf": self.max_cdf, "max_age_s": self.max_age_s, "min_buckets": self.min_buckets,
                "feed": self.feed_params}

    def check(self, symbol: str) -> ToxicityCheck:
        observed: dict[str, Any]
        try:
            r = self.reading_for(symbol)
        except Exception as e:                      # a broken covered feed must not pass entries
            observed = {"covered": True, "error": str(e) or type(e).__name__}
        else:
            if r is None:
                observed = {"covered": False}
            else:
                observed = {
                    "covered": True, "vpin": r.vpin, "cdf": r.cdf, "n_buckets": r.n_buckets,
                    "bucket_size": r.bucket_size, "method": r.method,
                    "refreshed_at": r.refreshed_at.isoformat(),
                    "last_trade_at": r.last_trade_at.isoformat() if r.last_trade_at else None,
                    "age_s": max(0.0, (self.clock() - r.refreshed_at).total_seconds()),
                }
        return ToxicityCheck(toxicity_reason(symbol, observed, self.thresholds()), observed)


class TapeVpinFeed:
    """A rolling trade tape and VPIN reading per covered symbol.

    ``refresh()`` pulls only trades newer than the last one held, drops what has aged out of
    ``lookback_hours`` and recomputes VPIN. The bucket size is fixed from the first full tape
    (average daily volume / ``buckets_per_day``) so later readings stay comparable with the CDF
    history they are ranked against. ``reading_for`` never fetches.
    """

    def __init__(self, symbols: Iterable[str], fetch: TapeFetch, *,
                 pair_for: Callable[[str], str] = lambda s: s.replace("/", ""),
                 lookback_hours: float = 6.0, buckets_per_day: int = 500, window: int = 50,
                 dof: float | None = 3.0, cdf_lookback: int = 250, clock: Clock = _now) -> None:
        self.symbols = tuple(dict.fromkeys(symbols))
        self.fetch = fetch
        self.pair_for = pair_for
        self.lookback = timedelta(hours=lookback_hours)
        self.buckets_per_day = buckets_per_day
        self.window = window
        self.dof = dof
        self.cdf_lookback = cdf_lookback
        self.clock = clock
        self._tape: dict[str, pd.DataFrame] = {}
        self._bucket: dict[str, float] = {}
        self._reading: dict[str, ToxicityReading] = {}
        self._error: dict[str, str] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def covers(self, symbol: str) -> bool:
        return symbol in self.symbols

    def reading_for(self, symbol: str) -> ToxicityReading | None:
        if not self.covers(symbol):
            return None
        with self._lock:
            r = self._reading.get(symbol)
            err = self._error.get(symbol)
        if r is None:
            raise RuntimeError(err or "no reading yet")
        return r

    def refresh(self, symbols: Iterable[str] | None = None) -> None:
        for sym in symbols or self.symbols:
            try:
                self._refresh_one(sym)
            except Exception as e:
                log.warning("toxicity.refresh_failed", symbol=sym, error=str(e))
                with self._lock:
                    self._error[sym] = str(e) or type(e).__name__

    def _refresh_one(self, symbol: str) -> None:
        now = self.clock()
        old = self._tape.get(symbol)
        if old is None or old.empty:
            since = now - self.lookback
        else:
            since = pd.Timestamp(old["time"].iloc[-1]).to_pydatetime()
        new = self.fetch(self.pair_for(symbol), str(int(since.timestamp() * 1e9)))
        cols = [c for c in ("time", "price", "volume", "side") if c in new.columns]
        tape = new[cols] if old is None else pd.concat([old, new[cols]], ignore_index=True)
        tape = (tape.drop_duplicates().sort_values("time", kind="stable")
                .loc[lambda t: pd.to_datetime(t["time"], utc=True) >= pd.Timestamp(now - self.lookback)]
                .reset_index(drop=True))
        self._tape[symbol] = tape
        if tape.empty:
            raise RuntimeError("tape empty over the lookback")
        size = self._bucket.get(symbol)
        if size is None:
            span_d = max((pd.Timestamp(tape["time"].iloc[-1]) - pd.Timestamp(tape["time"].iloc[0]))
                         .total_seconds() / 86400.0, 1e-6)
            size = default_bucket_size(float(tape["volume"].sum()), span_d, self.buckets_per_day)
            self._bucket[symbol] = size
        method = "side" if "side" in tape.columns else "bvc"
        res = vpin_from_trades(tape, size, window=self.window, method=method,  # type: ignore[arg-type]
                               dof=self.dof, cdf_lookback=self.cdf_lookback)
        b = res.buckets
        last = b.dropna(subset=["vpin"])
        reading = ToxicityReading(
            vpin=float(last["vpin"].iloc[-1]) if len(last) else math.nan,
            cdf=float(b["vpin_cdf"].dropna().iloc[-1]) if b["vpin_cdf"].notna().any() else math.nan,
            n_buckets=len(b), bucket_size=size, method=method, refreshed_at=now,
            last_trade_at=pd.Timestamp(tape["time"].iloc[-1]).to_pydatetime(),
        )
        with self._lock:
            self._reading[symbol] = reading
            self._error.pop(symbol, None)

    def start(self, interval_s: float = 60.0) -> None:
        """Refresh every ``interval_s`` on a daemon thread (first refresh happens at once)."""
        if self._thread is not None:
            return

        def loop() -> None:
            while not self._stop.is_set():
                self.refresh()
                self._stop.wait(interval_s)

        self._thread = threading.Thread(target=loop, name="vpin-feed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


def kraken_tape_fetch(max_pages: int = 50) -> TapeFetch:
    """Kraken's public Trades endpoint (no key). Carries the aggressor side, so VPIN uses it."""
    from ..data.kraken_ohlc import kraken_trades_paginated

    def fetch(pair: str, since_ns: str) -> pd.DataFrame:
        return kraken_trades_paginated(pair, since_ns=since_ns, max_pages=max_pages)
    return fetch


def attach_vpin_gate(router: Any, venue: str, symbols: Iterable[str], *, max_cdf: float | None,
                     max_age_s: float = 900.0, lookback_hours: float = 6.0,
                     buckets_per_day: int = 500, window: int = 50, refresh_s: float = 60.0,
                     start: bool = True) -> VpinGate | None:
    """Turn the gate on for ``router`` when ``max_cdf`` is given; None (the default) leaves it off.

    Only venues with a public tape are covered (Kraken today). On any other venue the gate is still
    attached, so the plan and the ledger say it is on, but it covers no symbol and passes them all.
    """
    if max_cdf is None:
        return None
    def no_tape(_pair: str, _since_ns: str) -> pd.DataFrame:
        return pd.DataFrame(columns=["time", "price", "volume"])

    def same(symbol: str) -> str:
        return symbol

    covered: tuple[str, ...] = ()
    fetch: TapeFetch = no_tape
    pair_for: Callable[[str], str] = same
    if venue == "kraken":
        from ..brokers.kraken import to_kraken_pair
        covered, fetch, pair_for = tuple(symbols), kraken_tape_fetch(), to_kraken_pair
    feed = TapeVpinFeed(covered, fetch, pair_for=pair_for, lookback_hours=lookback_hours,
                        buckets_per_day=buckets_per_day, window=window)
    if start and covered:
        feed.start(refresh_s)
    gate = VpinGate(feed.reading_for, max_cdf=max_cdf, max_age_s=max_age_s,
                    min_buckets=window + 20,
                    feed_params={"venue": venue, "covered": sorted(covered),
                                 "lookback_hours": lookback_hours, "buckets_per_day": buckets_per_day,
                                 "window": window, "refresh_s": refresh_s})
    router.vpin_gate = gate
    return gate
