"""Shadow market inputs on the trading thread: read daily closes between polls, compute, journal. NO GATE READS THEM.

:class:`MarketInputsReader` is called by ``LiveMonitor.run_forever`` between polls, on the trading thread, like the
allocator refresh: the IB client is not thread-safe, so no broker call is made from the overlay's thread. At most
once per ``refresh_seconds`` (the overlay cadence) it reads daily closes for ``^VIX``, ``^VIX3M``, ``HYG``, ``LQD``
and ``IEF`` from IB and for the session's own symbols from the session's market data, computes the readings in
:mod:`trading_live_claude.intel.market_inputs`, and hands them to a sink:

* with the intel overlay on, :meth:`OverlayProvider.offer_market_inputs`: the next overlay journal row carries them
  under its own ``market_inputs`` key, with their own ``as_of``, never inside ``snapshot``;
* with it off, :func:`append_market_inputs`: a row of its own in ``state/market_inputs.jsonl``.

Bars come through a candle cache keyed by day, so each symbol is fetched once a day and later refreshes that day read
the cache. A read that fails is recorded with its reason, never filled. When the IB connection itself is down, the
remaining IB symbols are skipped for that refresh rather than each waiting out the connect timeout.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..intel.market_inputs import CORR_WINDOW, YEAR, MarketInput, compute_market_inputs
from ..logging_setup import get_logger

log = get_logger(__name__)

MACRO_SYMBOLS: tuple[str, ...] = ("^VIX", "^VIX3M", "HYG", "LQD", "IEF")
_SOURCES: Mapping[str, tuple[str, ...]] = {
    "vix_term": ("^VIX", "^VIX3M"), "hyg_ief_z": ("HYG", "IEF"), "lqd_ief_z": ("LQD", "IEF")}
BARS = YEAR + CORR_WINDOW + 28            # a year of z-scores and percentiles, plus the first window, plus gaps
JOURNAL_NAME = "market_inputs.jsonl"


def append_market_inputs(payload: Mapping[str, Any], path: str | Path) -> None:
    """One ``{"as_of", "market_inputs"}`` row, for a session with no overlay journal to ride on. Never raises."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        row = {"as_of": datetime.now(UTC).isoformat(), "market_inputs": dict(payload)}
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
    except Exception as e:                      # losing one row must not break a trading loop
        log.warning("market_inputs.journal_failed", error=str(e))


def latest_market_inputs(paths: Sequence[str | Path]) -> dict[str, Any] | None:
    """The newest ``market_inputs`` payload across journals (the overlay's and this module's), by its own ``as_of``.

    Each journal is read from its newest row back and stops at the first row that carries the key, so the
    cost is one file read per journal per call; a missing or unreadable file, or a torn line, is skipped.
    ``None`` when no session has recorded any.
    """
    best: dict[str, Any] | None = None
    for path in paths:
        try:
            lines = Path(path).read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in reversed(lines):
            if '"market_inputs"' not in line:
                continue
            try:
                payload = json.loads(line).get("market_inputs")
            except (ValueError, AttributeError):
                continue
            if isinstance(payload, dict) and isinstance(payload.get("inputs"), dict):
                if best is None or str(payload.get("as_of", "")) > str(best.get("as_of", "")):
                    best = payload
                break
    return best


def _closes(df: pd.DataFrame) -> pd.Series | None:
    if df is None or df.empty or "close" not in df.columns:
        return None
    return pd.Series(df["close"].to_numpy(dtype=float), index=pd.to_datetime(df["time"], utc=True).dt.tz_localize(None))


class MarketInputsReader:
    """Between-polls reader of the shadow inputs. ``maybe_refresh`` is the hook ``LiveMonitor`` calls."""

    def __init__(self, *, macro: Any | None, watchlist: Any, symbols: Sequence[str], refresh_seconds: float,
                 sink: Callable[[dict[str, Any]], None], macro_broker: Any = None, owns_macro_broker: bool = False,
                 macro_unavailable: str = "no IB connection", bars: int = BARS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._macro, self._watchlist, self._symbols = macro, watchlist, list(symbols)
        self._every, self._sink, self._bars, self._clock = float(refresh_seconds), sink, int(bars), clock
        self._macro_broker, self._owns = macro_broker, owns_macro_broker
        self._macro_unavailable = macro_unavailable
        self._at: float | None = None            # the first call after the first poll reads
        self.last: dict[str, Any] | None = None

    def maybe_refresh(self) -> None:
        now = self._clock()
        if self._at is not None and now - self._at < self._every:
            return
        self._at = now
        try:
            payload = self.read()
        except Exception as e:                  # a reader fault must never break the loop
            log.warning("market_inputs.refresh_failed", error=str(e))
            return
        self.last = payload
        try:
            self._sink(payload)
        except Exception as e:
            log.warning("market_inputs.sink_failed", error=str(e))
        log.info("market_inputs.refreshed",
                 values={k: v["value"] for k, v in payload["inputs"].items()},
                 read_errors=sorted(payload.get("read_errors", {})))

    def _macro_down(self) -> bool:
        return self._macro_broker is not None and getattr(self._macro_broker, "connected", True) is False

    def read(self) -> dict[str, Any]:
        """Read every series once, compute every input, and return the journal payload."""
        errors: dict[str, str] = {}
        macro: dict[str, pd.Series | None] = dict.fromkeys(MACRO_SYMBOLS)
        down = ""
        for sym in MACRO_SYMBOLS:
            if self._macro is None:
                errors[sym] = self._macro_unavailable
                continue
            if down:
                errors[sym] = f"skipped: the IB connection is down ({down})"
                continue
            try:
                macro[sym] = _closes(self._macro.recent(sym, bars=self._bars, interval="1d"))
            except Exception as e:
                errors[sym] = str(e) or type(e).__name__
                if self._macro_down():
                    down = errors[sym]
        watch: dict[str, pd.Series | None] = {}
        for sym in self._symbols:
            try:
                watch[sym] = _closes(self._watchlist.recent(sym, bars=self._bars, interval="1d"))
            except Exception as e:
                errors[sym] = str(e) or type(e).__name__
                watch[sym] = None
        inputs = compute_market_inputs(vix=macro["^VIX"], vix3m=macro["^VIX3M"], hyg=macro["HYG"],
                                       lqd=macro["LQD"], ief=macro["IEF"], watchlist=watch)
        for name, sources in _SOURCES.items():
            failed = [s for s in sources if s in errors]
            if failed:
                inputs[name] = MarketInput.unavailable(name, "; ".join(f"{s}: {errors[s]}" for s in failed))
        payload: dict[str, Any] = {"as_of": datetime.now(UTC).isoformat(),
                                   "inputs": {k: v.to_row() for k, v in inputs.items()}}
        if errors:
            payload["read_errors"] = errors
        return payload

    def close(self) -> None:
        """Disconnect the read-only IB connection this reader opened; a session's own feed is left alone."""
        if self._owns and self._macro_broker is not None and hasattr(self._macro_broker, "close"):
            try:
                self._macro_broker.close()
            except Exception as e:              # pragma: no cover — best-effort cleanup
                log.warning("market_inputs.close_failed", error=str(e))
