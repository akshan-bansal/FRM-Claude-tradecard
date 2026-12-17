"""The between-polls reader of the shadow market inputs, and where its readings are journaled."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_live_claude.brokers.base import BrokerError
from trading_live_claude.intel.history import append_snapshot, is_real_read
from trading_live_claude.intel.overlay import IntelSnapshot
from trading_live_claude.intel.routing import OverlayProvider
from trading_live_claude.monitor.market_inputs_feed import (
    MACRO_SYMBOLS,
    MarketInputsReader,
    append_market_inputs,
)


def _bars(n: int, seed: int, start: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"time": pd.date_range("2025-06-02", periods=n, freq="B", tz="UTC"), "close": close})


class _Market:
    """``recent`` like MarketData, from fixed bars; a symbol in ``fail`` raises with that message."""

    def __init__(self, symbols: list[str], fail: dict[str, str] | None = None, broker: Any = None) -> None:
        self.bars = {s: _bars(300, i, 20.0 if s.startswith("^") else 100.0) for i, s in enumerate(symbols)}
        self.fail, self.broker = fail or {}, broker
        self.calls: list[str] = []

    def recent(self, symbol: str, bars: int = 200, interval: str = "1d") -> pd.DataFrame:
        self.calls.append(symbol)
        if symbol in self.fail:
            if self.broker is not None:
                self.broker.connected = False
            raise BrokerError(self.fail[symbol])
        return self.bars[symbol].tail(bars).reset_index(drop=True)


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


WATCH = ["AAA", "BBB", "CCC", "DDD"]


def _reader(macro: Any, watch: Any = None, *, sink: Any = None, clock: Any = None, **kw: Any) -> MarketInputsReader:
    return MarketInputsReader(macro=macro, watchlist=watch or _Market(WATCH), symbols=WATCH, refresh_seconds=900.0,
                              sink=sink or (lambda _p: None), clock=clock or _Clock(), **kw)


def test_it_reads_after_the_first_poll_then_once_per_refresh() -> None:
    clock, rows = _Clock(), []
    r = _reader(_Market(list(MACRO_SYMBOLS)), sink=rows.append, clock=clock)
    r.maybe_refresh()
    r.maybe_refresh()                               # same poll window: no second read
    assert len(rows) == 1
    clock.t += 899.0
    r.maybe_refresh()
    assert len(rows) == 1
    clock.t += 1.0
    r.maybe_refresh()
    assert len(rows) == 2
    inputs = rows[0]["inputs"]
    assert set(inputs) == {"vix_term", "hyg_ief_z", "lqd_ief_z", "corr_lambda1"}
    assert all(v["value"] is not None for v in inputs.values())
    assert "read_errors" not in rows[0] and r.last is rows[1]


def test_without_an_ib_connection_the_ib_inputs_are_missing_with_the_reason() -> None:
    rows: list[dict[str, Any]] = []
    _reader(None, sink=rows.append, macro_unavailable="no IB login").maybe_refresh()
    inputs = rows[0]["inputs"]
    for name in ("vix_term", "hyg_ief_z", "lqd_ief_z"):
        assert inputs[name]["value"] is None and "no IB login" in inputs[name]["reason"]
    assert inputs["corr_lambda1"]["value"] is not None       # the watchlist is the session's own data
    assert set(rows[0]["read_errors"]) == set(MACRO_SYMBOLS)


def test_a_down_connection_skips_the_other_ib_symbols_instead_of_waiting_on_each() -> None:
    class _IB:
        connected = True

    ib = _IB()
    macro = _Market(list(MACRO_SYMBOLS), fail={"^VIX": "failed to connect"}, broker=ib)
    rows: list[dict[str, Any]] = []
    _reader(macro, sink=rows.append, macro_broker=ib).maybe_refresh()
    assert macro.calls == ["^VIX"]                              # one connect timeout, not five
    errors = rows[0]["read_errors"]
    assert errors["^VIX"] == "failed to connect"
    assert all(errors[s].startswith("skipped: the IB connection is down") for s in MACRO_SYMBOLS[1:])
    assert rows[0]["inputs"]["hyg_ief_z"]["value"] is None


def test_one_refused_symbol_does_not_skip_the_rest() -> None:
    class _IB:
        connected = True

    macro = _Market(list(MACRO_SYMBOLS), fail={"^VIX3M": "no market data permission for CBOE"})
    rows: list[dict[str, Any]] = []
    _reader(macro, sink=rows.append, macro_broker=_IB()).maybe_refresh()
    inputs = rows[0]["inputs"]
    assert macro.calls == list(MACRO_SYMBOLS)
    assert inputs["vix_term"]["value"] is None and "^VIX3M: no market data permission" in inputs["vix_term"]["reason"]
    assert inputs["hyg_ief_z"]["value"] is not None and inputs["lqd_ief_z"]["value"] is not None


def test_a_watchlist_read_that_fails_drops_that_name_and_says_so() -> None:
    rows: list[dict[str, Any]] = []
    watch = _Market(WATCH, fail={"BBB": "404"})
    _reader(_Market(list(MACRO_SYMBOLS)), watch, sink=rows.append).maybe_refresh()
    corr = rows[0]["inputs"]["corr_lambda1"]
    assert corr["detail"]["names"] == ["AAA", "CCC", "DDD"] and corr["detail"]["no_closes"] == ["BBB"]
    assert rows[0]["read_errors"] == {"BBB": "404"}


def test_a_failing_sink_or_read_never_raises_into_the_loop() -> None:
    def _boom(_p: dict[str, Any]) -> None:
        raise OSError("disk full")

    r = _reader(_Market(list(MACRO_SYMBOLS)), sink=_boom)
    r.maybe_refresh()
    assert r.last is not None

    class _Broken:
        def recent(self, *_a: Any, **_k: Any) -> pd.DataFrame:
            return pd.DataFrame({"time": ["not a date"], "close": [1.0]})

    _reader(_Market(list(MACRO_SYMBOLS)), _Broken()).maybe_refresh()        # logged, not raised


def test_close_disconnects_only_a_connection_the_reader_opened() -> None:
    class _IB:
        closed = 0

        def close(self) -> None:
            self.closed += 1

    mine, theirs = _IB(), _IB()
    _reader(None, macro_broker=mine, owns_macro_broker=True).close()
    _reader(None, macro_broker=theirs, owns_macro_broker=False).close()
    assert (mine.closed, theirs.closed) == (1, 0)


def test_with_no_overlay_the_readings_get_a_journal_of_their_own(tmp_path: Path) -> None:
    path = tmp_path / "state" / "market_inputs.jsonl"
    append_market_inputs({"as_of": "2026-12-10T00:00:00+00:00", "inputs": {}}, path)
    append_market_inputs({"as_of": "2026-12-10T00:15:00+00:00", "inputs": {}}, path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["market_inputs"]["as_of"] for r in rows] == ["2026-12-10T00:00:00+00:00", "2026-12-10T00:15:00+00:00"]
    assert all(set(r) == {"as_of", "market_inputs"} for r in rows)


def test_offered_inputs_ride_on_the_next_overlay_row_under_their_own_key(tmp_path: Path) -> None:
    journal = tmp_path / "state" / "intel_overlay.jsonl"
    snaps = iter([IntelSnapshot(strategic_risk=40.0), IntelSnapshot(strategic_risk=41.0)])
    prov = OverlayProvider(lambda: next(snaps), refresh_seconds=0.0, journal=True)
    payload = {"as_of": "2026-12-10T00:00:00+00:00", "inputs": {"vix_term": {"value": 0.9}}}
    prov.offer_market_inputs(payload)
    prov.refresh(force=True)
    prov.refresh(force=True)
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["market_inputs"] == payload
    assert "market_inputs" not in rows[0]["snapshot"]           # interpret and the overlay read it as before
    assert "market_inputs" not in rows[1]                       # taken once, by the next row only
    assert is_real_read(rows[0]) and is_real_read(rows[1])


def test_append_snapshot_without_inputs_writes_the_row_it_always_did(tmp_path: Path) -> None:
    path = tmp_path / "j.jsonl"
    append_snapshot(IntelSnapshot(strategic_risk=10.0), path=path)
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"as_of", "snapshot"}
