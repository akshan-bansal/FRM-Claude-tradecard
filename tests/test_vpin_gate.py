"""VPIN toxicity gate: the rule, the Router wiring, the ledger record and its replay, the feed, and
the paper market maker's stand-down."""
from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.test_router import _intent, _StubBroker
from trading_live_claude.audit.ledger import LEDGER_EVENTS, Ledger
from trading_live_claude.audit.replay import replay
from trading_live_claude.audit.versioning import gate_thresholds
from trading_live_claude.brokers.models import OrderAction
from trading_live_claude.execution.router import Router
from trading_live_claude.microstructure.kraken_l2 import BookUpdate
from trading_live_claude.microstructure.live_market_maker import MMConfig, PaperMarketMaker
from trading_live_claude.microstructure.orderbook import synthetic_book
from trading_live_claude.risk.toxicity import (
    TapeVpinFeed,
    ToxicityCheck,
    ToxicityReading,
    VpinGate,
    attach_vpin_gate,
    toxicity_reason,
)

NOW = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
THR = {"max_cdf": 0.9, "max_age_s": 900.0, "min_buckets": 70}


def _reading(cdf: float, *, age_s: float = 30.0, n: int = 200) -> ToxicityReading:
    return ToxicityReading(vpin=0.4, cdf=cdf, n_buckets=n, bucket_size=10.0, method="side",
                           refreshed_at=NOW - timedelta(seconds=age_s), last_trade_at=NOW)


def _gate(reading: ToxicityReading | None | Exception) -> VpinGate:
    def reading_for(symbol: str) -> ToxicityReading | None:
        if isinstance(reading, Exception):
            raise reading
        return reading
    return VpinGate(reading_for, max_cdf=0.9, max_age_s=900.0, min_buckets=70, clock=lambda: NOW)


# --------------------------------------------------------------------------- the rule

def test_rule_passes_uncovered_and_calm_and_rejects_the_rest() -> None:
    assert toxicity_reason("X", {"covered": False}, THR) is None
    ok = {"covered": True, "vpin": 0.3, "cdf": 0.5, "n_buckets": 200, "age_s": 10.0}
    assert toxicity_reason("X", ok, THR) is None
    assert "toxic" in (toxicity_reason("X", ok | {"cdf": 0.95}, THR) or "")
    assert "old" in (toxicity_reason("X", ok | {"age_s": 5_000.0}, THR) or "")
    assert "buckets" in (toxicity_reason("X", ok | {"n_buckets": 10}, THR) or "")
    assert "unavailable" in (toxicity_reason("X", {"covered": True, "error": "boom"}, THR) or "")
    assert "undefined" in (toxicity_reason("X", ok | {"cdf": math.nan}, THR) or "")


def test_gate_check_records_what_it_read() -> None:
    c = _gate(_reading(0.95, age_s=42.0)).check("BTC/USD")
    assert c.reason and c.observed["covered"] and c.observed["age_s"] == pytest.approx(42.0)
    assert _gate(None).check("AAPL") == ToxicityCheck(None, {"covered": False})
    broken = _gate(RuntimeError("no reading yet")).check("BTC/USD")
    assert broken.reason and broken.observed == {"covered": True, "error": "no reading yet"}
    with pytest.raises(ValueError):
        VpinGate(lambda s: None, max_cdf=1.5)


# --------------------------------------------------------------------------- the Router

def test_router_rejects_a_toxic_entry_and_records_it(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "ledger", stream="tox", session_id="s1")
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path, ledger=led)
    router.vpin_gate = _gate(_reading(0.97))
    assert router.submit(_intent(shares=10), equity=100_000.0, existing_risk=0.0, open_positions=0) is None
    rejected = next(r for r in led.rows() if r["event"] == "RISK_REJECTED")
    p = rejected["payload"]
    assert any("toxic" in reason for reason in p["rejected_reasons"])
    assert p["observed"]["vpin"]["cdf"] == 0.97
    assert p["thresholds"]["vpin"]["max_cdf"] == 0.9
    assert [r["status"] for r in replay(led.rows())] == ["match"]


def test_calm_flow_passes_and_replays(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "ledger", stream="tox", session_id="s1")
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path, ledger=led)
    router.vpin_gate = _gate(_reading(0.4))
    router.submit(_intent(shares=10), equity=100_000.0, existing_risk=0.0, open_positions=0)
    check = next(r for r in led.rows() if r["event"] == "RISK_CHECK")
    assert check["payload"]["observed"]["vpin"]["covered"] is True
    assert [r["status"] for r in replay(led.rows())] == ["match"]


def test_a_tampered_reading_no_longer_replays(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "ledger", stream="tox", session_id="s1")
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path, ledger=led)
    router.vpin_gate = _gate(_reading(0.4))
    router.submit(_intent(shares=10), equity=100_000.0, existing_risk=0.0, open_positions=0)
    row = next(r for r in led.rows() if r["event"] == "RISK_CHECK")
    row["payload"]["observed"]["vpin"]["cdf"] = 0.99            # a reading the gate never saw
    assert replay([row])[0]["status"] == "differs"


def test_exits_and_uncovered_symbols_are_never_gated(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    router.vpin_gate = _gate(_reading(0.99))
    sell = _intent(shares=10)
    sell.action = OrderAction.SELL
    sell.stop = 104.0
    d = router._gate(sell, equity=100_000.0, existing_risk=0.0, open_positions=0)
    assert "vpin" not in d.observed and not any("toxic" in r for r in d.rejected_reasons)
    router.vpin_gate = _gate(None)
    d = router._gate(_intent(shares=10), equity=100_000.0, existing_risk=0.0, open_positions=0)
    assert d.accepted and d.observed["vpin"] == {"covered": False}


def test_off_by_default_and_versioned(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    assert router.vpin_gate is None and gate_thresholds(router)["vpin"] is None
    before = router.risk_check_version()
    router.vpin_gate = _gate(_reading(0.1))
    assert gate_thresholds(router)["vpin"]["max_cdf"] == 0.9
    assert router.risk_check_version() != before
    d = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)._gate(
        _intent(shares=10), equity=100_000.0, existing_risk=0.0, open_positions=0)
    assert "vpin" not in d.observed


def test_attach_only_when_configured(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    assert attach_vpin_gate(router, "kraken", ["BTC/USD"], max_cdf=None) is None
    gate = attach_vpin_gate(router, "questrade", ["AAPL"], max_cdf=0.9, start=False)
    assert gate is not None and router.vpin_gate is gate
    assert gate.thresholds()["feed"]["covered"] == []
    assert gate.check("AAPL").reason is None          # no public tape: covers nothing, passes
    kr = attach_vpin_gate(router, "kraken", ["BTC/USD"], max_cdf=0.9, start=False)
    assert kr is not None and kr.check("BTC/USD").reason   # covered, no reading yet: waits


# --------------------------------------------------------------------------- the feed

def _tape(start: datetime, n: int, seed: int, one_sided: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    side = np.full(n, "b") if one_sided else rng.choice(["b", "s"], n)
    return pd.DataFrame({"time": pd.date_range(start, periods=n, freq="s", tz="UTC"),
                         "price": 100 + np.cumsum(rng.normal(0, 0.01, n)),
                         "volume": rng.exponential(1.0, n), "side": side})


def test_feed_refreshes_incrementally_and_never_fetches_on_read() -> None:
    calls: list[tuple[str, str]] = []
    clock = {"now": NOW}
    first = _tape(NOW - timedelta(hours=2), 7_000, 1)

    def fetch(pair: str, since_ns: str) -> pd.DataFrame:
        calls.append((pair, since_ns))
        return first if len(calls) == 1 else _tape(NOW + timedelta(seconds=1), 3_000, 2, one_sided=True)

    feed = TapeVpinFeed(["BTC/USD"], fetch, pair_for=lambda s: s.replace("/", ""),
                        lookback_hours=6, buckets_per_day=2_000, window=20, clock=lambda: clock["now"])
    with pytest.raises(RuntimeError):
        feed.reading_for("BTC/USD")                 # covered, nothing fetched yet
    assert feed.reading_for("AAPL") is None and calls == []
    feed.refresh()
    r1 = feed.reading_for("BTC/USD")
    assert r1 is not None and r1.method == "side" and r1.n_buckets > 20
    clock["now"] = NOW + timedelta(hours=1)
    feed.refresh()
    r2 = feed.reading_for("BTC/USD")
    assert r2 is not None and r2.bucket_size == r1.bucket_size      # comparable across refreshes
    assert calls[0][0] == "BTCUSD" and int(calls[1][1]) > int(calls[0][1])   # only newer trades
    assert r2.vpin > r1.vpin                       # a one-sided burst lifts it


def test_feed_error_is_carried_to_the_gate() -> None:
    def fetch(_p: str, _s: str) -> pd.DataFrame:
        raise ConnectionError("kraken down")
    feed = TapeVpinFeed(["BTC/USD"], fetch, clock=lambda: NOW)
    feed.refresh()
    gate = VpinGate(feed.reading_for, clock=lambda: NOW)
    c = gate.check("BTC/USD")
    assert c.reason and "kraken down" in c.reason


# --------------------------------------------------------------------------- the market maker

def _update(mid: float) -> BookUpdate:
    return BookUpdate(symbol="BTC/USD", book=synthetic_book(mid, 1.0, 1.0, 1.0), microprice=mid,
                      imbalance=0.0, ofi=0.0, checksum_ok=True)


def test_market_maker_withdraws_quotes_while_toxic() -> None:
    state = {"toxic": False}
    transitions: list[bool] = []

    def toxicity() -> ToxicityCheck:
        return ToxicityCheck("order flow toxic" if state["toxic"] else None, {"covered": True})

    mm = PaperMarketMaker(cfg=MMConfig(fill_a=1e6), rng=np.random.default_rng(0),
                          toxicity=toxicity, on_toxicity=lambda w, _c: transitions.append(w))
    for _ in range(5):
        s = mm.on_book(_update(100.0))
    assert not s.withdrawn and mm.fills > 0
    fills = mm.fills
    state["toxic"] = True
    for _ in range(5):
        s = mm.on_book(_update(100.0))
    assert s.withdrawn and math.isnan(s.bid) and mm.fills == fills
    state["toxic"] = False
    s = mm.on_book(_update(100.0))
    assert not s.withdrawn
    assert transitions == [True, False]


def test_market_maker_unchanged_without_a_gate() -> None:
    a = PaperMarketMaker(rng=np.random.default_rng(3))
    b = PaperMarketMaker(rng=np.random.default_rng(3), toxicity=None)
    for m in (100.0, 100.2, 99.9, 100.1):
        sa, sb = a.on_book(_update(m)), b.on_book(_update(m))
        assert (sa.bid, sa.ask, sa.fills) == (sb.bid, sb.ask, sb.fills)


def test_the_new_events_are_in_the_vocabulary() -> None:
    assert {"QUOTES_WITHDRAWN", "QUOTES_RESTORED"} <= LEDGER_EVENTS
