"""The ``marketable_limit`` order style (NEXT_SESSION.md section 14, built 2026-12-06, off unless configured).

An entry becomes an IOC limit at the decision price moved half of ``max_round_trip_cost_ratio`` the wrong way. Exits
stay market. The card signs that worst price as a tenth canonical field; a market order's bytes do not change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.test_paper_broker_journal import _order, _StaticFeed
from tests.test_router import _intent, _StubBroker
from trading_live_claude.audit.ledger import Ledger
from trading_live_claude.brokers.models import OrderAction, OrderType, TimeInForce
from trading_live_claude.brokers.paper import PaperBroker
from trading_live_claude.execution.approval import canonical_bytes
from trading_live_claude.execution.router import OrderIntent, Router

BOOK: dict[str, Any] = {"equity": 100_000.0, "existing_risk": 0.0, "open_positions": 0}


def _router(tmp_path: Path, broker: Any = None, *, style: str = "marketable_limit", ratio: float = 0.02,
            ledger: bool = False) -> Router:
    led = Ledger(tmp_path / "ledger", stream="t", mode="paper") if ledger else None
    router = Router.build_default(mode="paper", broker=broker or _StubBroker(), state_dir=tmp_path,
                                  max_round_trip_cost_ratio=ratio, ledger=led)
    if style != "market":
        router.set_order_styles({router.default_broker: style}, cap_ratio=0.5 * ratio)
    return router


def test_an_entry_becomes_an_ioc_limit_at_the_worst_acceptable_price(tmp_path: Path) -> None:
    broker = _StubBroker()
    router = _router(tmp_path, broker, ratio=0.02)          # cap = 1%
    out = router.submit(_intent(shares=10, entry=100.0, stop=96.0, risk=40.0), **BOOK)
    assert out is not None
    order = broker.placed[0]
    assert order.orderType == OrderType.LIMIT and order.timeInForce == TimeInForce.IOC
    assert order.limitPrice == 101.0


def test_a_sell_entry_caps_the_other_way_and_rounding_never_loosens_it(tmp_path: Path) -> None:
    router = _router(tmp_path, ratio=0.02)
    buy = OrderIntent(symbol="X", action=OrderAction.BUY, shares=1, entry=31.0549, stop=30.0, target=None,
                      strategy="t", risk_dollars=1.0, account_number="a")
    sell = OrderIntent(symbol="X", action=OrderAction.SELL, shares=1, entry=31.0549, stop=32.0, target=None,
                       strategy="t", risk_dollars=1.0, account_number="a")
    route = router.default_broker
    assert router._limit_for(buy, route, False) == 31.36          # 31.3654 floored to the cent
    assert router._limit_for(sell, route, False) == 30.75         # 30.7443 ceiled to the cent
    penny = OrderIntent(symbol="X", action=OrderAction.BUY, shares=1, entry=0.5, stop=0.4, target=None,
                        strategy="t", risk_dollars=1.0, account_number="a")
    assert router._limit_for(penny, route, False) == 0.505


def test_market_is_the_default_and_an_exit_stays_market(tmp_path: Path) -> None:
    broker = _StubBroker()
    out = _router(tmp_path, broker, style="market").submit(_intent(shares=10, risk=40.0), **BOOK)
    assert out is not None and broker.placed[0].orderType == OrderType.MARKET
    assert broker.placed[0].timeInForce == TimeInForce.DAY and broker.placed[0].limitPrice is None
    router = _router(tmp_path / "x", ratio=0.02)
    exit_intent = _intent(shares=10)
    assert router._limit_for(exit_intent, router.default_broker, True) is None


def test_the_style_needs_a_cost_ratio_and_a_known_name(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    with pytest.raises(ValueError, match="max_round_trip_cost_ratio"):
        router.set_order_styles({router.default_broker: "marketable_limit"}, cap_ratio=0.0)
    with pytest.raises(ValueError, match="unknown order style"):
        router.set_order_styles({router.default_broker: "passive_limit"}, cap_ratio=0.01)
    with pytest.raises(ValueError, match="does not hold"):
        router.set_order_styles({"kraken": "marketable_limit"}, cap_ratio=0.01)


def test_the_limit_is_set_once_and_recorded_for_replay(tmp_path: Path) -> None:
    router = _router(tmp_path, ratio=0.02, ledger=True)
    intent = _intent(shares=10, risk=40.0)
    first = router._gate(intent, **BOOK)
    assert first.observed["order_style"] == "marketable_limit" and first.observed["limit_price"] == 101.0
    router.limit_cap_ratio = 0.05                                       # the card path gates the same intent again
    assert router._gate(intent, **BOOK).observed["limit_price"] == 101.0


def test_the_card_signs_the_limit_and_a_market_orders_bytes_are_unchanged() -> None:
    kw: dict[str, Any] = dict(broker="ib", action="Buy", symbol="XIC.TO", shares=12, entry=31.05,
                              notional_usd=372.60, account="acct-1", intent_id="abc", nonce="nnn")
    assert canonical_bytes(**kw) == b"ib|Buy|XIC.TO|12|31.0500|372.60|acct-1|abc|nnn"
    capped = canonical_bytes(limit=31.36, **kw)
    assert capped == b"ib|Buy|XIC.TO|12|31.0500|372.60|acct-1|abc|nnn|31.3600"
    assert canonical_bytes(limit=31.37, **kw) != capped


def test_a_paper_limit_fills_inside_the_cap_and_misses_outside_it(tmp_path: Path) -> None:
    feed = _StaticFeed({"AAA": 100.0})
    paper = PaperBroker(feed, starting_equity=100_000.0, slippage_bps=0.0, journal_dir=tmp_path / "paper", fill_model="touch")
    ok = _order("AAA", OrderAction.BUY, 10)
    ok.orderType, ok.limitPrice, ok.timeInForce = OrderType.LIMIT, 101.0, TimeInForce.IOC
    assert paper.place_order(ok).totalQuantity == 10
    miss = _order("AAA", OrderAction.BUY, 10)
    miss.orderType, miss.limitPrice, miss.timeInForce = OrderType.LIMIT, 100.0, TimeInForce.IOC   # ask is 100.01
    assert paper.place_order(miss).totalQuantity == 0.0
    sell = _order("AAA", OrderAction.SELL, 10)
    sell.orderType, sell.limitPrice, sell.timeInForce = OrderType.LIMIT, 100.0, TimeInForce.IOC   # bid is 99.99
    assert paper.place_order(sell).totalQuantity == 0.0


def test_a_miss_is_recorded_as_unfilled_and_not_as_a_fill(tmp_path: Path) -> None:
    feed = _StaticFeed({"AAPL": 100.0})
    paper = PaperBroker(feed, starting_equity=100_000.0, slippage_bps=0.0, journal_dir=tmp_path / "paper", fill_model="touch")
    router = _router(tmp_path, paper, ratio=0.02, ledger=True)
    router.limit_cap_ratio = 0.0001                                     # a tight cap, so the touch is through it
    intent = _intent(shares=10, entry=99.0, stop=95.0, risk=40.0)       # decision 99.0, limit 99.00; ask 100.01
    assert router.submit(intent, **BOOK) is None
    assert paper.positions("PAPER-001") == [] or all(p.openQuantity == 0 for p in paper.positions("PAPER-001"))
    events = [r["event"] for r in router.ledger.rows()] if router.ledger else []
    assert "ORDER_UNFILLED" in events and "FILLED" not in events and "PARTIAL" not in events
    row = next(r for r in router.ledger.rows() if r["event"] == "ORDER_UNFILLED")      # type: ignore[union-attr]
    assert row["payload"]["limit_price"] == intent.limit_price


# ---------------------------------------------------------------- the wire, the session and the card


def test_ib_socket_sends_ioc_on_a_capped_limit_and_no_tif_on_a_market_order(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import SimpleNamespace

    from trading_live_claude.brokers.ib import IBBroker
    from trading_live_claude.brokers.models import Order

    sent: list[Any] = []

    class _Stock:
        def __init__(self, *a: Any) -> None:
            pass

    class _Ord:
        def __init__(self, **kw: Any) -> None:
            self.orderId, self.tif = 7, ""
            self.__dict__.update(kw)

    class _IB:
        def placeOrder(self, contract: Any, order: Any) -> Any:
            sent.append(order)
            return SimpleNamespace(order=order)

    monkeypatch.setitem(sys.modules, "ib_async", SimpleNamespace(Stock=_Stock, MarketOrder=_Ord, LimitOrder=_Ord))
    b = IBBroker(enable_live_orders=True)
    monkeypatch.setattr(b, "_require_ib", lambda: _IB())
    monkeypatch.setattr(b, "stock_details", lambda s: SimpleNamespace(price_magnifier=1))
    b.place_order(Order(symbol="AAPL", symbolId=0, action=OrderAction.BUY, orderType=OrderType.LIMIT,
                        limitPrice=101.0, timeInForce=TimeInForce.IOC, totalQuantity=10))
    b.place_order(Order(symbol="AAPL", symbolId=0, action=OrderAction.BUY, orderType=OrderType.MARKET, totalQuantity=10))
    assert sent[0].tif == "IOC" and sent[0].lmtPrice == 101.0 and sent[1].tif == ""


def test_kraken_sends_timeinforce_ioc_only_for_an_ioc_order(monkeypatch: pytest.MonkeyPatch) -> None:
    import trading_live_claude.brokers.kraken as kraken_mod
    from trading_live_claude.brokers.kraken import KrakenBroker
    from trading_live_claude.brokers.models import Order

    bodies: list[dict[str, Any]] = []
    monkeypatch.setattr(kraken_mod, "private_post",
                        lambda path, *, key, secret, data, client: bodies.append(dict(data)) or {"txid": []})
    with KrakenBroker(api_key="k", api_secret="s", enable_live_orders=True) as b:
        b.place_order(Order(symbol="BTC/USD", symbolId=0, action=OrderAction.BUY, orderType=OrderType.LIMIT,
                            limitPrice=50_000.0, timeInForce=TimeInForce.IOC, totalQuantity=0.01))
        b.place_order(Order(symbol="BTC/USD", symbolId=0, action=OrderAction.BUY, orderType=OrderType.MARKET,
                            totalQuantity=0.01))
    assert bodies[0]["timeinforce"] == "IOC" and "timeinforce" not in bodies[1]


def test_the_plan_reads_the_style_per_venue_and_it_reaches_paper_and_money_alike() -> None:
    from tests.test_session import _plan, _settings
    settings = _settings(order_style={"ib": "marketable_limit"}, max_round_trip_cost_ratio=0.02)
    assert _plan(settings, "ib", "paper").order_style == "marketable_limit"
    assert _plan(settings, "kraken", "paper").order_style == "market"
    assert _plan(settings, "ib", "paper").fingerprint() == _plan(settings, "ib", "live").fingerprint()
    assert _plan(settings, "ib", "paper").fingerprint() != _plan(_settings(), "ib", "paper").fingerprint()
    with pytest.raises(ValueError, match="marketable_limit"):
        _settings(order_style={"ib": "passive"})


def test_a_card_session_publishes_the_limit_it_will_send(tmp_path: Path) -> None:
    from trading_live_claude.execution.approval import (
        ApprovalRouter,
        CardRegistry,
        InMemoryApprovalStore,
    )
    router = _router(tmp_path, ratio=0.02)
    intent = _intent(shares=10, entry=100.0, risk=40.0)
    router._gate(intent, **BOOK)
    store = InMemoryApprovalStore(CardRegistry())
    prompt = store.publish(intent, mode="paper", broker="ib", ttl_seconds=30)
    assert prompt.canonical.split("|")[-1] == "101.0000" and len(prompt.canonical.split("|")) == 10
    plain = store.publish(_intent(shares=10), mode="paper", broker="ib", ttl_seconds=30)
    assert len(plain.canonical.split("|")) == 9
    assert ApprovalRouter is not None


def test_fill_quality_splits_by_style_and_counts_the_misses_beside_the_cost() -> None:
    from trading_live_claude.audit.queries import fill_quality

    def row(event: str, payload: dict[str, Any], iid: str) -> dict[str, Any]:
        return {"event": event, "payload": payload, "intent_id": iid, "stream": "ib", "mode": "paper", "ts": "t"}

    rows = [
        row("RISK_CHECK", {"entry": 100.0, "observed": {"order_style": "marketable_limit"}}, "a"),
        row("EXECUTION_REPORTED", {"side": "Buy", "quantity": 10, "price": 100.2}, "a"),
        row("RISK_CHECK", {"entry": 100.0, "observed": {"order_style": "marketable_limit"}}, "b"),
        row("ORDER_UNFILLED", {}, "b"),
        row("RISK_CHECK", {"entry": 100.0}, "c"),
        row("EXECUTION_REPORTED", {"side": "Buy", "quantity": 10, "price": 100.5}, "c"),
    ]
    got = {q["style"]: q for q in fill_quality(rows)}
    assert got["marketable_limit"]["fills"] == 1 and got["marketable_limit"]["unfilled"] == 1
    assert got["marketable_limit"]["slippage_bps"] == 20.0 and got["market"]["slippage_bps"] == 50.0
    assert got["market"]["unfilled"] == 0
