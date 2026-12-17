"""IBBroker tests. Covers what can be exercised WITHOUT a running TWS/IB Gateway or
ib_async installed — the module-level contract, the live-order gate, and the IBContract
translation to ib_async shape when the library is (mock-)available.

Live-connection paths and market-data calls are deliberately NOT tested here — they need a
real TWS instance and IB market-data subscriptions; those go in an integration test suite.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from trading_live_claude.brokers.base import BrokerError, OrderRejected
from trading_live_claude.brokers.ib import (
    IBBroker,
    IBContract,
    _infer_stock_venue,
    _interval_to_ib_bar_size,
    _to_ib_contract,
)
from trading_live_claude.brokers.models import (
    Order,
    OrderAction,
    OrderType,
)


def _order(sym: str = "AAPL", qty: int = 10) -> Order:
    return Order(symbol=sym, symbolId=0, action=OrderAction.BUY,
                 orderType=OrderType.MARKET, totalQuantity=qty)


def test_place_order_refuses_loudly_by_default() -> None:
    """The go-live gate: never send unless enable_live_orders=True at construction."""
    b = IBBroker()
    with pytest.raises(OrderRejected, match="live orders disabled"):
        b.place_order(_order())


def test_cancel_order_is_gated_off_by_default() -> None:
    b = IBBroker()
    with pytest.raises(BrokerError, match="disabled"):
        b.cancel_order("DU12345", 1)


def test_place_algo_order_refuses_loudly_by_default() -> None:
    """Algo orders share the same gate as the plain order path — no VWAP unless enabled."""
    b = IBBroker()
    with pytest.raises(OrderRejected, match="live orders disabled"):
        b.place_algo_order(IBContract(symbol="AAPL"), "BUY", 100, algo="VWAP")


def test_missing_ib_async_raises_actionable_broker_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ib_async is not installed, first use gives an install hint — not an ImportError."""
    monkeypatch.setitem(sys.modules, "ib_async", None)
    b = IBBroker(enable_live_orders=True)
    with pytest.raises(BrokerError, match="requires 'ib_async'"):
        b.place_order(_order())


def test_interval_bar_size_mapping() -> None:
    assert _interval_to_ib_bar_size("OneDay") == "1 day"
    assert _interval_to_ib_bar_size("OneHour") == "1 hour"
    assert _interval_to_ib_bar_size("FiveMinutes") == "5 mins"
    # Unknown intervals default to daily rather than raising.
    assert _interval_to_ib_bar_size("garbage") == "1 day"


def test_contract_translation_selects_the_right_ib_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """_to_ib_contract routes each sec_type to its matching ib_async class."""
    # Fake ib_async module with sentinel classes so we can assert the SHAPE of the mapping
    # without needing the real library installed.
    fake = SimpleNamespace(
        Stock=lambda *a, **k: ("Stock", a, k),
        Future=lambda *a, **k: ("Future", a, k),
        ContFuture=lambda *a, **k: ("ContFuture", a, k),
        Option=lambda *a, **k: ("Option", a, k),
        Bond=lambda **k: ("Bond", k),
        Forex=lambda **k: ("Forex", k),
        Index=lambda *a, **k: ("Index", a, k),
        MutualFund=lambda *a, **k: ("MutualFund", a, k),
        Crypto=lambda *a, **k: ("Crypto", a, k),
        Contract=lambda **k: ("Contract", k),
    )
    monkeypatch.setitem(sys.modules, "ib_async", fake)

    stock = _to_ib_contract(IBContract(symbol="AAPL"))
    assert stock[0] == "Stock"

    # Front-month continuous future when no expiry given. Exchange default swaps SMART→GLOBEX
    # for futures because IB's SMART routing doesn't handle CME/GLOBEX/CBOT/NYMEX.
    cf = _to_ib_contract(IBContract(symbol="ES", sec_type="future"))
    assert cf[0] == "ContFuture"
    assert "GLOBEX" in cf[1]                            # positional arg 2 = exchange

    # Specific expiry → Future
    dated = _to_ib_contract(IBContract(symbol="ES", sec_type="future", expiry="20261231"))
    assert dated[0] == "Future"
    assert "GLOBEX" in dated[1]

    # Explicit exchange override — GLOBEX default is a fallback, not a hard-code
    cme = _to_ib_contract(IBContract(symbol="ES", sec_type="future", exchange="CME"))
    assert "CME" in cme[1]

    opt = _to_ib_contract(IBContract(symbol="SPY", sec_type="option",
                                       expiry="20261219", strike=500.0, right="C"))
    assert opt[0] == "Option"

    bond = _to_ib_contract(IBContract(symbol="US91282CJU63", sec_type="bond"))
    assert bond[0] == "Bond"

    fx = _to_ib_contract(IBContract(symbol="EURUSD", sec_type="forex"))
    assert fx[0] == "Forex"

    idx = _to_ib_contract(IBContract(symbol="SPX", sec_type="index"))
    assert idx[0] == "Index"

    fund = _to_ib_contract(IBContract(symbol="VFIAX", sec_type="fund"))
    assert fund[0] == "MutualFund"

    crypto = _to_ib_contract(IBContract(symbol="BTC", sec_type="crypto"))
    assert crypto[0] == "Crypto"


# ---- 2026-09-09: stock exchange + currency inference for socket path ------------------

def test_infer_stock_venue_us_default() -> None:
    """US-listed tickers with no suffix route SMART/USD (pre-2026-09-09 blanket default)."""
    assert _infer_stock_venue("AAPL") == ("AAPL", "SMART", "USD")
    assert _infer_stock_venue("SPY") == ("SPY", "SMART", "USD")


def test_infer_stock_venue_tsx_suffix() -> None:
    """.TO tickers route TSE/CAD; suffix stripped from bare symbol handed to Stock()."""
    assert _infer_stock_venue("XIC.TO") == ("XIC", "TSE", "CAD")
    assert _infer_stock_venue("VDY.TO") == ("VDY", "TSE", "CAD")
    assert _infer_stock_venue("SRU.UN.TO") == ("SRU.UN", "TSE", "CAD")


def test_infer_stock_venue_other_suffixes() -> None:
    """Symmetric routing for London / Sydney / TSX Venture."""
    assert _infer_stock_venue("VOD.L") == ("VOD", "LSE", "GBP")
    assert _infer_stock_venue("BHP.AX") == ("BHP", "ASX", "AUD")
    assert _infer_stock_venue("XYZ.V") == ("XYZ", "VENTURE", "CAD")


def test_infer_stock_venue_case_insensitive_on_suffix() -> None:
    """Symbols may arrive in mixed case; suffix match must not depend on case, and the
    stripped bare symbol preserves the input case (broker-side normalizes it anyway)."""
    assert _infer_stock_venue("xic.to")[1:] == ("TSE", "CAD")
    assert _infer_stock_venue("VDY.To")[1:] == ("TSE", "CAD")


def test_place_order_routes_canadian_ticker_to_tse_cad(monkeypatch: pytest.MonkeyPatch) -> None:
    """place_order must construct Stock() with TSE/CAD for a .TO ticker, not SMART/USD.
    Closes the audit-gap where XIC.TO submitted via socket silently mis-routed."""
    captured = {}

    class _FakeStock:
        def __init__(self, symbol, exchange, currency):
            captured['symbol'] = symbol
            captured['exchange'] = exchange
            captured['currency'] = currency

    class _FakeOrder:
        def __init__(self, **kwargs):
            self.orderId = 42
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _FakeTrade:
        def __init__(self, contract, order):
            self.order = order

    class _FakeIB:
        def placeOrder(self, contract, order):
            return _FakeTrade(contract, order)

    fake_module = SimpleNamespace(
        Stock=_FakeStock,
        MarketOrder=_FakeOrder,
        LimitOrder=_FakeOrder,
    )
    monkeypatch.setitem(sys.modules, "ib_async", fake_module)

    b = IBBroker(enable_live_orders=True)
    monkeypatch.setattr(b, "_require_ib", lambda: _FakeIB())
    b.place_order(_order(sym="XIC.TO"))
    assert captured == {"symbol": "XIC", "exchange": "TSE", "currency": "CAD"}


def test_place_order_still_defaults_us_ticker_to_smart_usd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backwards compat: unsuffixed tickers keep the SMART/USD routing."""
    captured = {}

    class _FakeStock:
        def __init__(self, symbol, exchange, currency):
            captured.update(symbol=symbol, exchange=exchange, currency=currency)

    class _FakeOrder:
        def __init__(self, **kwargs):
            self.orderId = 1
            for k, v in kwargs.items(): setattr(self, k, v)

    class _FakeIB:
        def placeOrder(self, contract, order):
            return SimpleNamespace(order=order)

    monkeypatch.setitem(sys.modules, "ib_async", SimpleNamespace(
        Stock=_FakeStock, MarketOrder=_FakeOrder, LimitOrder=_FakeOrder))
    b = IBBroker(enable_live_orders=True)
    monkeypatch.setattr(b, "_require_ib", lambda: _FakeIB())
    b.place_order(_order(sym="AAPL"))
    assert captured == {"symbol": "AAPL", "exchange": "SMART", "currency": "USD"}


def test_infer_stock_venue_asia() -> None:
    assert _infer_stock_venue("7203.T") == ("7203", "TSEJ", "JPY")
    assert _infer_stock_venue("0700.HK") == ("700", "SEHK", "HKD")


def test_quotes_and_candles_route_to_the_listing_venue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Quotes and candles used to hardcode SMART/USD even after place_order learned suffixes."""
    built: list[tuple[str, str, str]] = []

    class _FakeStock:
        def __init__(self, symbol, exchange, currency):
            built.append((symbol, exchange, currency))
            self.conId = 1

    class _FakeIB:
        def reqTickers(self, *contracts):
            return [SimpleNamespace(contract=c, bid=1.0, ask=1.1, last=1.05) for c in contracts]

        def reqHistoricalData(self, contract, **kw):
            return []

        def reqContractDetails(self, contract):
            return [SimpleNamespace(priceMagnifier=1, sizeIncrement=1.0)]

    monkeypatch.setitem(sys.modules, "ib_async", SimpleNamespace(Stock=_FakeStock))
    b = IBBroker()
    monkeypatch.setattr(b, "_require_ib", lambda: _FakeIB())
    from datetime import UTC, datetime, timedelta
    now = datetime.now(UTC)
    b.quotes(["XIC.TO", "0700.HK"])
    b.candles("7203.T", now - timedelta(days=5), now)
    # Each listing is built once for its (cached) contract details, then for the data request.
    assert list(dict.fromkeys(built)) == [("XIC", "TSE", "CAD"), ("700", "SEHK", "HKD"),
                                          ("7203", "TSEJ", "JPY")]


def test_a_caret_symbol_reads_cboe_index_bars_without_stock_details(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """``^VIX`` and ``^VIX3M`` are CBOE Index contracts: no Stock is built, no details fetched."""
    built: list[tuple[str, str, str]] = []
    requests: list[dict[str, object]] = []

    class _FakeIndex:
        def __init__(self, symbol, exchange, currency):
            built.append((symbol, exchange, currency))

    class _FakeStock:
        def __init__(self, *a):
            raise AssertionError("an index must not be built as a Stock")

    class _FakeIB:
        def reqHistoricalData(self, contract, **kw):
            requests.append(kw)
            from datetime import date
            return [SimpleNamespace(date=date(2026, 12, 8), open=15.0, high=16.0, low=14.5,
                                    close=15.5, volume=-1)]

        def reqContractDetails(self, contract):
            raise AssertionError("an index level has no stock details")

    monkeypatch.setitem(sys.modules, "ib_async",
                        SimpleNamespace(Stock=_FakeStock, Index=_FakeIndex))
    b = IBBroker()
    monkeypatch.setattr(b, "_require_ib", lambda: _FakeIB())
    from datetime import UTC, datetime, timedelta
    now = datetime.now(UTC)
    vix = b.candles("^VIX", now - timedelta(days=30), now)
    b.candles("^vix3m", now - timedelta(days=30), now)
    assert built == [("VIX", "CBOE", "USD"), ("VIX3M", "CBOE", "USD")]
    assert [c.close for c in vix] == [15.5]          # unscaled: an index has no magnifier
    assert [c.volume for c in vix] == [0]            # IB's -1 'no volume' is not a count
    assert requests[0]["whatToShow"] == "TRADES"


class _DetailsIB:
    """Fake IB returning per-symbol contract details, quotes and bars in IB's quoted units."""

    def __init__(self, details: dict[str, SimpleNamespace], px: float) -> None:
        self.details, self.px, self.detail_calls = details, px, 0

    def reqContractDetails(self, contract):
        self.detail_calls += 1
        d = self.details.get(contract.symbol)
        return [d] if d is not None else []

    def reqTickers(self, *contracts):
        return [SimpleNamespace(contract=c, bid=self.px - 1, ask=self.px + 1, last=self.px)
                for c in contracts]

    def reqHistoricalData(self, contract, **kw):
        from datetime import date
        return [SimpleNamespace(date=date(2026, 9, 21), open=self.px, high=self.px + 2,
                                low=self.px - 2, close=self.px, volume=10)]


def _stock_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Stock:
        def __init__(self, symbol, exchange, currency):
            self.symbol, self.exchange, self.currency, self.conId = symbol, exchange, currency, 1
    monkeypatch.setitem(sys.modules, "ib_async", SimpleNamespace(Stock=_Stock))


def test_pence_quoted_lse_prices_are_rescaled_to_pounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """BP. quotes in GBX (priceMagnifier 100): 450p must reach the book as GBP 4.50, not 450."""
    _stock_stub(monkeypatch)
    fake = _DetailsIB({"BP.": SimpleNamespace(priceMagnifier=100, sizeIncrement=1.0)}, px=450.0)
    b = IBBroker()
    monkeypatch.setattr(b, "_require_ib", lambda: fake)
    q = b.quote("BP..L")
    assert (q.bidPrice, q.askPrice, q.lastTradePrice) == pytest.approx((4.49, 4.51, 4.50))
    from datetime import UTC, datetime, timedelta
    now = datetime.now(UTC)
    bar = b.candles("BP..L", now - timedelta(days=5), now)[0]
    assert (bar.open, bar.high, bar.low, bar.close) == pytest.approx((4.50, 4.52, 4.48, 4.50))
    assert fake.detail_calls == 1                          # cached after the first lookup


def test_missing_contract_details_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """No details = unknown magnifier; a quote that might be 100x off must not be returned."""
    _stock_stub(monkeypatch)
    b = IBBroker()
    monkeypatch.setattr(b, "_require_ib", lambda: _DetailsIB({}, px=450.0))
    with pytest.raises(BrokerError, match="cannot scale"):
        b.quote("BP..L")


def test_board_lot_comes_from_the_size_increment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Probe 2026-09-21: 1306.T trades in 10s, 7203.T in 100s, 2800 HK in 500s, IOZ in 1s."""
    _stock_stub(monkeypatch)
    fake = _DetailsIB({"1306": SimpleNamespace(priceMagnifier=1, sizeIncrement=10.0),
                       "7203": SimpleNamespace(priceMagnifier=1, sizeIncrement=100.0),
                       "2800": SimpleNamespace(priceMagnifier=1, sizeIncrement=500.0),
                       "IOZ": SimpleNamespace(priceMagnifier=1, sizeIncrement=1.0),
                       "SPY": SimpleNamespace(priceMagnifier=1, sizeIncrement=0.0001)}, px=1.0)
    b = IBBroker()
    monkeypatch.setattr(b, "_require_ib", lambda: fake)
    assert b.stock_details("1306.T").board_lot == 10
    assert b.stock_details("7203.T").board_lot == 100
    assert b.stock_details("2800.HK").board_lot == 500
    assert b.stock_details("IOZ.AX").board_lot is None      # lot of 1 = no rounding needed
    assert b.stock_details("SPY").board_lot is None         # fractional shares


def test_live_login_is_refused_unless_explicitly_used_as_data_only() -> None:
    from trading_live_claude.brokers.ib import require_paper_or_data_only

    assert require_paper_or_data_only(["DU123", "DU456"], live_data_only=False) == "paper"
    with pytest.raises(BrokerError, match="LIVE account"):
        require_paper_or_data_only(["U123"], live_data_only=False)
    with pytest.raises(BrokerError, match="LIVE account"):
        require_paper_or_data_only(["DU123", "U123"], live_data_only=False)
    assert require_paper_or_data_only(["U123"], live_data_only=True) == "live-data-only"
    with pytest.raises(BrokerError, match="no accounts"):
        require_paper_or_data_only([], live_data_only=True)


def test_ib_broker_exports_from_package_namespace() -> None:
    """Registration check — IBBroker + its dataclasses must be importable from brokers/."""
    from trading_live_claude.brokers import (
        IBAssetClass,
        IBBroker as ExportedIB,
        IBContract as ExportedContract,
        L2Book,
        L2Level,
    )
    assert ExportedIB is IBBroker
    # IBAssetClass is a Literal so identity would fail — just check it's importable + non-empty.
    assert IBAssetClass is not None
    # Dataclasses have __dataclass_fields__.
    assert hasattr(ExportedContract, "__dataclass_fields__")
    assert hasattr(L2Book, "__dataclass_fields__")
    assert hasattr(L2Level, "__dataclass_fields__")


def test_close_is_a_no_op_when_never_connected() -> None:
    """close() must not fail on a broker that was constructed but never touched the network."""
    b = IBBroker()
    b.close()          # no exception
    with IBBroker() as b2:
        pass           # context-manager exit path also fine


# ---------------------------------------------------------------- ib_async (swapped 2026-12-06)

def test_an_algo_order_sends_tag_values_the_client_can_serialise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dicts in algoParams raised at placement: the client reads `param.tag` / `param.value`."""
    ib_async = pytest.importorskip("ib_async")
    from decimal import Decimal

    from ib_async._proto.orders import _fillTagValueMap

    sent: dict[str, object] = {}

    class _FakeIB:
        def placeOrder(self, contract, order):
            sent["order"] = order
            return SimpleNamespace(order=SimpleNamespace(orderId=7))

    b = IBBroker(enable_live_orders=True)
    monkeypatch.setattr(b, "_require_ib", lambda: _FakeIB())
    oid = b.place_algo_order(IBContract(symbol="AAPL"), "BUY", 100, algo="VWAP", limit_price=190.5,
                             algo_params={"startTime": "20261231-14:30:00 US/Eastern", "allowPastEndTime": False})
    order = sent["order"]
    assert oid == 7 and isinstance(order, ib_async.Order)
    assert order.totalQuantity == Decimal("100.0") and order.lmtPrice == Decimal("190.5")
    wire: dict[str, str] = {}
    _fillTagValueMap(order.algoParams, wire)
    assert wire == {"startTime": "20261231-14:30:00 US/Eastern", "allowPastEndTime": "False"}


def test_positions_convert_decimal_and_missing_quantities(monkeypatch: pytest.MonkeyPatch) -> None:
    """ib_async reports Decimal (or None); a float times a Decimal raised in positions()."""
    from decimal import Decimal

    rows = [SimpleNamespace(contract=SimpleNamespace(symbol="AAA", conId=1), position=Decimal("3"),
                            avgCost=Decimal("10.5")),
            SimpleNamespace(contract=SimpleNamespace(symbol="BBB", conId=2), position=Decimal("2"), avgCost=None)]
    b = IBBroker()
    monkeypatch.setattr(b, "_require_ib", lambda: SimpleNamespace(positions=lambda account: rows))
    got = {p.symbol: (p.openQuantity, p.averageEntryPrice, p.totalCost) for p in b.positions("DU1")}
    assert got == {"AAA": (3.0, 10.5, 31.5), "BBB": (2.0, 0.0, 0.0)}


def test_a_fund_contract_builds_with_keywords() -> None:
    """MutualFund takes keywords only; the positional call raised TypeError."""
    ib_async = pytest.importorskip("ib_async")
    c = _to_ib_contract(IBContract(symbol="RBF556", sec_type="fund", exchange="FUNDSERV", currency="CAD"))
    assert isinstance(c, ib_async.MutualFund)
    assert (c.symbol, c.exchange, c.currency) == ("RBF556", "FUNDSERV", "CAD")
