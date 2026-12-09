"""Trim-only holdings rebalancer (risk.holdings, LiveMonitor._rebalance_holdings): opt-in, never buys."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from trading_live_claude.audit import Ledger
from trading_live_claude.monitor.live_loop import LiveMonitor, MonitorEvent
from trading_live_claude.risk.holdings import plan_trims
from trading_live_claude.risk.quantity import QuantityRule
from trading_live_claude.risk.sizing import PositionSizer
from trading_live_claude.strategies.base import Strategy, StrategyContext

CAP = 0.50


def _plan(held: dict[str, tuple[float, float]], **kw):  # type: ignore[no-untyped-def]
    return {d.symbol: d for d in plan_trims(held, equity=100_000.0, cap_for=lambda _s: CAP, **kw)}


# ---- the planner ----------------------------------------------------------------------------------

def test_inside_the_band_nothing_trades_even_over_the_cap() -> None:
    d = _plan({"AAA": (5900.0, 10.0)})["AAA"]               # 59% against a 50% cap, band 20% -> edge at 60%
    assert d.action == "hold" and not d.over_band


def test_past_the_band_it_is_cut_to_the_cap_not_to_the_edge_of_the_band() -> None:
    d = _plan({"AAA": (7000.0, 10.0)})["AAA"]               # 70% -> sell back to 50%
    assert d.action == "trim" and d.sell_shares == 2000 and d.held_weight == pytest.approx(0.70)


def test_exactly_at_the_edge_of_the_band_holds() -> None:
    assert _plan({"AAA": (6000.0, 10.0)})["AAA"].action == "hold"          # 60% == 50% * 1.2


def test_it_never_sells_more_than_is_held_and_never_buys() -> None:
    for held in ({"AAA": (7000.0, 10.0)}, {"AAA": (400.0, 10.0)}, {"AAA": (1.0, 10.0)}):
        d = plan_trims(held, equity=100_000.0, cap_for=lambda _s: CAP)[0]
        assert 0.0 <= d.sell_shares <= held["AAA"][0]


def test_a_name_that_is_exiting_this_poll_is_left_to_the_exit() -> None:
    d = _plan({"AAA": (7000.0, 10.0)}, exiting={"AAA"})["AAA"]
    assert d.action == "skip" and "exiting" in d.reason and d.sell_shares == 0


def test_a_leg_that_cannot_clear_the_cost_bar_an_entry_must_clear_is_skipped_with_the_reason() -> None:
    d = _plan({"AAA": (7000.0, 10.0)}, leg_cost_ratio=lambda _s, _n, _p: 0.02, max_cost_ratio=0.01)["AAA"]
    assert d.action == "skip" and "cost" in d.reason
    ok = _plan({"AAA": (7000.0, 10.0)}, leg_cost_ratio=lambda _s, _n, _p: 0.005, max_cost_ratio=0.01)["AAA"]
    assert ok.action == "trim"
    off = _plan({"AAA": (7000.0, 10.0)}, leg_cost_ratio=lambda _s, _n, _p: 0.5, max_cost_ratio=0.0)["AAA"]
    assert off.action == "trim"                              # a ratio of 0 means the bar is off, as for entries


def test_the_quantity_rule_floors_the_sale_and_a_zero_is_a_skip() -> None:
    rule = QuantityRule(step=0.5)
    d = _plan({"AAA": (7000.3, 10.0)}, rule_for=lambda _s: rule)["AAA"]
    assert d.action == "trim" and d.sell_shares % 0.5 == 0
    coarse = QuantityRule(step=5000)
    z = _plan({"AAA": (7000.0, 10.0)}, rule_for=lambda _s: coarse)["AAA"]
    assert z.action == "skip" and "rounds to zero" in z.reason


def test_the_hedge_sleeve_and_unpriced_names_are_never_touched() -> None:
    out = _plan({"UUP": (9000.0, 10.0), "ZZZ": (7000.0, 0.0)}, skip={"UUP"})
    assert "UUP" not in out and out["ZZZ"].action == "hold"


def test_each_name_is_judged_against_its_own_cap() -> None:
    out = {d.symbol: d for d in plan_trims({"AAA": (4000.0, 10.0), "BBB": (4000.0, 10.0)}, equity=100_000.0,
                                           cap_for=lambda s: 0.20 if s == "AAA" else 0.50)}
    assert out["AAA"].action == "trim" and out["BBB"].action == "hold"


# ---- the live loop --------------------------------------------------------------------------------

@dataclass
class _Quote:
    mid: float
    lastTradePrice: float


@dataclass
class _Held:
    symbol: str
    openQuantity: float
    currentPrice: float
    averageEntryPrice: float = 10.0


class _Broker:
    name = "fake"

    def __init__(self, book: dict[str, float]) -> None:
        self.book = book

    def equity(self, account_number: str, currency: str = "CAD") -> float:
        return 100_000.0

    def positions(self, account_number: str) -> list[object]:
        return [_Held(s, q, 10.0) for s, q in self.book.items() if q]

    def quote(self, symbol: str) -> _Quote:
        return _Quote(mid=10.0, lastTradePrice=10.0)


class _Market:
    def recent(self, symbol: str, bars: int, interval: str = "1d") -> pd.DataFrame:
        n = bars + 2
        return pd.DataFrame({"close": [10.0] * n, "high": [10.1] * n, "low": [9.9] * n})


class _Router:
    max_open_positions = 5
    max_gross_leverage = 1.0

    def __init__(self, *, accept: bool = True) -> None:
        self.calls: list[object] = []
        self.accept = accept

    def _position_cap_pct(self, symbol: str) -> float:
        return CAP

    def submit(self, intent, **kw):  # type: ignore[no-untyped-def]
        self.calls.append(intent)
        return type("O", (), {"totalQuantity": intent.shares})() if self.accept else None


class _Quiet(Strategy):
    name = "quiet"

    def __init__(self, exit_symbols: tuple[str, ...] = ()) -> None:
        self._exit = exit_symbols

    def required_history_bars(self) -> int:
        return 3

    def generate_signals(self, df: pd.DataFrame, ctx: StrategyContext) -> pd.DataFrame:
        out = df.copy()
        out["entry"], out["exit"], out["atr"] = 0, 0, 0.05
        return out


def _monitor(book: dict[str, float], router: _Router, events: list[MonitorEvent], **kw) -> LiveMonitor:  # type: ignore[no-untyped-def]
    return LiveMonitor(broker=_Broker(book), market=_Market(), strategy=_Quiet(),  # type: ignore[arg-type]
                       sizer=PositionSizer(risk_pct=0.01), router=router,           # type: ignore[arg-type]
                       account_number="X", symbols=["AAA", "BBB"], on_event=events.append,
                       risk_model="atr", heat_aggregation="sum", **kw)


def test_off_by_default_the_loop_never_trims() -> None:
    router = _Router()
    _monitor({"AAA": 7000.0, "BBB": 1000.0}, router, []).step()
    assert router.calls == []


def test_on_it_sells_the_oversized_name_back_to_its_cap_and_leaves_the_rest() -> None:
    router, events = _Router(), []
    _monitor({"AAA": 7000.0, "BBB": 1000.0}, router, events, holdings_rebalance=True).step()
    assert [(i.symbol, i.action.value, i.shares, i.strategy) for i in router.calls] == [
        ("AAA", "Sell", 2000, "holding_trim")]
    ev = next(e for e in events if e.detail.get("reason") == "holding_trim")
    assert ev.symbol == "AAA" and ev.kind == "exit"


def test_inside_the_band_the_loop_does_not_trade() -> None:
    router = _Router()
    _monitor({"AAA": 5900.0, "BBB": 1000.0}, router, [], holdings_rebalance=True).step()
    assert router.calls == []


def test_a_wider_band_holds_what_a_narrower_one_trims() -> None:
    narrow, wide = _Router(), _Router()
    _monitor({"AAA": 7000.0}, narrow, [], holdings_rebalance=True, holdings_band=0.2).step()
    _monitor({"AAA": 7000.0}, wide, [], holdings_rebalance=True, holdings_band=0.5).step()     # edge 75%
    assert len(narrow.calls) == 1 and wide.calls == []


def test_every_decision_past_the_band_is_in_the_ledger_and_a_hold_is_not(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "ledger", stream="hold", session_id="s1")
    router = _Router()
    _monitor({"AAA": 7000.0, "BBB": 1000.0}, router, [], holdings_rebalance=True, ledger=led).step()
    rows = [r for r in led.rows() if r["event"] == "HOLDING_REBALANCE"]
    assert len(rows) == 1                                                     # BBB is inside the band: no row
    p = rows[0]["payload"]
    assert (p["symbol"], p["decision"], p["sell_shares"], p["accepted"]) == ("AAA", "trim", 2000, True)
    assert p["held_weight"] == pytest.approx(0.70) and p["cap_weight"] == CAP and p["band"] == 0.20
    assert rows[0]["intent_id"] == router.calls[0].intent_id                 # joinable to the order


def test_a_router_refusal_is_recorded_not_hidden(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "ledger", stream="hold", session_id="s1")
    router, events = _Router(accept=False), []
    _monitor({"AAA": 7000.0}, router, events, holdings_rebalance=True, ledger=led).step()
    p = next(r for r in led.rows() if r["event"] == "HOLDING_REBALANCE")["payload"]
    assert p["accepted"] is False and "refused" in p["reason"]
    assert not any(e.detail.get("reason") == "holding_trim" for e in events)   # nothing announced as sold


def test_it_works_through_the_card_wrapper_that_holds_the_real_router() -> None:
    inner = _Router()
    wrapper = type("W", (), {"inner": inner, "submit": inner.submit})()
    LiveMonitor(broker=_Broker({"AAA": 7000.0}), market=_Market(), strategy=_Quiet(),     # type: ignore[arg-type]
                sizer=PositionSizer(risk_pct=0.01), router=wrapper,                         # type: ignore[arg-type]
                account_number="X", symbols=["AAA"], on_event=lambda _e: None,
                risk_model="atr", heat_aggregation="sum", holdings_rebalance=True).step()
    assert len(inner.calls) == 1


class _Exit(_Quiet):
    name = "exits"

    def generate_signals(self, df: pd.DataFrame, ctx: StrategyContext) -> pd.DataFrame:
        out = super().generate_signals(df, ctx)
        out["exit"] = 1
        return out


def test_a_name_whose_strategy_exit_fires_this_poll_is_not_trimmed_on_top_of_it() -> None:
    router = _Router()
    LiveMonitor(broker=_Broker({"AAA": 7000.0}), market=_Market(), strategy=_Exit(),       # type: ignore[arg-type]
                sizer=PositionSizer(risk_pct=0.01), router=router,                          # type: ignore[arg-type]
                account_number="X", symbols=["AAA"], on_event=lambda _e: None,
                risk_model="atr", heat_aggregation="sum", holdings_rebalance=True).step()
    assert [i.strategy for i in router.calls].count("holding_trim") == 0
    assert len(router.calls) == 1                                       # the exit alone
