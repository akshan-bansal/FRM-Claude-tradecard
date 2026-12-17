"""The working-order manager and ``passive_limit`` (NEXT_SESSION.md section 14, built 2026-12-06, off unless configured).

A passive entry rests at the decision price; the manager polls its status, crosses with an IOC at the card-signed
worst price after the rest, withdraws it under the kill switch, and cancels everything at stop. Paper only.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_paper_broker_journal import _StaticFeed
from tests.test_router import _intent
from trading_live_claude.audit.ledger import Ledger
from trading_live_claude.brokers.base import BrokerError
from trading_live_claude.brokers.paper import PaperBroker
from trading_live_claude.execution.router import Router
from trading_live_claude.execution.working_orders import WorkingOrders
from trading_live_claude.monitor.session import Session, SessionError

BOOK: dict[str, Any] = {"equity": 100_000.0, "existing_risk": 0.0, "open_positions": 0}


def _rig(tmp_path: Path, price: float = 100.0, *, polls: int = 3, manager: bool = True):
    feed = _StaticFeed({"AAPL": price})
    paper = PaperBroker(feed, starting_equity=100_000.0, slippage_bps=0.0, journal_dir=tmp_path / "paper",
                        fill_model="touch")
    led = Ledger(tmp_path / "ledger", stream="t", mode="paper")
    router = Router.build_default(mode="paper", broker=paper, state_dir=tmp_path, max_round_trip_cost_ratio=0.02,
                                  ledger=led)
    router.set_order_styles({router.default_broker: "passive_limit"}, cap_ratio=0.01)
    wo = WorkingOrders(router, rest_polls=polls, interval_seconds=0.01)
    if manager:
        router.working = wo
    return feed, paper, router, wo


def _events(router: Router) -> list[str]:
    return [r["event"] for r in router.ledger.rows()]          # type: ignore[union-attr]


def _held(paper: PaperBroker) -> float:
    return sum(p.openQuantity for p in paper.positions("PAPER-001"))


def _submit(router: Router):
    return router.submit(_intent(shares=10, entry=99.0, stop=95.0, risk=40.0), **BOOK)    # worst price 99.99


def test_a_passive_entry_rests_and_is_not_reported_filled(tmp_path: Path) -> None:
    _feed, paper, router, wo = _rig(tmp_path)
    placed = _submit(router)
    assert placed is not None and wo.open_ids() == [placed.id]
    assert paper.open_order_ids() == [placed.id] and _held(paper) == 0
    ev = _events(router)
    assert "ORDER_WORKING" in ev and "FILLED" not in ev
    working = next(r for r in router.ledger.rows() if r["event"] == "ORDER_WORKING")   # type: ignore[union-attr]
    assert working["payload"]["rest_price"] == 99.0 and working["payload"]["worst_price"] == 99.99


def test_it_fills_in_full_when_the_touch_trades_through_the_rest_price(tmp_path: Path) -> None:
    feed, paper, router, wo = _rig(tmp_path)
    assert _submit(router) is not None
    feed._prices["AAPL"] = 98.0
    wo.poll_once()
    assert _held(paper) == 10 and wo.open_ids() == []
    assert "FILLED" in _events(router)


def test_after_the_rest_it_crosses_inside_the_signed_worst_price(tmp_path: Path) -> None:
    feed, paper, router, wo = _rig(tmp_path, polls=3)
    assert _submit(router) is not None
    feed._prices["AAPL"] = 99.5                      # ask 99.51: above the rest (99.0), inside the worst (99.99)
    wo.poll_once()
    wo.poll_once()
    assert _held(paper) == 0 and len(wo.open_ids()) == 1          # still resting after two checks
    wo.poll_once()                                                 # third check: cancel, then cross
    assert _held(paper) == 10 and wo.open_ids() == []
    assert "CANCELLED" in _events(router) and "FILLED" in _events(router)


def test_a_crossing_that_would_pay_past_the_worst_price_is_dropped_and_logged(tmp_path: Path) -> None:
    _feed, paper, router, wo = _rig(tmp_path, price=100.0, polls=2)   # ask 100.01 is past 99.99
    assert _submit(router) is not None
    wo.poll_once()
    wo.poll_once()
    assert _held(paper) == 0 and wo.open_ids() == []
    ev = _events(router)
    assert "ORDER_UNFILLED" in ev and "FILLED" not in ev


def test_the_kill_switch_withdraws_a_resting_entry_and_it_never_crosses(tmp_path: Path) -> None:
    feed, paper, router, wo = _rig(tmp_path, polls=1)
    assert _submit(router) is not None
    router.kill_switch.trip("test")
    feed._prices["AAPL"] = 99.5                      # would have crossed
    wo.poll_once()
    assert _held(paper) == 0 and wo.open_ids() == [] and paper.open_order_ids() == []
    assert "CANCELLED" in _events(router) and "FILLED" not in _events(router)


def test_stop_cancels_everything(tmp_path: Path) -> None:
    _feed, paper, router, wo = _rig(tmp_path)
    assert _submit(router) is not None
    assert wo.stop_and_cancel_all() == []
    assert paper.open_order_ids() == [] and wo.open_ids() == []


def test_a_failed_cancel_is_a_survivor_logged_as_cancel_failed_and_refuses_a_clean_exit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _feed, paper, router, wo = _rig(tmp_path)
    placed = _submit(router)
    assert placed is not None

    def boom(account: str, order_id: int) -> None:
        raise BrokerError("gateway down")

    monkeypatch.setattr(paper, "cancel_order", boom)
    assert wo.stop_and_cancel_all() == [placed.id]
    assert "CANCEL_FAILED" in _events(router)
    assert not router.kill_switch.state().halted                    # the kill-sentinel is left as it was
    said: list[str] = []
    fake = SimpleNamespace(router=router, emit=said.append)
    assert Session._cancel_working(fake) == [placed.id]             # type: ignore[arg-type]
    assert said and "CANCEL_FAILED" in said[0]
    assert issubclass(SessionError, RuntimeError)


def test_the_timer_thread_settles_a_resting_order_on_its_own(tmp_path: Path) -> None:
    feed, paper, router, wo = _rig(tmp_path)
    assert _submit(router) is not None
    wo.start()
    feed._prices["AAPL"] = 98.0
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and wo.open_ids():
        time.sleep(0.02)
    assert wo.stop_and_cancel_all() == []
    assert _held(paper) == 10 and "FILLED" in _events(router)


def test_without_a_manager_passive_limit_is_the_ioc_at_the_same_worst_price(tmp_path: Path) -> None:
    _feed, paper, router, _wo = _rig(tmp_path, price=99.0, manager=False)    # ask 99.01, inside the worst price
    assert _submit(router) is not None
    assert _held(paper) == 10 and "ORDER_WORKING" not in _events(router)


def test_the_rest_price_is_never_past_the_signed_worst_price(tmp_path: Path) -> None:
    _feed, _paper, router, _wo = _rig(tmp_path)
    intent = _intent(shares=1, entry=31.0549, stop=30.0, risk=1.0)
    intent.limit_price = 31.36
    assert router._rest_price(intent) == 31.05                      # floored, so no looser than the decision


def test_settings_accept_the_style_and_the_new_knobs() -> None:
    from trading_live_claude.config.settings import Settings
    s = Settings(order_style={"ib": "passive_limit"}, passive_rest_polls=3, working_order_check_seconds=5.0)
    assert s.order_style == {"ib": "passive_limit"}
    with pytest.raises(ValueError):
        Settings(order_style={"ib": "sniper"})


# ---- the real brokers' status reads, against fakes (never against TWS or Kraken)


@pytest.mark.parametrize("ib_status, state", [("Filled", "filled"), ("Submitted", "working"),
                                              ("PreSubmitted", "working"), ("Cancelled", "cancelled"),
                                              ("Inactive", "cancelled"), ("Weird", "unknown")])
def test_ib_status_maps_the_socket_trade_states(monkeypatch: pytest.MonkeyPatch, ib_status: str, state: str) -> None:
    from trading_live_claude.brokers.ib import IBBroker
    trade = SimpleNamespace(order=SimpleNamespace(orderId=7),
                            orderStatus=SimpleNamespace(status=ib_status, filled=4, remaining=6, avgFillPrice=50.5))
    b = IBBroker(enable_live_orders=False)
    monkeypatch.setattr(b, "_require_ib", lambda: SimpleNamespace(trades=lambda: [trade]))
    got = b.order_status("A", 7)
    assert got.state == state and got.filled_qty == 4 and got.remaining_qty == 6 and got.avg_price == 50.5
    assert b.order_status("A", 8).state == "unknown"


@pytest.mark.parametrize("info, state", [({"status": "open", "vol": "1", "vol_exec": "0"}, "working"),
                                         ({"status": "closed", "vol": "1", "vol_exec": "1", "price": "10"}, "filled"),
                                         ({"status": "closed", "vol": "1", "vol_exec": "0"}, "cancelled"),
                                         ({"status": "canceled", "vol": "1", "vol_exec": "0"}, "cancelled"),
                                         ({"status": "???", "vol": "1", "vol_exec": "0"}, "unknown")])
def test_kraken_status_maps_query_orders(monkeypatch: pytest.MonkeyPatch, info: dict[str, str], state: str) -> None:
    import trading_live_claude.brokers.kraken as kraken_mod
    from trading_live_claude.brokers.kraken import KrakenBroker
    monkeypatch.setattr(kraken_mod, "private_post", lambda path, *, key, secret, data, client: {"TX1": info})
    with KrakenBroker(api_key="k", api_secret="s", enable_live_orders=False) as b:
        b._txids[3] = "TX1"
        assert b.order_status("A", 3).state == state
        assert b.order_status("A", 4).state == "unknown"           # not placed by this process
