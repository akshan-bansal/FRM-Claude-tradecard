"""The disaster exit alert: shadow, review-for-exit only, never an order."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from trading_live_claude.audit.ledger import LEDGER_EVENTS, Ledger
from trading_live_claude.intel.disaster_watch import DisasterWatch
from trading_live_claude.intel.notification import format_risk_alert
from trading_live_claude.intel.overlay import IntelSnapshot
from trading_live_claude.monitor.live_loop import LiveMonitor

T0 = datetime(2026, 12, 7, 12, tzinfo=UTC)


def _snap(active: int, *, accel: float | None = None, degraded: bool = False) -> IntelSnapshot:
    return IntelSnapshot(natural_disasters_active=active, degraded=degraded,
                         event_acceleration={} if accel is None else {"disaster": accel})


def test_it_is_silent_below_the_bar_and_on_a_degraded_feed() -> None:
    w = DisasterWatch()
    assert w.check(_snap(4), {"ALL": 10}, now=T0) is None
    assert w.check(_snap(9, degraded=True), {"ALL": 10}, now=T0) is None
    assert w.check(None, {"ALL": 10}, now=T0) is None


def test_it_flags_only_long_positions_in_cat_exposed_names() -> None:
    a = DisasterWatch().check(_snap(6), {"ALL": 10, "aig": 5, "CB": -3, "XLE": 100, "RE": 0}, now=T0)
    assert a is not None
    assert a.flagged == (("ALL", 10.0), ("aig", 5.0))             # CB is short, XLE is not an insurer, RE is flat
    assert a.severity == "elevated"
    assert a.to_payload()["orders_placed"] == 0 and a.to_payload()["action"] == "review_for_exit"


def test_acceleration_is_the_second_severity() -> None:
    a = DisasterWatch().check(_snap(8, accel=3.0), {"ALL": 1}, now=T0)
    assert a is not None and a.severity == "accelerating" and a.accel == 3.0


def test_a_standing_disaster_alerts_once_then_on_escalation_a_new_name_or_the_cooldown() -> None:
    w = DisasterWatch(cooldown=timedelta(hours=6))
    assert w.check(_snap(6), {"ALL": 1}, now=T0) is not None
    assert w.check(_snap(6), {"ALL": 1}, now=T0 + timedelta(hours=1)) is None
    assert w.check(_snap(6, accel=3.0), {"ALL": 1}, now=T0 + timedelta(hours=2)) is not None     # escalated
    assert w.check(_snap(6, accel=3.0), {"ALL": 1}, now=T0 + timedelta(hours=3)) is None
    assert w.check(_snap(6, accel=3.0), {"ALL": 1, "CB": 2}, now=T0 + timedelta(hours=4)) is not None  # new name
    assert w.check(_snap(6, accel=3.0), {"ALL": 1, "CB": 2}, now=T0 + timedelta(hours=11)) is not None  # cooldown


def test_a_new_episode_alerts_again_after_the_disaster_clears() -> None:
    w = DisasterWatch()
    assert w.check(_snap(6), {"ALL": 1}, now=T0) is not None
    assert w.check(_snap(1), {"ALL": 1}, now=T0 + timedelta(hours=1)) is None
    assert w.check(_snap(6), {"ALL": 1}, now=T0 + timedelta(hours=2)) is not None


def test_the_message_never_suggests_a_purchase() -> None:
    title, body = format_risk_alert(kind="disaster", detail=DisasterWatch().check(
        _snap(7, accel=2.5), {"ALL": 12.0}, now=T0).to_payload())
    text = f"{title} {body}".lower()
    assert "ALL (12 held)" in body and "review for exit" in body and "exits only" in body
    for word in ("buy", "long ", "add ", "opportunity", "underpric"):
        assert word not in text
    _, empty = format_risk_alert(kind="disaster", detail=DisasterWatch().check(_snap(7), {}, now=T0).to_payload())
    assert "nothing is held" in empty.lower()


def test_risk_alert_is_a_ledger_event() -> None:
    assert "RISK_ALERT" in LEDGER_EVENTS


class _Broker:
    def __init__(self, held: dict[str, float]) -> None:
        self.held = held
        self.orders: list[object] = []

    def positions(self, account: str) -> list[object]:
        return [SimpleNamespace(symbol=s, openQuantity=q) for s, q in self.held.items()]

    def place_order(self, order: object) -> None:                # a watch must never reach this
        self.orders.append(order)


class _Router:
    def __init__(self) -> None:
        self.submitted: list[object] = []

    def submit(self, *a: object, **k: object) -> None:
        self.submitted.append((a, k))


def _monitor(snap: IntelSnapshot, held: dict[str, float], events: list, ledger: Ledger | None):
    m = LiveMonitor.__new__(LiveMonitor)             # only the attributes the hook reads
    m.disaster_watch = DisasterWatch()
    m.overlay_for = SimpleNamespace(last_snapshot=snap)
    m.broker, m.router = _Broker(held), _Router()
    m.account_number = "X"
    m.on_event = events.append
    m.ledger = ledger
    return m


def test_the_monitor_hook_logs_notifies_and_writes_a_ledger_row_but_places_nothing(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger", stream="test", session_id="s1")
    events: list = []
    m = _monitor(_snap(7), {"ALL": 10.0, "XLE": 5.0}, events, ledger)
    m._note_disaster()
    m._note_disaster()                                           # standing: the second poll is quiet
    assert [e.kind for e in events] == ["risk_alert"]
    assert events[0].detail["flagged"] == [{"symbol": "ALL", "quantity": 10.0}]
    (row,) = [r for r in ledger.rows() if r["event"] == "RISK_ALERT"]
    assert row["payload"]["orders_placed"] == 0
    assert m.broker.orders == [] and m.router.submitted == []
    assert ledger.verify()[0]


def test_a_broken_watch_never_stops_a_poll(tmp_path: Path) -> None:
    events: list = []
    m = _monitor(_snap(7), {"ALL": 1.0}, events, None)
    m.broker = SimpleNamespace(positions=lambda a: (_ for _ in ()).throw(RuntimeError("down")))
    m._note_disaster()                                           # must not raise
    assert events == []
    m.disaster_watch = None
    m._note_disaster()


def test_the_alert_emitter_sends_the_notification() -> None:
    from trading_live_claude.monitor.live_loop import MonitorEvent
    from trading_live_claude.monitor.session import alert_emitter
    sent: list[tuple[str, str]] = []
    emit = alert_emitter(SimpleNamespace(send=lambda t, b: sent.append((t, b))),    # type: ignore[arg-type]
                         SimpleNamespace(), label="PAPER", currency="CAD")           # type: ignore[arg-type]
    alert = DisasterWatch().check(_snap(7), {"ALL": 3.0}, now=T0)
    assert alert is not None
    emit(MonitorEvent(T0, "*", "risk_alert", 0.0, alert.to_payload()))
    (title, body), = sent
    assert title.startswith("PAPER RISK ALERT") and "ALL (3 held)" in body and "Prices in" not in body


def test_a_quiet_world_costs_no_broker_call(tmp_path: Path) -> None:
    calls: list[str] = []
    m = _monitor(_snap(1), {"ALL": 1.0}, [], None)
    m.broker = SimpleNamespace(positions=lambda a: calls.append(a) or [])
    for _ in range(50):
        m._note_disaster()
    assert calls == []                                           # below the bar: positions are never fetched
    m.overlay_for = SimpleNamespace(last_snapshot=_snap(7))
    m._note_disaster()
    assert calls == ["X"]                                        # over the bar: exactly one fetch
