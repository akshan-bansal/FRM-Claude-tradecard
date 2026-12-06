"""The working-order manager: owns a resting ``passive_limit`` order from placement to its end.

A passive entry rests at the decision price. This manager polls its status on its own timer thread (faster than the
monitor's poll). After ``rest_polls`` status checks with the order still working it cancels the rest and crosses with
an IOC limit at the card-signed worst price, so a chase can never pay more than what the card showed. It also:

- cancels a resting entry the moment the kill switch is up, and never crosses while it is;
- records every outcome (``FILLED``/``PARTIAL``/``ORDER_UNFILLED``/``CANCELLED``/``CANCEL_FAILED``) through the Router;
- at session stop cancels everything and returns what survived, so the session can refuse a clean exit.

It places nothing the Router did not accept: the crossing re-uses the accepted intent and its signed limit.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..brokers.base import BrokerError
from ..logging_setup import get_logger

if TYPE_CHECKING:
    from ..brokers.models import Order
    from .router import OrderIntent, Router

log = get_logger(__name__)


@dataclass
class _Working:
    intent: OrderIntent
    route: str
    order: Order
    order_id: int
    requested_qty: float
    polls: int = 0
    unknown_polls: int = 0
    crossing: bool = False


@dataclass
class WorkingOrders:
    router: Router
    rest_polls: int = 3
    interval_seconds: float = 5.0
    _orders: dict[int, _Working] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)
    survivors: list[int] = field(default_factory=list)

    # ----- registry ------------------------------------------------------------

    def register(self, intent: OrderIntent, route: str, order: Order, requested_qty: float) -> None:
        oid = int(order.id or 0)
        with self._lock:
            self._orders[oid] = _Working(intent, route, order, oid, requested_qty)

    def open_ids(self) -> list[int]:
        with self._lock:
            return sorted(self._orders)

    # ----- one pass ------------------------------------------------------------

    def poll_once(self) -> None:
        """Check every working order once. The timer thread calls this; tests call it directly."""
        with self._lock:
            for w in list(self._orders.values()):
                try:
                    self._poll(w)
                except Exception as e:                  # one bad order must not stop the others
                    log.exception("working_orders.poll_failed", order_id=w.order_id, error=str(e))

    def _status(self, w: _Working) -> Any:
        broker = self.router.brokers[w.route]
        return broker.order_status(w.intent.account_number, w.order_id)

    def _poll(self, w: _Working) -> None:
        try:
            status = self._status(w)
        except (BrokerError, NotImplementedError, AttributeError) as e:
            log.error("working_orders.status_failed", order_id=w.order_id, error=str(e))
            w.unknown_polls += 1
            return
        if status.state == "filled":
            self._done_filled(w, status.filled_qty or w.requested_qty, status.avg_price)
            return
        if status.state == "cancelled":
            self._done_unfilled(w, status.filled_qty, status.avg_price, "cancelled at the broker")
            return
        if status.state == "unknown":
            w.unknown_polls += 1
            return
        w.polls += 1
        if self.router.kill_switch.state().halted:
            self._cancel(w, "kill switch is up: resting entry withdrawn")
            return
        if w.polls >= self.rest_polls:
            self._cross(w, status)

    # ----- outcomes ------------------------------------------------------------

    def _done_filled(self, w: _Working, qty: float, price: float | None) -> None:
        self.router.finalize_working(w.intent, w.route, w.order, qty=qty, requested=w.requested_qty, price=price)
        self._orders.pop(w.order_id, None)

    def _done_unfilled(self, w: _Working, filled: float, price: float | None, why: str) -> None:
        if filled > 0:
            self.router.finalize_working(w.intent, w.route, w.order, qty=filled, requested=w.requested_qty,
                                         price=price)
        else:
            self.router.record_unfilled(w.intent, w.route, w.order, why)
        self._orders.pop(w.order_id, None)

    def _cancel(self, w: _Working, reason: str) -> bool:
        """Cancel the resting order. On success settle whatever filled before the cancel landed."""
        ok = self.router.cancel(w.intent.account_number, w.order_id, reason=reason,
                                intent_id=w.intent.intent_id, broker=w.route)
        if not ok:
            return False
        try:
            status = self._status(w)
        except (BrokerError, NotImplementedError, AttributeError):
            status = None
        filled = float(status.filled_qty) if status is not None else 0.0
        self._done_unfilled(w, filled, status.avg_price if status is not None else None, reason)
        return True

    def _cross(self, w: _Working, status: Any) -> None:
        """After the rest: cancel, then take what is left with an IOC at the signed worst price."""
        try:
            final = self._status(w) if self.router.cancel(
                w.intent.account_number, w.order_id, reason="rest elapsed: crossing at the signed worst price",
                intent_id=w.intent.intent_id, broker=w.route) else None
        except (BrokerError, NotImplementedError, AttributeError):
            final = None
        if final is None:
            return                                  # the cancel failed: still working, retried next poll
        if final.state == "filled":                 # it filled while the cancel was in flight
            self._done_filled(w, final.filled_qty or w.requested_qty, final.avg_price)
            return
        got = float(final.filled_qty)
        remaining = max(w.requested_qty - got, 0.0)
        if got > 0:
            self.router.finalize_working(w.intent, w.route, w.order, qty=got, requested=w.requested_qty,
                                         price=final.avg_price)
        if remaining <= 0.0:
            self._orders.pop(w.order_id, None)
            return
        crossed = self.router.cross_working(w.intent, w.route, remaining)
        if crossed is None and got <= 0.0:
            self.router.record_unfilled(w.intent, w.route, w.order, "crossing IOC took nothing or was refused")
        self._orders.pop(w.order_id, None)

    # ----- timer thread --------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="working-orders", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.poll_once()

    def stop_and_cancel_all(self) -> list[int]:
        """Stop the timer, cancel every working order, return the ids that could not be cancelled.

        A survivor is logged as ``CANCEL_FAILED`` by the Router and kept here; the session then refuses a clean
        exit. The kill-sentinel is left alone (the user's decision).
        """
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=max(self.interval_seconds * 2, 5.0))
        survivors: list[int] = []
        with self._lock:
            for w in list(self._orders.values()):
                if not self._cancel(w, "session stopping"):
                    survivors.append(w.order_id)
        self.survivors = survivors
        return survivors
