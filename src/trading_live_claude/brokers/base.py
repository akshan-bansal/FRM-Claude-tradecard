"""Broker protocol. Every adapter (Kraken, the IB transports, IBAccess) and PaperBroker implement this."""
from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from .models import Account, Candle, Order, OrderStatus, Position, Quote


class BrokerError(Exception):
    """Base broker error."""


class TokenExpired(BrokerError):
    """Refresh token rejected; re-auth required."""


class OrderRejected(BrokerError):
    """Broker rejected the order (validation, insufficient funds, halted, etc.)."""


class StaleQuote(BrokerError):
    """A quote is frozen, halted, delayed, priceless or too old to fill or mark against."""

    def __init__(self, symbol: str, reasons: tuple[str, ...]) -> None:
        super().__init__(f"stale quote {symbol}: {'; '.join(reasons)}")
        self.symbol = symbol
        self.reasons = reasons


@runtime_checkable
class Broker(Protocol):
    """Minimal broker surface for strategies/router."""

    name: str
    # Where orders actually go ("kraken", "ib", "ib_web", "paper", "global"). Every
    # concrete broker sets it; declared here so callers can rely on it (audit gap, 2026-09-18).
    venue: str

    def accounts(self) -> list[Account]: ...

    def positions(self, account_number: str) -> list[Position]: ...

    def quote(self, symbol: str) -> Quote: ...

    def quotes(self, symbols: list[str]) -> list[Quote]: ...

    def candles(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        interval: str = "OneDay",
    ) -> list[Candle]: ...

    def equity(self, account_number: str, currency: str = "CAD") -> float: ...

    def place_order(self, order: Order) -> Order: ...

    def cancel_order(self, account_number: str, order_id: int) -> None: ...

    def order_status(self, account_number: str, order_id: int) -> OrderStatus:
        """Where an order stands. A broker that cannot say answers ``unknown``, which the manager never treats as filled."""
        return OrderStatus(state="unknown")
