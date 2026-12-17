"""Holdings rebalancer, trim-only first: cut a name that has drifted well past its own cap back to it.

The book's weights used to be decided once, at entry. The per-name cap is evaluated on a BUY, so a
name that drifts from 20% to 63% of the book (2026-09-23, VDY.TO) keeps its shares until a strategy
exit fires, and no gate is breached because none is asked. This module is the comparison that was
missing: every poll, each held name's weight at market against the Router's cap for that name.

It follows ``risk.hedge.rebalance_delta``: a no-trade band, as a fraction of the target. Inside
``cap * (1 + band)`` nothing trades, so a small drift never costs a commission; beyond it the name is
sold back to ``cap`` exactly, not to the edge of the band.

Trim-only on purpose. A trim lowers risk and cannot breach a cap; an add re-opens every sizing
question and belongs in the parallel allocator's slot and budget pass. Nothing here ever buys.

Pure: no broker, no Router. The caller supplies prices, the cap, and what must be left alone.
Three things stop a trim, each recorded with its reason rather than dropped:

  * the name is already exiting this poll (a strategy exit, stop or profit lock wins; never two sells),
  * the leg cannot clear the cost bar an entry must clear (``leg_cost_ratio`` against ``max_cost_ratio``),
  * it rounds to nothing under the venue's quantity rule.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Literal

from .quantity import WHOLE_UNITS, QuantityRule

Action = Literal["hold", "trim", "skip"]


@dataclass(frozen=True)
class HoldingDecision:
    symbol: str
    held_shares: float
    price: float
    held_weight: float             # position value / equity
    cap_weight: float
    band: float
    action: Action
    sell_shares: float = 0.0
    reason: str = ""               # why it was skipped; empty for hold and trim

    @property
    def over_band(self) -> bool:
        """True when the name was past the band, whatever came of it (a trim, or a skip with a reason)."""
        return self.action != "hold"


def plan_trims(
    held: Mapping[str, tuple[float, float]],
    *,
    equity: float,
    cap_for: Callable[[str], float],
    band: float = 0.20,
    exiting: Collection[str] = (),
    leg_cost_ratio: Callable[[str, float, float], float] | None = None,
    max_cost_ratio: float = 0.0,
    rule_for: Callable[[str], QuantityRule] | None = None,
    skip: Collection[str] = (),
) -> list[HoldingDecision]:
    """One decision per held name, in symbol order. ``held`` maps symbol to ``(shares, price)``.

    ``skip`` names are never considered (the hedge sleeve, which has its own target). A non-positive
    equity, price or cap yields ``hold``: with no basis to size against, nothing is sold.
    """
    out: list[HoldingDecision] = []
    band = max(float(band), 0.0)
    for symbol in sorted(held):
        if symbol in skip:
            continue
        qty, price = held[symbol]
        cap = float(cap_for(symbol))
        if qty <= 0 or price <= 0 or equity <= 0 or cap <= 0:
            out.append(HoldingDecision(symbol, qty, price, 0.0, max(cap, 0.0), band, "hold"))
            continue
        weight = qty * price / equity
        if weight <= cap * (1.0 + band):
            out.append(HoldingDecision(symbol, qty, price, weight, cap, band, "hold"))
            continue
        if symbol in exiting:
            out.append(HoldingDecision(symbol, qty, price, weight, cap, band, "skip",
                                       reason="already exiting this poll"))
            continue
        rule = rule_for(symbol) if rule_for is not None else WHOLE_UNITS
        sell = float(rule.floor((weight - cap) * equity / price, price))
        sell = min(sell, qty)
        if sell <= 0:
            out.append(HoldingDecision(symbol, qty, price, weight, cap, band, "skip",
                                       reason="excess rounds to zero under the quantity rule"))
            continue
        if max_cost_ratio > 0.0 and leg_cost_ratio is not None:
            ratio = float(leg_cost_ratio(symbol, sell, price))
            if ratio > max_cost_ratio:
                out.append(HoldingDecision(
                    symbol, qty, price, weight, cap, band, "skip",
                    reason=f"leg cost {ratio:.2%} of notional exceeds the {max_cost_ratio:.2%} an entry must clear"))
                continue
        out.append(HoldingDecision(symbol, qty, price, weight, cap, band, "trim", sell_shares=sell))
    return out
