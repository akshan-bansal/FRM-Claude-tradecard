"""Parallel entry allocation: size every entry of one poll against the same book, jointly.

The live loop used to size and route entries one symbol at a time, in watchlist order. Each intent
was sized on the full equity, so the first names in the list took the leverage headroom and the
position slots, and later names were trimmed to scraps or rejected (2026-09-22: RSI.TO trimmed
from 1863 shares to 4 by the leverage cap, then rejected at the position cap, on every poll). The
position count handed to the Router was also the poll-start snapshot, so four entries in one poll
could open four positions against a cap of three.

This module decides the whole poll's entries at once, before any is routed:

1. **Slots.** New positions are ranked by conviction (then symbol, for a stable order) and only as
   many as the open-position cap has room for are kept. An add to a position already held takes
   no slot. Opt-in ``diversification`` (default 0, off): when the slots really are scarce, each pick
   is instead made greedily, discounting a candidate's conviction by its denoised correlation to
   the names already held or picked (``conviction * (1 - diversification * rho)``, ``rho`` floored
   at 0), so two names loading on the same market mode do not take both free slots.
2. **Per-symbol cap.** Each candidate is clipped to its own per-symbol notional headroom.
3. **Shared budget.** If the clipped candidates together exceed the gross-leverage headroom, every
   one is scaled by the same factor (pro rata), so no name is favoured by its place in the list.
4. **Rounding.** Shares are floored to the venue's quantity rule; a candidate that rounds to zero
   is dropped with a reason.

It never weakens a gate: the Router still gates and trims every intent this produces. The caps
are read from the Router so the two agree, and a Router without them leaves that step unbounded.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from .quantity import WHOLE_UNITS, QuantityRule


@dataclass(frozen=True)
class EntryCandidate:
    symbol: str
    shares: float                  # what the sizer proposed on its own
    price: float
    conviction: float              # ranking key for position slots
    cap_notional: float = math.inf  # per-symbol notional headroom (cap minus already held)
    new_position: bool = True      # False = add to a held position (takes no slot)
    qty_rule: QuantityRule = WHOLE_UNITS


@dataclass(frozen=True)
class Allocation:
    symbol: str
    shares: float
    proposed_shares: float
    scale: float                   # budget scale applied (1.0 = none)
    dropped: str = ""              # non-empty = not routed, and why
    rank_conviction: float | None = None   # conviction after the diversification discount; None = not applied

    @property
    def routed(self) -> bool:
        return not self.dropped and self.shares > 0


CorrMap = Mapping[tuple[str, str], float]


def corr_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def crowding_matrix(returns: Mapping[str, pd.Series | None], *, min_obs: int = 20) -> dict[tuple[str, str], float]:
    """Pairwise Marchenko-Pastur-denoised correlation of date-aligned returns, keyed by ``corr_key``.

    Names with too little history are left out (they get no discount); fewer than two usable names,
    or too few shared bars, gives an empty map. The filter falls back to the raw matrix whenever it
    has no basis (``risk_model.denoise_for_heat``).
    """
    from .risk_model import denoise_for_heat
    cols = {s: r.dropna() for s, r in returns.items() if r is not None and len(r.dropna()) >= min_obs}
    if len(cols) < 2:
        return {}
    frame = pd.DataFrame(cols).dropna()
    if len(frame) < min_obs:
        return {}
    rho = denoise_for_heat(frame.corr().to_numpy(), len(frame))
    names = list(frame.columns)
    return {corr_key(a, b): float(rho[i, j]) for i, a in enumerate(names) for j, b in enumerate(names) if i < j}


def _diversified_order(new: list[EntryCandidate], held: Sequence[str], corr: CorrMap,
                       weight: float) -> tuple[list[EntryCandidate], dict[str, float]]:
    """Greedy order of new-position candidates: best conviction after the discount for correlation
    to what is already held or picked. Returns the order and each pick's adjusted conviction."""
    chosen = list(held)
    left = list(new)
    order: list[EntryCandidate] = []
    adjusted: dict[str, float] = {}
    while left:
        def adj(c: EntryCandidate) -> float:
            rho = max((max(corr.get(corr_key(c.symbol, j), 0.0), 0.0) for j in chosen if j != c.symbol),
                      default=0.0)
            return c.conviction * (1.0 - weight * rho)
        best = min(left, key=lambda c: (-adj(c), c.symbol))
        adjusted[best.symbol] = adj(best)
        order.append(best)
        chosen.append(best.symbol)
        left.remove(best)
    return order, adjusted


def allocate_entries(
    candidates: list[EntryCandidate], *, slots: int | None, budget: float,
    corr: CorrMap | None = None, held: Sequence[str] = (), diversification: float = 0.0,
) -> list[Allocation]:
    """Allocate one poll's entries jointly. Returns one ``Allocation`` per candidate, in rank order.

    ``corr`` / ``held`` / ``diversification`` only matter when the slots bind (more new positions
    than free slots); otherwise every new position is kept and the order is the plain conviction one.
    """
    ranked = sorted(candidates, key=lambda c: (-c.conviction, c.symbol))
    n_new = sum(1 for c in ranked if c.new_position)
    rank_conv: dict[str, float] = {}
    if diversification > 0 and corr and slots is not None and n_new > max(slots, 0):
        order, rank_conv = _diversified_order([c for c in ranked if c.new_position], held, corr,
                                              min(max(diversification, 0.0), 1.0))
        it = iter(order)
        ranked = [next(it) if c.new_position else c for c in ranked]    # adds keep their places
    kept: list[EntryCandidate] = []
    out: dict[str, Allocation] = {}
    rank = 0
    for c in ranked:
        if c.new_position:
            rank += 1
            if slots is not None and rank > max(slots, 0):
                out[c.symbol] = Allocation(c.symbol, 0, c.shares, 0.0,
                                           dropped=f"no position slot: ranked {rank} of {n_new}, "
                                                   f"{max(slots, 0)} free",
                                           rank_conviction=rank_conv.get(c.symbol))
                continue
        kept.append(c)

    want = {c.symbol: max(0.0, min(c.shares * c.price, c.cap_notional)) for c in kept}
    total = sum(want.values())
    budget = max(budget, 0.0)
    scale = 1.0 if total <= budget or total <= 0 else budget / total
    for c in kept:
        shares = c.qty_rule.floor(want[c.symbol] * scale / c.price, c.price) if c.price > 0 else 0
        if shares <= 0:
            out[c.symbol] = Allocation(c.symbol, 0, c.shares, scale,
                                       dropped=f"rounds to 0 after allocation "
                                               f"(${want[c.symbol] * scale:,.0f} at ${c.price:,.2f})",
                                       rank_conviction=rank_conv.get(c.symbol))
        else:
            out[c.symbol] = Allocation(c.symbol, shares, c.shares, scale, rank_conviction=rank_conv.get(c.symbol))
    return [out[c.symbol] for c in ranked]
