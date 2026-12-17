"""Opt-in diversification in the parallel allocator: when slots are scarce, prefer the name that adds a
new direction to the book. Default off, and a no-op unless the slots actually bind."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.risk.entry_allocation import (
    Allocation,
    EntryCandidate,
    allocate_entries,
    corr_key,
    crowding_matrix,
)


def _c(sym: str, conv: float, *, new: bool = True) -> EntryCandidate:
    return EntryCandidate(sym, 100.0, 10.0, conv, new_position=new)


CORR = {corr_key("H", "A"): 0.95, corr_key("H", "B"): 0.1, corr_key("H", "C"): 0.1,
        corr_key("A", "B"): 0.1, corr_key("A", "C"): 0.1, corr_key("B", "C"): 0.1}


def _routed(allocs: list[Allocation]) -> set[str]:
    return {a.symbol for a in allocs if a.routed}


def test_default_ranking_is_unchanged_by_the_new_arguments() -> None:
    cands = [_c("A", 0.9), _c("B", 0.8), _c("C", 0.7)]
    plain = allocate_entries(cands, slots=2, budget=math.inf)
    assert allocate_entries(cands, slots=2, budget=math.inf, corr=CORR, held=["H"]) == plain
    assert _routed(plain) == {"A", "B"}


def test_scarce_slots_go_to_the_name_that_adds_a_new_direction() -> None:
    cands = [_c("A", 0.9), _c("B", 0.8), _c("C", 0.7)]
    out = allocate_entries(cands, slots=2, budget=math.inf, corr=CORR, held=["H"], diversification=1.0)
    assert _routed(out) == {"B", "C"}                     # A is 0.95 correlated with the held name
    a = next(x for x in out if x.symbol == "A")
    assert "no position slot" in a.dropped and a.rank_conviction == pytest.approx(0.9 * 0.05)


def test_it_does_nothing_when_every_new_name_has_a_slot() -> None:
    cands = [_c("A", 0.9), _c("B", 0.8), _c("C", 0.7)]
    kw = {"corr": CORR, "held": ["H"], "diversification": 1.0}
    assert allocate_entries(cands, slots=3, budget=math.inf, **kw) == allocate_entries(cands, slots=3, budget=math.inf)
    assert allocate_entries(cands, slots=None, budget=math.inf, **kw) == allocate_entries(
        cands, slots=None, budget=math.inf)


def test_a_pick_counts_against_the_next_one() -> None:
    # B and C are clones of each other: once B is picked, C is discounted, so the third slot goes elsewhere.
    corr = {**CORR, corr_key("B", "C"): 0.99, corr_key("H", "D"): 0.0, corr_key("A", "D"): 0.0,
            corr_key("B", "D"): 0.0, corr_key("C", "D"): 0.0}
    cands = [_c("A", 0.9), _c("B", 0.8), _c("C", 0.79), _c("D", 0.5)]
    out = allocate_entries(cands, slots=2, budget=math.inf, corr=corr, held=["H"], diversification=1.0)
    assert _routed(out) == {"B", "D"}


def test_negative_correlation_earns_no_bonus_and_the_weight_is_clamped() -> None:
    corr = {corr_key("H", "A"): -0.9, corr_key("H", "B"): 0.0}
    out = allocate_entries([_c("A", 0.5), _c("B", 0.6)], slots=1, budget=math.inf,
                           corr=corr, held=["H"], diversification=5.0)
    assert _routed(out) == {"B"}                          # A's -0.9 is floored at 0: no discount, no bonus
    assert all((a.rank_conviction or 0.0) >= 0.0 for a in out)


def test_names_without_a_correlation_are_not_discounted() -> None:
    out = allocate_entries([_c("A", 0.9), _c("B", 0.8)], slots=1, budget=math.inf,
                           corr={corr_key("H", "B"): 0.9}, held=["H"], diversification=1.0)
    assert _routed(out) == {"A"}                          # nothing known about A, so conviction decides


def test_adds_keep_their_place_and_take_no_slot() -> None:
    cands = [_c("A", 0.9), _c("B", 0.8), _c("ADD", 0.85, new=False)]
    out = allocate_entries(cands, slots=1, budget=math.inf, corr=CORR, held=["H"], diversification=1.0)
    assert _routed(out) == {"ADD", "B"}
    assert [a.symbol for a in out] == ["B", "ADD", "A"]      # new names reordered into the new-name places


def _series(seed: int, n: int = 90, common: np.ndarray | None = None, load: float = 0.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.01, n) + (load * common if common is not None else 0.0)
    return pd.Series(x, index=pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC"))


def test_crowding_matrix_finds_the_clones_and_keys_pairs_in_sorted_order() -> None:
    f = np.random.default_rng(99).normal(0.0, 0.01, 90)
    rets = {"ZZZ": _series(1, common=f, load=3.0), "AAA": _series(2, common=f, load=3.0), "MMM": _series(3)}
    m = crowding_matrix(rets)
    assert set(m) == {("AAA", "ZZZ"), ("MMM", "ZZZ"), ("AAA", "MMM")}
    assert m[("AAA", "ZZZ")] > 0.7 > abs(m[("AAA", "MMM")])


def test_crowding_matrix_is_empty_without_enough_history() -> None:
    assert crowding_matrix({"A": _series(1), "B": None}) == {}
    assert crowding_matrix({"A": _series(1, n=10), "B": _series(2, n=10)}) == {}
    assert crowding_matrix({"A": _series(1)}) == {}


# ---- live loop ------------------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402

from trading_live_claude.monitor.live_loop import LiveMonitor, MonitorEvent  # noqa: E402
from trading_live_claude.risk.sizing import PositionSizer  # noqa: E402
from trading_live_claude.strategies.base import Strategy, StrategyContext  # noqa: E402


def _closes(r: np.ndarray) -> list[float]:
    return list(10.0 * np.exp(np.cumsum(r)))


_F = np.random.default_rng(5).normal(0.0, 0.01, 200)
_RETS = {"HHH": _F, "AAA": _F + np.random.default_rng(6).normal(0.0, 0.001, 200),     # AAA is a clone of the held name
         "BBB": np.random.default_rng(7).normal(0.0, 0.01, 200), "CCC": np.random.default_rng(8).normal(0.0, 0.01, 200)}


class _Market:
    def recent(self, symbol: str, bars: int, interval: str = "1d") -> pd.DataFrame:
        c = _closes(_RETS[symbol][: bars + 2])
        return pd.DataFrame({"close": c, "high": [x * 1.01 for x in c], "low": [x * 0.99 for x in c]})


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

    def equity(self, account_number: str, currency: str = "CAD") -> float:
        return 100_000.0

    def positions(self, account_number: str) -> list[object]:
        return [_Held("HHH", 100.0, 10.0)]

    def quote(self, symbol: str) -> _Quote:
        return _Quote(mid=10.0, lastTradePrice=10.0)


class _Router:
    max_open_positions = 2          # one held, so one free slot for three signals
    max_gross_leverage = 1.0

    def __init__(self) -> None:
        self.symbols: list[str] = []

    def _position_cap_pct(self, symbol: str) -> float:
        return 0.5

    def submit(self, intent, *, open_positions: int, **kw):  # type: ignore[no-untyped-def]
        self.symbols.append(intent.symbol)
        return type("O", (), {"totalQuantity": intent.shares})()


class _Entry(Strategy):
    name = "always_entry"

    def required_history_bars(self) -> int:
        return 3

    def generate_signals(self, df: pd.DataFrame, ctx: StrategyContext) -> pd.DataFrame:
        out = df.copy()
        out["entry"], out["exit"], out["atr"] = 1, 0, 0.05
        return out


def _run(diversification: float) -> tuple[list[str], list[MonitorEvent]]:
    router, events = _Router(), []
    LiveMonitor(broker=_Broker(), market=_Market(), strategy=_Entry(),  # type: ignore[arg-type]
                sizer=PositionSizer(risk_pct=0.01), router=router,        # type: ignore[arg-type]
                account_number="X", symbols=["AAA", "BBB", "CCC"], on_event=events.append,
                risk_model="atr", heat_aggregation="sum", parallel_sizing=True,
                entry_diversification=diversification).step()
    return router.symbols, events


def test_live_loop_default_gives_the_one_slot_to_the_first_name_on_a_conviction_tie() -> None:
    routed, _ = _run(0.0)
    assert routed == ["AAA"]                       # the clone of the held name: ties go to the symbol order


def test_live_loop_diversification_gives_the_slot_to_a_name_that_is_not_the_held_names_clone() -> None:
    routed, events = _run(1.0)
    assert len(routed) == 1 and routed[0] in {"BBB", "CCC"}     # either independent name; which one is sample noise
    aaa = next(e for e in events if e.symbol == "AAA" and e.kind == "entry")
    assert "no position slot" in aaa.detail["allocation"]["dropped"]          # type: ignore[index]
    assert aaa.detail["allocation"]["rank_conviction"] < 0.1                  # type: ignore[index]
