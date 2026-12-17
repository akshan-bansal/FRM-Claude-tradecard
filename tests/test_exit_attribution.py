"""Exit-reason attribution (signal-system plan, Phase 0.2): each exit names the leg that closed it.

Tagging is bookkeeping. The first test pins that it never changes the position track.
"""
from __future__ import annotations

import pandas as pd

from trading_live_claude.backtest import BacktestEngine
from trading_live_claude.signals.generator import EXIT_REASONS, SignalSet
from trading_live_claude.signals.profit_lock import ProfitLock
from trading_live_claude.strategies.base import Strategy, StrategyContext


def _frame(close: list[float], entry: list[int], exit_: list[int], atr: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.date_range("2022-01-01", periods=len(close), freq="B", tz="UTC"),
        "close": close, "entry": entry, "exit": exit_, "atr": atr,
    })


def _reasons(df: pd.DataFrame, **kw: object) -> list[str]:
    _, why = SignalSet(df).to_positions_with_reasons(**kw)  # type: ignore[arg-type]
    return [r for r in why.tolist() if r]


def test_tagging_never_changes_the_position_track() -> None:
    df = _frame([100, 100, 101, 103, 102, 99, 96, 95, 95], [1, 0, 0, 0, 0, 0, 0, 0, 0], [0] * 9)
    kw = {"atr_stop_mult": 2.0, "time_stop_bars": 20, "profit_lock": ProfitLock()}
    plain = SignalSet(df).to_positions(**kw)  # type: ignore[arg-type]
    tagged, _ = SignalSet(df).to_positions_with_reasons(**kw)  # type: ignore[arg-type]
    assert plain.tolist() == tagged.tolist()


def test_strategy_exit_is_tagged_strategy() -> None:
    df = _frame([10] * 6, [1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0])
    assert _reasons(df) == ["strategy"]


def test_atr_stop_is_tagged() -> None:
    df = _frame([100, 100, 94, 90, 90], [1, 0, 0, 0, 0], [0] * 5, atr=5.0)
    assert _reasons(df, atr_stop_mult=1.0) == ["atr_stop"]


def test_trailing_stop_is_tagged() -> None:
    df = _frame([100, 100, 110, 120, 112, 111], [1, 0, 0, 0, 0, 0], [0] * 6, atr=2.0)
    assert _reasons(df, trail_atr_mult=3.0) == ["trail_stop"]


def test_time_stop_is_tagged() -> None:
    df = _frame([100.0] * 8, [1] + [0] * 7, [0] * 8)
    assert _reasons(df, time_stop_bars=3) == ["time_stop"]


def test_strategy_wins_the_tag_when_it_fires_with_a_stop() -> None:
    # A stop and the strategy's own exit land on the same bar: the strategy would have closed it anyway.
    df = _frame([100, 100, 94, 90], [1, 0, 0, 0], [0, 1, 0, 0], atr=5.0)   # exit signal on bar 1 acts on bar 2
    assert _reasons(df, atr_stop_mult=1.0) == ["strategy"]


def test_every_tag_is_in_the_vocabulary() -> None:
    df = _frame([100, 100, 94, 90, 90, 100, 100, 94], [1, 0, 0, 0, 0, 1, 0, 0], [0] * 8, atr=5.0)
    assert set(_reasons(df, atr_stop_mult=1.0, time_stop_bars=2)) <= set(EXIT_REASONS)


class _Scripted(Strategy):
    """Emits the entry/exit columns it was given, so a backtest exercises the engine, not a strategy."""

    name = "scripted"
    stop_atr_mult = 1.0
    trail_atr_mult = None
    time_stop_bars = None

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def generate_signals(self, df: pd.DataFrame, ctx: StrategyContext) -> pd.DataFrame:
        return self._frame


def test_backtest_trades_carry_the_reason_and_attribution_sums() -> None:
    df = _frame([100, 100, 94, 90, 90, 100, 100, 100, 101], [1, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 1, 0], atr=5.0)
    res = BacktestEngine().run(_Scripted(df), df, "TEST")
    assert [t.exit_reason for t in res.trades] == ["atr_stop", "strategy"]
    att = res.exit_attribution()
    assert att["atr_stop"]["n"] == 1 and att["strategy"]["n"] == 1
    assert att["atr_stop"]["mean_pnl_pct"] < 0 < att["strategy"]["mean_pnl_pct"] + 1.0
    assert sum(a["n"] for a in att.values()) == len(res.trades)


def test_a_trade_the_data_ran_out_on_has_no_reason_and_is_not_counted() -> None:
    df = _frame([100, 100, 101, 102], [1, 0, 0, 0], [0] * 4)
    res = BacktestEngine().run(_Scripted(df), df, "TEST")
    assert res.exit_attribution() == {}
