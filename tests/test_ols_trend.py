"""OLS trend strategy and its sale cue (strategies/examples/ols_trend.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.strategies import STRATEGIES
from trading_live_claude.strategies.base import StrategyContext
from trading_live_claude.strategies.examples.ols_trend import OlsTrendExit, rolling_ols

CTX = StrategyContext(symbol="TEST")


def _frame(close: np.ndarray) -> pd.DataFrame:
    n = len(close)
    return pd.DataFrame({
        "time": pd.date_range("2022-01-01", periods=n, freq="B", tz="UTC"),
        "open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
        "volume": np.full(n, 500_000),
    })


def _up_then_down(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    path = np.concatenate([np.linspace(100, 160, 150), np.linspace(160, 110, 150)])
    return _frame(path * np.exp(rng.normal(0, 0.004, len(path))))


def test_registered() -> None:
    assert STRATEGIES["ols_trend"] is OlsTrendExit


def test_rolling_ols_matches_numpy_polyfit() -> None:
    y = pd.Series(np.log(100 + np.cumsum(np.random.default_rng(0).normal(0, 1, 120))))
    w = 30
    got = rolling_ols(y, w)
    t = 77
    window = y.iloc[t - w + 1:t + 1].to_numpy()
    slope, intercept = np.polyfit(np.arange(w), window, 1)
    resid = window - (intercept + slope * np.arange(w))
    sd = np.sqrt(resid @ resid / (w - 2))
    assert got["slope"].iloc[t] == pytest.approx(slope, rel=1e-9)
    assert got["fit"].iloc[t] == pytest.approx(intercept + slope * (w - 1), rel=1e-9)
    assert got["z"].iloc[t] == pytest.approx(resid[-1] / sd, rel=1e-9)
    assert got["slope_t"].iloc[t] == pytest.approx(slope / (sd / np.sqrt(((np.arange(w) - (w - 1) / 2) ** 2).sum())), rel=1e-9)
    assert got["slope"].iloc[:w - 1].isna().all()


def test_flat_window_is_nan_not_a_number() -> None:
    got = rolling_ols(pd.Series(np.full(50, 4.6)), 20)
    assert got["slope_t"].iloc[19:].isna().all() and got["z"].iloc[19:].isna().all()


def test_a_bar_never_sees_later_bars() -> None:
    """Regression guard for lookahead: signals on a truncated series equal the same rows of the full one."""
    df = _up_then_down()
    full = OlsTrendExit().generate_signals(df, CTX)
    for cut in (120, 200, 260):
        part = OlsTrendExit().generate_signals(df.iloc[:cut].reset_index(drop=True), CTX)
        cols = ["entry", "exit", "ols_slope_t", "ols_z"]
        pd.testing.assert_frame_equal(part[cols], full[cols].iloc[:cut].reset_index(drop=True), check_exact=False)


def test_uptrend_enters_and_reversal_cues_a_sale() -> None:
    out = OlsTrendExit().generate_signals(_up_then_down(), CTX)
    entries = np.flatnonzero(out["entry"].to_numpy())
    exits = np.flatnonzero(out["exit"].to_numpy())
    assert len(entries) >= 1 and entries[0] < 150
    peak_after = exits[exits > 150]
    assert len(peak_after) >= 1, "a falling market must cue a sale"
    assert out["entry"].isin([0, 1]).all() and out["exit"].isin([0, 1]).all()


def test_stretch_cue_can_be_turned_off() -> None:
    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, 400)))
    on = OlsTrendExit(z_stretch=1.5).generate_signals(_frame(close), CTX)["exit"].sum()
    off = OlsTrendExit(z_stretch=None).generate_signals(_frame(close), CTX)["exit"].sum()
    assert on >= off


def test_window_too_short_is_refused() -> None:
    with pytest.raises(ValueError):
        rolling_ols(pd.Series(np.arange(10.0)), 3)
