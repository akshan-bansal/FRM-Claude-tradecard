"""Cubic OLS features: derivatives to third order and the third integral (strategies/examples/ols_cubic.py)."""
from __future__ import annotations

from math import factorial

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.strategies import STRATEGIES
from trading_live_claude.strategies.base import StrategyContext
from trading_live_claude.strategies.examples.ols_cubic import OlsCubicTrend, rolling_cubic

CTX = StrategyContext(symbol="TEST")


def _frame(close: np.ndarray) -> pd.DataFrame:
    n = len(close)
    return pd.DataFrame({
        "time": pd.date_range("2022-01-01", periods=n, freq="B", tz="UTC"),
        "open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
        "volume": np.full(n, 500_000),
    })


def test_registered() -> None:
    assert STRATEGIES["ols_cubic"] is OlsCubicTrend


def test_an_exact_cubic_gives_its_derivatives_and_integrals() -> None:
    """y = p(u) is inside the model, so the fit is exact: derivatives are analytic and the integrals are quadrature."""
    w = 40
    a = (0.5, 0.01, -0.0004, 0.00002)
    t = np.arange(120)
    # one cubic in bars from the final bar of the window at t = 100
    u = t - 100
    y = pd.Series(a[0] + a[1] * u + a[2] * u ** 2 + a[3] * u ** 3)
    got = rolling_cubic(y, w).iloc[100]
    assert got["fit"] == pytest.approx(a[0], abs=1e-9)
    assert got["d1"] == pytest.approx(a[1], abs=1e-9)
    assert got["d2"] == pytest.approx(2 * a[2], abs=1e-9)
    assert got["d3"] == pytest.approx(6 * a[3], abs=1e-9)
    L = w - 1
    grid = np.linspace(-L, 0, 20001)
    p = a[0] + a[1] * grid + a[2] * grid ** 2 + a[3] * grid ** 3
    step = grid[1] - grid[0]

    def cum(f: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * step)])

    i1 = cum(p)
    i2 = cum(i1)
    i3 = cum(i2)
    for k, exact in ((1, i1[-1]), (2, i2[-1]), (3, i3[-1])):
        assert got[f"i{k}"] == pytest.approx(exact * factorial(k) / L ** k, rel=1e-6)


def test_a_constant_maps_to_itself_in_every_integral() -> None:
    got = rolling_cubic(pd.Series(np.full(60, 4.6)), 30).iloc[-1]
    assert got["i1"] == pytest.approx(4.6) and got["i2"] == pytest.approx(4.6) and got["i3"] == pytest.approx(4.6)
    assert abs(got["d1"]) < 1e-12 and abs(got["d3"]) < 1e-12


def test_a_bar_never_sees_later_bars() -> None:
    rng = np.random.default_rng(3)
    path = np.concatenate([np.linspace(100, 160, 150), np.linspace(160, 110, 150)])
    df = _frame(path * np.exp(rng.normal(0, 0.004, len(path))))
    full = OlsCubicTrend().generate_signals(df, CTX)
    cols = ["entry", "exit", "cubic_d1", "cubic_d3", "cubic_i3"]
    for cut in (120, 200, 260):
        part = OlsCubicTrend().generate_signals(df.iloc[:cut].reset_index(drop=True), CTX)
        pd.testing.assert_frame_equal(part[cols], full[cols].iloc[:cut].reset_index(drop=True), check_exact=False)


def test_a_decaying_uptrend_cues_a_sale_before_it_ends() -> None:
    rng = np.random.default_rng(3)
    path = np.concatenate([np.linspace(100, 160, 150), np.linspace(160, 110, 150)])
    out = OlsCubicTrend().generate_signals(_frame(path * np.exp(rng.normal(0, 0.004, len(path)))), CTX)
    assert out["entry"].sum() >= 1
    exits = np.flatnonzero(out["exit"].to_numpy())
    assert len(exits[exits > 100]) >= 1
    assert out["entry"].isin([0, 1]).all() and out["exit"].isin([0, 1]).all()


def test_window_too_short_is_refused() -> None:
    with pytest.raises(ValueError):
        rolling_cubic(pd.Series(np.arange(20.0)), 6)
