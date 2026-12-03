"""Spread estimators (Roll, Corwin-Schultz), square-root impact, and CostModel.from_bars."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.backtest.costs import CostModel
from trading_live_claude.backtest.liquidity import (
    corwin_schultz_spread,
    roll_spread,
    sqrt_impact_bps,
)


def _days(spread: float, vol: float = 0.01, n_days: int = 250, ticks: int = 390,
          seed: int = 0, volume: float = 1e6) -> pd.DataFrame:
    """Daily bars built from an intraday tape that trades at bid or ask around a random-walk mid."""
    rng = np.random.default_rng(seed)
    rows = []
    m = 100.0
    for _ in range(n_days):
        mids = m * np.exp(np.cumsum(rng.normal(0, vol / np.sqrt(ticks), ticks)))
        m = float(mids[-1])
        px = mids * (1 + rng.choice([-1, 1], ticks) * spread / 2)
        rows.append((px[0], px.max(), px.min(), px[-1], volume))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])


@pytest.mark.parametrize(("spread", "lo", "hi"), [(0.01, 0.007, 0.013), (0.02, 0.015, 0.025)])
def test_corwin_schultz_recovers_the_spread(spread: float, lo: float, hi: float) -> None:
    est = corwin_schultz_spread(_days(spread), window=250).iloc[-1]
    assert lo < est < hi


def test_corwin_schultz_small_without_spread_and_no_lookahead() -> None:
    df = _days(0.0)
    assert corwin_schultz_spread(df, window=250).iloc[-1] < 0.005
    full = corwin_schultz_spread(df, window=21)
    part = corwin_schultz_spread(df.iloc[:100], window=21)
    pd.testing.assert_series_equal(full.iloc[:100], part)
    assert (full.dropna() >= 0).all()


def test_roll_on_bid_ask_bounce() -> None:
    rng = np.random.default_rng(1)
    n = 20_000
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    px = mid * (1 + rng.choice([-1, 1], n) * 0.004 / 2)
    est = roll_spread(pd.Series(px))
    assert est.spread == pytest.approx(0.004, rel=0.1)
    assert est.undefined_share == 0.0


def test_roll_reports_undefined_instead_of_zero() -> None:
    trending = pd.Series(100 * np.exp(np.cumsum(np.full(300, 0.001) + np.linspace(0, 0.002, 300))))
    trending = trending * (1 + 0.0001 * np.sin(np.arange(300) / 7))
    est = roll_spread(trending, window=30)
    assert math.isnan(est.spread)
    assert est.undefined_share > 0.5
    assert est.rolling.isna().sum() > 0


def test_sqrt_impact() -> None:
    one = sqrt_impact_bps(100_000, 10_000_000, 0.02)
    assert one == pytest.approx(10_000 * 0.02 * 0.1)
    assert sqrt_impact_bps(400_000, 10_000_000, 0.02) == pytest.approx(2 * one)
    assert math.isnan(sqrt_impact_bps(1, 0, 0.02))


def test_default_cost_models_unchanged() -> None:
    assert CostModel().impact_bps == 0.0
    assert CostModel.legacy(5.0).per_side_bps == 5.0
    assert CostModel.from_price(50.0, is_etf=True).impact_bps == 0.0


def test_from_bars_charges_thin_names_more() -> None:
    liquid = CostModel.from_bars(_days(0.001, volume=5e6), notional=100_000, is_etf=True)
    thin = CostModel.from_bars(_days(0.02, volume=2e3), notional=100_000, is_etf=True)
    floor = CostModel.from_price(100.0, is_etf=True)
    assert liquid.half_spread_bps >= floor.half_spread_bps * 0.5
    assert thin.half_spread_bps > liquid.half_spread_bps
    assert thin.impact_bps > liquid.impact_bps > 0
    assert thin.per_side_bps == pytest.approx(
        thin.commission_bps + thin.slippage_bps + thin.half_spread_bps + thin.impact_bps)
    assert thin.notional_per_trade == 100_000
