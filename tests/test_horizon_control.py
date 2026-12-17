"""Long-horizon derivatives control (strategies/horizon_control.py): research only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.strategies.horizon_control import horizon_control


def _series(*legs: tuple[float, float, int], noise: float = 0.002, seed: int = 1) -> pd.Series:
    path = np.concatenate([np.linspace(a, b, n) for a, b, n in legs])
    return pd.Series(path * np.exp(np.random.default_rng(seed).normal(0, noise, len(path))))


def test_a_bar_never_sees_later_bars() -> None:
    close = _series((100, 160, 250), (160, 140, 60), (140, 175, 90), (175, 120, 200))
    full = horizon_control(close)
    for cut in (200, 330, 450):
        part = horizon_control(close.iloc[:cut])
        both = part["risk_scale"].notna()
        assert (part["risk_scale"][both] == full["risk_scale"].iloc[:cut][both]).all()


def test_a_long_downtrend_is_gated_off() -> None:
    out = horizon_control(_series((200, 100, 300)))
    assert out["gate"].iloc[-1] == 0 and out["risk_scale"].iloc[-1] == 0.0


def test_a_fast_pullback_inside_a_slow_uptrend_restrains_but_does_not_gate() -> None:
    out = horizon_control(_series((100, 200, 300), (200, 199, 10)))
    last = out.iloc[-1]
    assert last["gate"] == 1 and last["proj_20"] <= 0 and 0.0 < last["risk_scale"] < 1.0


def test_scale_is_bounded_and_nan_before_the_longest_window() -> None:
    out = horizon_control(_series((100, 160, 250), (160, 120, 100)))
    assert out["risk_scale"].iloc[:119].isna().all()
    assert out["risk_scale"].dropna().between(0, 1).all()


@pytest.mark.parametrize("bad", [(60,), (60, 20), (20, 20, 60)])
def test_horizons_must_be_distinct_and_ascending(bad: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        horizon_control(_series((100, 120, 200)), bad)


def test_a_non_positive_close_is_refused() -> None:
    with pytest.raises(ValueError):
        horizon_control(pd.Series([100.0, 0.0] * 100))
