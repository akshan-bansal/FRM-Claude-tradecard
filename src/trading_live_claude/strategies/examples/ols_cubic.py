from __future__ import annotations

from math import factorial

import numpy as np
import pandas as pd

from ...signals.indicators import atr
from ..base import Strategy, StrategyContext

FEATURES = ("fit", "d1", "d2", "d3", "i1", "i2", "i3")


def _operator(window: int) -> np.ndarray:
    """(window, 7) matrix: a window of log prices times it gives ``FEATURES`` of its cubic OLS fit.

    The fit is p(u) = a0 + a1 u + a2 u^2 + a3 u^3 in bars from the last bar (u = 0, the window spans
    -L..0, L = window - 1), so ``fit`` = a0 and the derivatives at the bar are d1 = a1, d2 = 2 a2,
    d3 = 6 a3 (log price per bar, per bar^2, per bar^3). ``i1..i3`` are the first, second and third
    repeated integrals of p from the window start to the bar, each scaled by k! / L^k: a constant
    maps to itself, so they read as weighted averages of the fit that lean harder on recent bars.
    Everything is linear in the prices, which is what lets the whole series be done in one product.
    """
    L = window - 1
    u = np.arange(-L, 1, dtype=float)
    coef = np.linalg.pinv(np.vander(u, 4, increasing=True))          # (4, window): prices -> a0..a3
    to_feature = np.zeros((4, len(FEATURES)))
    to_feature[0, 0] = 1.0
    to_feature[1, 1], to_feature[2, 2], to_feature[3, 3] = 1.0, 2.0, 6.0
    for k in (1, 2, 3):
        for j in range(4):
            # Cauchy repeated integral of u^j over [-L, 0]: (-1)^j L^(j+k) / ((k-1)! (j+k)), scaled k! / L^k
            raw = (-1.0) ** j * L ** (j + k) / (factorial(k - 1) * (j + k))
            to_feature[j, 3 + k] = raw * factorial(k) / L ** k
    return coef.T @ to_feature


def rolling_cubic(y: pd.Series, window: int) -> pd.DataFrame:
    """Cubic OLS over each trailing ``window`` bars, as of the bar itself (no later bar is read)."""
    if window < 8:
        raise ValueError("window must be at least 8 for a cubic fit to have residual degrees of freedom")
    values = y.to_numpy(dtype=float)
    out = np.full((len(values), len(FEATURES)), np.nan)
    if len(values) >= window:
        frames = np.lib.stride_tricks.sliding_window_view(values, window)
        out[window - 1:] = frames @ _operator(window)
    return pd.DataFrame(out, index=y.index, columns=list(FEATURES))


class OlsCubicTrend(Strategy):
    """Cubic OLS fit of log price: derivatives to third order and third integral as the features.

    Long-only; signals only, never orders.
      * slope ``d1``, curvature ``d2`` and jerk ``d3`` at the bar. Projected slope ``d1 + d2 h + d3 h^2 / 2``
        is the slope's own Taylor series ``horizon`` bars on.
      * ``i3``, the third repeated integral of the fit, a heavily smoothed level; ``gap`` = fit - i3.
    Entry: fresh cross where slope > 0, projected slope > 0 and the fit sits above ``i3`` (gap > 0).
    Exit (sale cue): fresh cross where the slope has gone flat or negative, or the projected slope has,
    so a decaying trend is cued before price rolls over.
    """

    name = "ols_cubic"
    description = "Cubic OLS fit: derivatives to third order and the third integral; sale cue when projected slope fades"

    def __init__(self, window: int = 60, horizon: int = 5, atr_window: int = 14) -> None:
        super().__init__(window=window, horizon=horizon, atr_window=atr_window)
        self.window = window
        self.horizon = horizon
        self.atr_window = atr_window

    def required_history_bars(self) -> int:
        return max(self.window * 3, 100)

    def generate_signals(self, df: pd.DataFrame, ctx: StrategyContext) -> pd.DataFrame:
        out = df.copy()
        f = rolling_cubic(np.log(out["close"]), self.window)
        h = float(self.horizon)
        projected = f["d1"] + f["d2"] * h + f["d3"] * h * h / 2.0
        gap = f["fit"] - f["i3"]
        for col in ("d1", "d2", "d3", "i1", "i2", "i3"):
            out[f"cubic_{col}"] = f[col]
        out["cubic_projected_slope"] = projected
        out["cubic_gap"] = gap
        out["atr"] = atr(out, self.atr_window)
        up = ((f["d1"] > 0) & (projected > 0) & (gap > 0)).fillna(False)
        out["entry"] = (up & ~up.shift(1, fill_value=False)).astype(int)
        cue = ((f["d1"] <= 0) | (projected <= 0)).fillna(False)
        out["exit"] = (cue & ~cue.shift(1, fill_value=False)).astype(int)
        out["size_hint"] = 1.0
        out["trend_slope"] = f["d1"] * 100.0
        return out
