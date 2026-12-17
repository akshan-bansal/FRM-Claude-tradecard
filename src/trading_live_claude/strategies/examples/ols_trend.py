from __future__ import annotations

import numpy as np
import pandas as pd

from ...signals.indicators import atr
from ..base import Strategy, StrategyContext


def rolling_ols(y: pd.Series, window: int) -> pd.DataFrame:
    """OLS of ``y`` on time over each trailing ``window`` bars, as of the bar itself.

    Row ``t`` uses ``y[t-window+1 .. t]`` and nothing later, so a truncated series gives the same
    rows. Returns ``slope`` (per bar), ``slope_t`` (its t-statistic), ``fit`` (fitted value at bar
    ``t``) and ``z`` (the bar's residual in residual standard deviations). A flat window has no
    residual spread, so its ``slope_t`` and ``z`` are NaN, never a made-up number.
    """
    if window < 4:
        raise ValueError("window must be at least 4 for the OLS fit to have residual degrees of freedom")
    values = y.to_numpy(dtype=float)
    out = np.full((len(values), 4), np.nan)
    if len(values) >= window:
        x = np.arange(window, dtype=float)
        xc = x - x.mean()
        sxx = float(xc @ xc)
        frames = np.lib.stride_tricks.sliding_window_view(values, window)
        ybar = frames.mean(axis=1)
        slope = (frames - ybar[:, None]) @ xc / sxx
        fit = ybar + slope * xc[-1]
        sse = ((frames - ybar[:, None]) ** 2).sum(axis=1) - slope ** 2 * sxx
        sd = np.sqrt(np.maximum(sse, 0.0) / (window - 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = np.where(sd > 1e-12, slope / (sd / np.sqrt(sxx)), np.nan)
            z = np.where(sd > 1e-12, (frames[:, -1] - fit) / sd, np.nan)
        out[window - 1:] = np.column_stack([slope, t_stat, fit, z])
    return pd.DataFrame(out, index=y.index, columns=["slope", "slope_t", "fit", "z"])


class OlsTrendExit(Strategy):
    """OLS trend entry with an OLS-based sale cue. Long-only; signals only, never orders.

    Fits log price on time over ``window`` bars.
    Entry: slope t-statistic crosses up through ``t_entry`` (a significant uptrend has formed).
    Exit (sale cue), on the first bar where either holds, then not again until it clears:
      * trend broken: slope t-statistic at or below ``-t_exit``, or
      * stretched: price sits ``z_stretch`` residual SDs or more above the fitted line
        (set ``z_stretch`` to ``None`` to turn this cue off).
    """

    name = "ols_trend"
    description = "Long on a significant OLS uptrend; sale cue when the trend breaks or price is stretched above it"

    def __init__(
        self,
        window: int = 60,
        t_entry: float = 2.0,
        t_exit: float = 0.0,
        z_stretch: float | None = 2.0,
        atr_window: int = 14,
    ) -> None:
        super().__init__(window=window, t_entry=t_entry, t_exit=t_exit, z_stretch=z_stretch, atr_window=atr_window)
        self.window = window
        self.t_entry = t_entry
        self.t_exit = t_exit
        self.z_stretch = z_stretch
        self.atr_window = atr_window

    def required_history_bars(self) -> int:
        return max(self.window * 3, 100)

    def generate_signals(self, df: pd.DataFrame, ctx: StrategyContext) -> pd.DataFrame:
        out = df.copy()
        fit = rolling_ols(np.log(out["close"]), self.window)
        out["ols_slope_t"] = fit["slope_t"]
        out["ols_z"] = fit["z"]
        out["atr"] = atr(out, self.atr_window)
        t = fit["slope_t"]
        # Warm-up bars have no fit; treat them as t = 0 so a trend already significant at the first full window
        # still counts as a fresh cross rather than never firing.
        prev_t = t.shift(1).fillna(0.0)
        out["entry"] = ((prev_t <= self.t_entry) & (t > self.t_entry)).astype(int)
        cue = t <= -self.t_exit
        if self.z_stretch is not None:
            cue = cue | (fit["z"] >= self.z_stretch)
        cue = cue.fillna(False)
        out["exit"] = (cue & ~cue.shift(1, fill_value=False)).astype(int)
        out["size_hint"] = 1.0
        out["signal_strength"] = (t / (2 * self.t_entry)).clip(0.0, 1.0).fillna(0.0)
        out["trend_slope"] = fit["slope"] * 100.0
        return out
