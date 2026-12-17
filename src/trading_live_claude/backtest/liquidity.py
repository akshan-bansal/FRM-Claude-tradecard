"""Trading-cost inputs estimated from the bars themselves: bid-ask spread and market impact.

``CostModel.from_price`` derives a half-spread from tick / price. That is a floor: it is the
narrowest the quote can be, not where it sits. Three estimators fill the gap from daily OHLCV
alone, so a backtest of a thin name pays something closer to what it would really pay:

* **Roll (1984).** Bid-ask bounce makes consecutive price changes negatively autocorrelated:
  ``S = 2 sqrt(-cov(r_t, r_{t-1}))``, relative, on log returns. When the sample covariance is
  positive the formula has no real answer. That is reported as NaN, along with how often it
  happened, rather than silently floored to zero (implementations differ on this, and a floor
  reads as "free to trade").
* **Corwin & Schultz (2012).** A day's high is usually a buy at the ask and its low a sell at the
  bid, so the high/low range holds spread plus variance. Variance grows with the window and the
  spread does not, so comparing one two-day range with two one-day ranges separates them. The
  two-day estimates use the overnight adjustment from the paper, negative estimates are set to 0
  before averaging (as the paper recommends), and the value at day t uses days t-1 and t only.
* **Square-root impact** (Almgren, Thum, Hauptmann & Li, 2005; Tóth et al., 2011). Cost of
  trading ``Q`` against daily volume ``ADV`` with daily volatility ``sigma``:
  ``impact = Y * sigma * sqrt(Q / ADV)``. ``Y`` is of order 1 across markets; the default 1.0 is
  the conservative end. An empirical regularity, not a law, and it says nothing about orders
  that are a large fraction of ADV.

``CostModel.from_bars`` combines them: half-spread = max(tick floor, half the estimated spread),
plus impact for the ticket size, plus the usual slippage allowance.

All figures are fractions of price (0.001 = 10 bps) unless a name says ``_bps``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "RollEstimate",
    "corwin_schultz_spread",
    "roll_spread",
    "sqrt_impact_bps",
]

_K = 3.0 - 2.0 * math.sqrt(2.0)


@dataclass(frozen=True)
class RollEstimate:
    spread: float  # relative spread over the whole sample; NaN when the covariance is positive
    rolling: pd.Series  # per-window estimate (NaN where undefined)
    undefined_share: float  # fraction of full windows whose covariance was non-negative


def roll_spread(close: pd.Series, window: int = 63) -> RollEstimate:
    """Roll's serial-covariance spread on log returns, full sample and over trailing windows."""
    r = pd.Series(np.log(close.astype(float)), index=close.index).diff()
    lag = r.shift(1)
    both = pd.concat([r, lag], axis=1).dropna()
    cov_all = float(both.cov().iloc[0, 1]) if len(both) >= 3 else math.nan
    full = 2.0 * math.sqrt(-cov_all) if cov_all < 0 else math.nan
    cov_roll = r.rolling(window, min_periods=window).cov(lag)
    rolling = 2.0 * np.sqrt((-cov_roll).where(cov_roll < 0))
    valid = cov_roll.dropna()
    share = float((valid >= 0).mean()) if len(valid) else math.nan
    return RollEstimate(full, rolling.rename("roll_spread"), share)


def corwin_schultz_spread(df: pd.DataFrame, window: int = 21, *,
                          overnight_adjust: bool = True) -> pd.Series:
    """Corwin-Schultz relative spread, averaged over trailing ``window`` two-day estimates.

    ``df`` needs ``high`` and ``low``; ``close`` enables the overnight adjustment.
    """
    h = df["high"].astype(float).to_numpy().copy()
    lo = df["low"].astype(float).to_numpy().copy()
    if overnight_adjust and "close" in df.columns:
        c_prev = df["close"].astype(float).shift(1).to_numpy()
        up_gap = np.where(np.isfinite(c_prev) & (lo > c_prev), lo - c_prev, 0.0)
        dn_gap = np.where(np.isfinite(c_prev) & (h < c_prev), c_prev - h, 0.0)
        # Shift day t's range to remove the overnight move, so the gap is not read as spread.
        h, lo = h - up_gap + dn_gap, lo - up_gap + dn_gap
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.log(h / lo) ** 2
        beta = hl + np.roll(hl, 1)
        h2 = np.maximum(h, np.roll(h, 1))
        l2 = np.minimum(lo, np.roll(lo, 1))
        gamma = np.log(h2 / l2) ** 2
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
        s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    s[0] = np.nan
    s = np.where(np.isfinite(s), np.maximum(s, 0.0), np.nan)
    two_day = pd.Series(s, index=df.index)
    return two_day.rolling(window, min_periods=max(2, window // 2)).mean().rename("cs_spread")


def sqrt_impact_bps(order_notional: float, adv_notional: float, daily_vol: float,
                    coefficient: float = 1.0) -> float:
    """``coefficient * daily_vol * sqrt(order / ADV)`` in basis points; NaN without volume."""
    if not adv_notional > 0 or not math.isfinite(daily_vol) or order_notional < 0:
        return math.nan
    return 10_000.0 * coefficient * daily_vol * math.sqrt(order_notional / adv_notional)
