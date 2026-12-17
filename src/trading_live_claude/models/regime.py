"""Market-regime overlay — a book-wide risk classifier.

Everything else in the stack decides *per symbol*; nothing looks at the market as a whole and says
"this is a bad time to be risk-on." This classifies a broad benchmark into a regime from three
causal gates and multiplies them into a single **risk scalar in [0, 1]** that the portfolio layer
uses to scale gross exposure — full size in a calm uptrend, stood down in a stressed drawdown:

* **trend gate** — price relative to its long moving average (below the MA ⇒ ramp down).
* **volatility gate** — realized vol vs its own recent history (a high vol percentile ⇒ ramp down).
* **drawdown gate** — distance from the benchmark's peak (deeper drawdown ⇒ ramp down).

* **breadth gate** (opt-in) — the share of a universe whose 30-check confluence score clears its
  threshold (``analysis.breadth``). A benchmark can hold up on a handful of megacaps while most of
  the book's names have rolled over; breadth sees that and the benchmark's own gates do not. Below
  ``breadth_lo`` percent the gate is at the floor, above ``breadth_hi`` it is 1, linear between.
  Pass ``breadth`` to :meth:`series` / :meth:`classify`; without it the classifier is unchanged.

All gates use only trailing data and are shifted a bar, so the regime at ``t`` depends on
information through ``t-1`` — no lookahead. :meth:`series` returns the scalar over time for
backtesting the overlay; :meth:`classify` returns the latest state for the live book.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeState:
    label: str            # "risk_on" | "neutral" | "risk_off"
    risk_scalar: float    # [0, 1] — multiply gross exposure by this
    trend: float          # price / MA - 1
    vol_annual: float
    vol_pctile: float     # [0, 1]
    drawdown: float       # <= 0
    breadth: float | None = None   # percent of the universe at threshold, when breadth was supplied


def _ramp(x: float, lo: float, hi: float, y_lo: float, y_hi: float) -> float:
    """Linear ramp of x from (lo->y_lo) to (hi->y_hi), clamped outside [lo, hi]."""
    if hi == lo:
        return y_hi
    t = (x - lo) / (hi - lo)
    t = min(1.0, max(0.0, t))
    return y_lo + t * (y_hi - y_lo)


class RegimeClassifier:
    """Classify a broad benchmark price series into a risk regime.

    ``ma_window`` sets the trend MA; ``vol_window`` the realized-vol window and ``vol_lookback`` the
    history it is ranked against; ``dd_full`` the drawdown at which the drawdown gate bottoms out;
    ``floor`` the smallest risk scalar (never fully zero, so a recovering book can re-enter).
    """

    def __init__(self, ma_window: int = 150, vol_window: int = 20, vol_lookback: int = 252,
                 dd_full: float = -0.20, floor: float = 0.2, breadth_lo: float = 10.0,
                 breadth_hi: float = 30.0) -> None:
        if not breadth_lo < breadth_hi:
            raise ValueError("breadth_lo must be below breadth_hi")
        self.ma_window = ma_window
        self.vol_window = vol_window
        self.vol_lookback = vol_lookback
        self.dd_full = dd_full
        self.floor = floor
        self.breadth_lo = breadth_lo
        self.breadth_hi = breadth_hi

    @staticmethod
    def _align(breadth: pd.Series, index: pd.Index) -> pd.Series:
        """Breadth on the benchmark's bars: matched by calendar day when both are dated."""
        b = breadth.astype(float)
        if isinstance(index, pd.DatetimeIndex) and isinstance(b.index, pd.DatetimeIndex):
            def day(ix: pd.DatetimeIndex) -> pd.DatetimeIndex:
                ix = ix.tz_localize("UTC") if ix.tz is None else ix.tz_convert("UTC")
                return ix.normalize()
            b = b.groupby(day(b.index)).last()
            return pd.Series(b.reindex(day(index)).to_numpy(), index=index)
        return b.reindex(index)

    def series(self, prices: pd.Series, breadth: pd.Series | None = None) -> pd.DataFrame:
        """Per-bar regime frame (risk_scalar, trend, vol_pctile, drawdown[, breadth]), causal (shifted).

        ``breadth`` (percent, 0-100) is aligned to ``prices`` by index (by calendar day when both are
        dated). A bar with no breadth reading leaves that gate neutral, like the other gates' warm-up.
        """
        aligned = self._align(breadth, prices.index) if breadth is not None else None
        p = prices.astype(float).reset_index(drop=True)
        ma = p.rolling(self.ma_window, min_periods=self.ma_window // 2).mean()
        trend = (p / ma - 1.0)

        ret = p.pct_change()
        vol = ret.rolling(self.vol_window).std() * np.sqrt(252.0)
        vol_pctile = vol.rolling(self.vol_lookback, min_periods=self.vol_window * 2).rank(pct=True)

        peak = p.cummax()
        drawdown = p / peak - 1.0

        trend_gate = trend.apply(lambda t: _ramp(t, -0.10, 0.0, self.floor, 1.0) if pd.notna(t) else 1.0)
        vol_gate = vol_pctile.apply(lambda q: _ramp(q, 0.5, 0.95, 1.0, self.floor) if pd.notna(q) else 1.0)
        dd_gate = drawdown.apply(lambda d: _ramp(d, self.dd_full, 0.0, self.floor, 1.0) if pd.notna(d) else 1.0)
        gates = trend_gate * vol_gate * dd_gate
        cols: dict[str, pd.Series] = {"trend": trend, "vol": vol, "vol_pctile": vol_pctile,
                                      "drawdown": drawdown}
        if aligned is not None:
            b = pd.Series(aligned.to_numpy(dtype=float))
            breadth_gate = b.apply(
                lambda x: _ramp(x, self.breadth_lo, self.breadth_hi, self.floor, 1.0) if pd.notna(x) else 1.0)
            gates = gates * breadth_gate
            cols["breadth"] = b
        cols["risk_scalar"] = gates.clip(self.floor, 1.0)

        out = pd.DataFrame(cols)
        return out.shift(1).fillna({"risk_scalar": 1.0})  # regime at t uses data through t-1

    @staticmethod
    def _label(scalar: float) -> str:
        return "risk_on" if scalar >= 0.75 else "risk_off" if scalar < 0.4 else "neutral"

    def classify(self, prices: pd.Series, breadth: pd.Series | None = None) -> RegimeState:
        """Latest regime state for the live book."""
        s = self.series(prices, breadth)
        last = s.iloc[-1]
        scalar = float(last["risk_scalar"])
        return RegimeState(label=self._label(scalar), risk_scalar=scalar,
                           trend=float(last["trend"]) if pd.notna(last["trend"]) else 0.0,
                           vol_annual=float(last["vol"]) if pd.notna(last["vol"]) else 0.0,
                           vol_pctile=float(last["vol_pctile"]) if pd.notna(last["vol_pctile"]) else 0.5,
                           drawdown=float(last["drawdown"]) if pd.notna(last["drawdown"]) else 0.0,
                           breadth=(float(last["breadth"]) if "breadth" in s.columns
                                    and pd.notna(last["breadth"]) else None))
