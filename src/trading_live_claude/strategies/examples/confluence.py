"""Thirty-check confluence strategy (QuantMedia's published scan, made tradeable and backtestable).

Entry when the per-bar confluence score (``signals.confluence``) crosses up through ``threshold``
(22 of 30 in the source). Exit when it falls to ``exit_threshold`` or below, a hysteresis band so
one failed check does not churn the position. The source's reference levels become the opt-in
per-trade exits: a 2xATR(14) stop and a 60-bar hold.

The source publishes no backtest for this rule, and its threshold is not fitted to returns. Treat
any backtest of it here as the first measurement, not a confirmation. The ``tune`` scoreboard's DSR
column is the check against having found it by searching.
"""
from __future__ import annotations

import pandas as pd

from ...signals.confluence import DEFAULT_THRESHOLD, MIN_BARS, N_CHECKS, confluence_score
from ...signals.indicators import atr
from ..base import Strategy, StrategyContext


class Confluence30(Strategy):
    name = "confluence_30"
    description = "30-check technical confluence score crossing a threshold (trend-biased)"
    stop_atr_mult: float | None = 2.0
    time_stop_bars: int | None = 60

    def __init__(self, threshold: int = DEFAULT_THRESHOLD, exit_threshold: int = 15,
                 atr_window: int = 14, min_bars: int = MIN_BARS) -> None:
        if not 0 <= exit_threshold < threshold <= N_CHECKS:
            raise ValueError("need 0 <= exit_threshold < threshold <= 30")
        super().__init__(threshold=threshold, exit_threshold=exit_threshold,
                         atr_window=atr_window, min_bars=min_bars)
        self.threshold = threshold
        self.exit_threshold = exit_threshold
        self.atr_window = atr_window
        self.min_bars = min_bars

    def required_history_bars(self) -> int:
        return max(self.min_bars, 252)

    def generate_signals(self, df: pd.DataFrame, ctx: StrategyContext) -> pd.DataFrame:
        out = df.copy()
        score = confluence_score(out, min_bars=self.min_bars)
        above = score >= self.threshold
        out["score"] = score
        out["atr"] = atr(out, self.atr_window)
        out["entry"] = (above & ~above.shift(1, fill_value=False)).astype(int)
        out["exit"] = (score <= self.exit_threshold).astype(int)
        out["signal_strength"] = (score / N_CHECKS).clip(0.0, 1.0).fillna(0.0)
        out["size_hint"] = out["signal_strength"]
        return out
