"""Backtest metrics: returns, Sharpe, max DD, win rate (article skill #1 recipe step 5)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .sharpe_inference import min_track_record_length, psr, sharpe_moments


@dataclass
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    avg_trade_pct: float
    exposure_pct: float
    # Signal-quality (classification) metrics — populated only when forward-return
    # labels are supplied to the backtest/tune layer. None when unmeasured, so the
    # pure-P&L path is unchanged and backward compatible.
    precision: float | None = None
    recall: float | None = None
    specificity: float | None = None
    f1: float | None = None
    # Sharpe inference (backtest.sharpe_inference) on the per-bar return stream. ``psr`` is the
    # probability the true Sharpe is above 0 given length, skew and kurtosis; ``min_trl_bars`` is
    # how many bars that would need to reach 0.95. None when unmeasurable (flat or too short).
    psr: float | None = None
    min_trl_bars: float | None = None


def compute_metrics(
    equity: pd.Series,
    returns: pd.Series,
    trade_pnls: list[float],
    position: pd.Series,
    bars_per_year: int = 252,
) -> Metrics:
    if equity.empty:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0)

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    n_bars = max(len(equity), 1)
    years = n_bars / bars_per_year
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / max(years, 1e-9)) - 1.0)

    r = returns.dropna()
    if r.std(ddof=0) > 0:
        sharpe = float(np.sqrt(bars_per_year) * r.mean() / r.std(ddof=0))
    else:
        sharpe = 0.0

    downside = r[r < 0]
    if downside.std(ddof=0) > 0:
        sortino = float(np.sqrt(bars_per_year) * r.mean() / downside.std(ddof=0))
    else:
        sortino = 0.0

    roll_max = equity.cummax()
    drawdowns = equity / roll_max - 1.0
    max_dd = float(drawdowns.min()) if not drawdowns.empty else 0.0

    wins = [p for p in trade_pnls if p > 0]
    win_rate = float(len(wins) / len(trade_pnls)) if trade_pnls else 0.0
    avg_trade = float(np.mean(trade_pnls)) if trade_pnls else 0.0
    exposure = float(position.astype(bool).mean()) if not position.empty else 0.0

    mom = sharpe_moments(r)
    psr_v = psr(mom.sr, 0.0, mom.n, mom.skew, mom.kurtosis)
    trl = min_track_record_length(mom.sr, 0.0, mom.skew, mom.kurtosis)

    return Metrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        win_rate=win_rate,
        num_trades=len(trade_pnls),
        avg_trade_pct=avg_trade,
        exposure_pct=exposure,
        psr=psr_v if math.isfinite(psr_v) else None,
        min_trl_bars=trl if not math.isnan(trl) else None,
    )
