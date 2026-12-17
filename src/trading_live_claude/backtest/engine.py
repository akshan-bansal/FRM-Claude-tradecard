"""Vectorized single-symbol backtest engine.

Implements article skill #1's recipe end-to-end:
  1. Confirm strategy params (caller's responsibility)
  2. Fetch historical OHLCV (caller passes the DataFrame)
  3. Compute indicators (strategy.generate_signals)
  4. Generate entry/exit signals (strategy.generate_signals)
  5. Run vectorized backtest -> equity curve + trade ledger
  6. Output Sharpe / max DD / win rate via metrics.compute_metrics
  7. Flag overfitting risk if window < 2 years
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from ..signals.candle_exit import CandleExit
from ..signals.generator import SignalSet
from ..signals.overbought_exit import OverboughtExit
from ..signals.profit_lock import ProfitLock
from ..strategies.base import Strategy, StrategyContext
from .costs import CostModel
from .metrics import Metrics, compute_metrics


@dataclass
class Trade:
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    pnl_pct: float
    bars_held: int
    exit_reason: str = ""      # which leg closed it (signals.generator.EXIT_REASONS); "" if still open at the end


@dataclass
class BacktestResult:
    symbol: str
    strategy: str
    starting_equity: float
    ending_equity: float
    equity_curve: pd.Series
    returns: pd.Series
    positions: pd.Series
    trades: list[Trade]
    metrics: Metrics
    warnings: list[str] = field(default_factory=list)

    def exit_attribution(self) -> dict[str, dict[str, float]]:
        """Per exit leg: how many trades it closed, their mean return, and their summed return.

        Measures each leg directly instead of inferring it from A/B deltas. A trade the data ran
        out on has no reason and is left out. Summed return is the arithmetic sum of ``pnl_pct``,
        a size-free tally for comparing legs, not the equity contribution.
        """
        out: dict[str, dict[str, float]] = {}
        for t in self.trades:
            if not t.exit_reason:
                continue
            row = out.setdefault(t.exit_reason, {"n": 0.0, "mean_pnl_pct": 0.0, "sum_pnl_pct": 0.0})
            row["n"] += 1
            row["sum_pnl_pct"] += t.pnl_pct
        for row in out.values():
            row["mean_pnl_pct"] = row["sum_pnl_pct"] / row["n"]
        return out

    def summary_markdown(self) -> str:
        m = self.metrics
        rows = [
            f"# Backtest — {self.strategy} on {self.symbol}",
            "",
            f"- Starting equity: ${self.starting_equity:,.2f}",
            f"- Ending equity:   ${self.ending_equity:,.2f}",
            f"- Total return:    {m.total_return:.2%}",
            f"- CAGR:            {m.cagr:.2%}",
            f"- Sharpe:          {m.sharpe:.2f}",
            f"- Sortino:         {m.sortino:.2f}",
            f"- Max drawdown:    {m.max_drawdown:.2%}",
            f"- Win rate:        {m.win_rate:.2%}  (over {m.num_trades} trades)",
            f"- Avg trade:       {m.avg_trade_pct:.2%}",
            f"- Time in market:  {m.exposure_pct:.2%}",
        ]
        if m.psr is not None:
            trl = m.min_trl_bars
            trl_s = "never (Sharpe <= 0)" if trl is not None and math.isinf(trl) else (
                f"{trl:,.0f} bars" if trl is not None else "n/a")
            rows += [
                f"- PSR (SR > 0):    {m.psr:.1%}  (skew/kurtosis-adjusted; not deflated for trials)",
                f"- MinTRL @95%:     {trl_s}  (have {len(self.returns.dropna()):,})",
            ]
        if self.warnings:
            rows += ["", "## Warnings", *(f"- {w}" for w in self.warnings)]
        return "\n".join(rows)


class BacktestEngine:
    def __init__(
        self,
        starting_equity: float = 100_000.0,
        commission_per_trade: float = 4.95,
        slippage_bps: float = 5.0,
        cost_model: CostModel | None = None,
    ) -> None:
        self.starting_equity = starting_equity
        self.commission_per_trade = commission_per_trade
        self.slippage_bps = slippage_bps
        # Default reproduces the original behaviour (slippage only). Pass a CostModel to run a
        # backtest net of commission + spread (see CostModel.from_price for a realistic per-name one).
        self.cost_model = cost_model or CostModel.legacy(slippage_bps)

    def run(
        self,
        strategy: Strategy,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str = "1d",
        profit_lock: ProfitLock | None = None,
        candle_exit: CandleExit | None = None,
        overbought_exit: OverboughtExit | None = None,
        warmup_bars: int = 0,
    ) -> BacktestResult:
        """Run ``strategy`` over ``df``. The first ``warmup_bars`` feed its indicators and are not scored.

        Equity, returns, positions, trades and metrics then cover only the bars after them, which is
        how an out-of-sample fold should read: a lookback longer than the fold still gets to act.
        """
        if "close" not in df.columns:
            raise ValueError("DataFrame must contain a 'close' column.")
        if warmup_bars < 0 or (warmup_bars and warmup_bars >= len(df)):
            raise ValueError(f"warmup_bars must leave a bar to score; got {warmup_bars} of {len(df)}")
        ctx = StrategyContext(symbol=symbol, timeframe=timeframe)
        signals = strategy.generate_signals(df, ctx)
        position, exit_reason = SignalSet(signals).to_positions_with_reasons(
            atr_stop_mult=strategy.stop_atr_mult,
            trail_atr_mult=strategy.trail_atr_mult,
            time_stop_bars=strategy.time_stop_bars,
            profit_lock=profit_lock,
            # The lock's cost cross-check uses the same costs the engine charges below.
            round_trip_cost_frac=2.0 * self.cost_model.per_side_frac(),
            candle_exit=candle_exit,
            overbought_exit=overbought_exit,
        )

        per_side = self.cost_model.per_side_frac()
        bar_ret = signals["close"].pct_change().fillna(0.0)
        # apply cost (commission + slippage + half-spread) on each position transition
        transition = position.diff().abs().fillna(0)
        cost = transition * per_side
        strat_ret = position.shift(1).fillna(0) * bar_ret - cost
        ledger_signals, ledger_position, ledger_reason = signals, position, exit_reason
        if warmup_bars:
            # What is held into the first scored bar is bought there, at the prior close: the pick
            # scored here may not be what ran before it, and a position that paid nothing to arrive
            # would flatter the fold.
            strat_ret = strat_ret.iloc[warmup_bars:].copy()
            strat_ret.iloc[0] -= abs(float(position.iloc[warmup_bars - 1])) * per_side
            ledger_signals = signals.iloc[warmup_bars - 1:]
            ledger_position = position.iloc[warmup_bars - 1:]
            ledger_reason = exit_reason.iloc[warmup_bars - 1:]
            signals = signals.iloc[warmup_bars:]
            position = position.iloc[warmup_bars:]
        equity = self.starting_equity * (1.0 + strat_ret).cumprod()

        # trade ledger
        trades = self._build_trade_ledger(ledger_signals, ledger_position, ledger_reason)
        trade_pnls = [t.pnl_pct for t in trades]

        metrics = compute_metrics(equity, strat_ret, trade_pnls, position)

        warnings: list[str] = []
        years_in_sample = len(signals) / 252.0
        if years_in_sample < 2.0:
            warnings.append(
                f"Backtest window < 2 years ({years_in_sample:.2f}y). "
                "Treat results as preliminary — high overfitting risk."
            )
        if metrics.num_trades < 30:
            warnings.append(
                f"Only {metrics.num_trades} trades — too few for statistical significance."
            )
        if metrics.sharpe > 3.0:
            warnings.append(
                f"Sharpe {metrics.sharpe:.2f} is suspiciously high; check for lookahead, "
                "survivorship bias, or unrealistic fills."
            )
        if metrics.psr is not None and metrics.psr < 0.95 and metrics.sharpe > 0:
            warnings.append(
                f"PSR {metrics.psr:.1%} < 95%: this record is too short or too fat-tailed to "
                "separate the Sharpe from zero. Selected from many candidates, it would need more."
            )

        return BacktestResult(
            symbol=symbol,
            strategy=strategy.name,
            starting_equity=self.starting_equity,
            ending_equity=float(equity.iloc[-1]) if not equity.empty else self.starting_equity,
            equity_curve=equity,
            returns=strat_ret,
            positions=position,
            trades=trades,
            metrics=metrics,
            warnings=warnings,
        )

    def _build_trade_ledger(self, signals: pd.DataFrame, position: pd.Series,
                            exit_reason: pd.Series | None = None) -> list[Trade]:
        """Round-trips from the position track. Handles longs (+1) and shorts (-1),
        including a direct long↔short flip, which closes one trade and opens the next."""
        trades: list[Trade] = []
        side = 0  # current position sign
        entry_idx = -1
        entry_price = 0.0

        def close(i: int) -> None:
            nonlocal side
            exit_price = float(signals["close"].iloc[i])
            # long: exit/entry - 1;  short: inverse. ``side`` carries the sign.
            pnl_pct = (exit_price / entry_price - 1.0) * side if entry_price > 0 else 0.0
            trades.append(
                Trade(
                    entry_time=pd.Timestamp(signals["time"].iloc[entry_idx]).to_pydatetime() if "time" in signals.columns else datetime.now(),
                    exit_time=pd.Timestamp(signals["time"].iloc[i]).to_pydatetime() if "time" in signals.columns else datetime.now(),
                    entry_price=entry_price,
                    exit_price=exit_price,
                    pnl_pct=pnl_pct,
                    bars_held=i - entry_idx,
                    exit_reason=str(exit_reason.iloc[i]) if exit_reason is not None else "",
                )
            )
            side = 0

        for i in range(len(position)):
            pos = int(position.iloc[i])
            if side != 0 and pos != side:
                close(i)
            if side == 0 and pos != 0:
                side = pos
                entry_idx = i
                entry_price = float(signals["close"].iloc[i])
        return trades
