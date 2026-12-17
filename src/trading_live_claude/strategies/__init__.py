from __future__ import annotations

# NOTE: The asset-class calibration helpers (``calibrate_for``, ``profile_for``,
# ``calibrated_kwargs``, ``confirm_patterns_for``) live in ``trading_live_claude.analysis.
# calibration`` and are intentionally NOT re-exported here. Re-exporting would import
# ``analysis/__init__.py`` at strategies-load time, which in turn imports ``matrix.py``,
# which pulls ``backtest.engine`` — closing a circle with ``backtest.engine``'s own
# ``from ..strategies.base import Strategy`` and breaking cold imports on any consumer
# whose chain touches ``portfolio`` or ``backtest`` before ``strategies``.
from .base import Strategy, StrategyContext
from .candlestick import CANDLE_STRATEGIES, CandlestickStrategy
from .composite import CompositeStrategy, DefaultComposite
from .examples.bollinger import BollingerMeanRevert
from .examples.confluence import Confluence30
from .examples.ema_crossover import EmaCrossover
from .examples.macd import MacdSignalCross
from .examples.mean_reversion import BbRsiCombo, Rsi2Connors, ZScoreOU
from .examples.momentum import DualMa, High52wBreakout, TsMomentum
from .examples.momentum_breakout import DonchianBreakout
from .examples.arima_garch import ArimaGarchTrend
from .examples.ols_cubic import OlsCubicTrend
from .examples.ols_trend import OlsTrendExit
from .examples.pairs import KalmanPairs, PairsZScore
from .examples.rsi_meanrevert import RsiMeanRevert
from .examples.seasonality import DayOfWeek, MonthOfYear, TurnOfMonth
from .examples.volatility import AtrChannel, BbWidthSqueeze, VolTarget
from .overlay import CONFIRM_STRATEGIES, ConfirmOverlay
from .valuation import VALUATION_STRATEGIES, ValuationStrategy

STRATEGIES: dict[str, type[Strategy]] = {
    # core (original)
    "ema_crossover": EmaCrossover,
    "rsi_meanrevert": RsiMeanRevert,
    "macd": MacdSignalCross,
    "bollinger": BollingerMeanRevert,
    "momentum_breakout": DonchianBreakout,
    "pairs": PairsZScore,
    "kalman_pairs": KalmanPairs,
    "arima_garch": ArimaGarchTrend,
    "ols_trend": OlsTrendExit,
    "ols_cubic": OlsCubicTrend,
    "composite": DefaultComposite,
    # mean-reversion (advanced)
    "rsi2_connors": Rsi2Connors,
    "zscore_ou": ZScoreOU,
    "bb_rsi_combo": BbRsiCombo,
    # momentum (advanced)
    "ts_momentum": TsMomentum,
    "dual_ma": DualMa,
    "high_52w_breakout": High52wBreakout,
    # multi-indicator confluence (QuantMedia's 30-check scan, per bar)
    "confluence_30": Confluence30,
    # volatility
    "atr_channel": AtrChannel,
    "bbwidth_squeeze": BbWidthSqueeze,
    "vol_target": VolTarget,
    # seasonality
    "turn_of_month": TurnOfMonth,
    "day_of_week": DayOfWeek,
    "month_of_year": MonthOfYear,
}

# Candlestick-pattern strategies (one per bullish pattern) join the pipeline.
STRATEGIES.update(CANDLE_STRATEGIES)
# Candlestick confirmation overlays over the entire mean-reversion set (precision stage).
STRATEGIES.update(CONFIRM_STRATEGIES)
# Valuation strategies: mean-reversion run on equity-valuation ratios + price overlaps.
STRATEGIES.update(VALUATION_STRATEGIES)

__all__ = [
    "STRATEGIES",
    "CandlestickStrategy",
    "CompositeStrategy",
    "ConfirmOverlay",
    "DefaultComposite",
    "Strategy",
    "StrategyContext",
    "ValuationStrategy",
]
