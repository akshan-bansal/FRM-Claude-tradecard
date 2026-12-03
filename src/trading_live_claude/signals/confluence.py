"""Thirty-check technical confluence score, per bar and without lookahead.

QuantMedia's daily "Quantum Signals" scan scores every name in a fixed universe against 30 binary
technical checks after each close and flags a name at 22 or more. Its published engine (v2.0,
MIT, ``scripts/daily_update.py::score_ticker``) computes the score for the **last bar only**, so
its breadth series cannot be backfilled and starts on the day the scan was switched on.

This module computes the same 30 checks for **every** bar, vectorised. The check at bar t reads
bars up to and including t, so:

* a backtest can trade the score (``strategies.examples.confluence.Confluence30``);
* breadth and sector confluence (``analysis.breadth``) can be rebuilt point-in-time for any date
  with data, instead of accruing from today.

The checks, grouped as published (count in brackets):

* trend (10): close above SMA 5/10/20/50; SMA5>SMA10>SMA20>SMA50 pairwise; EMA12>EMA26;
  MACD>0; MACD above its signal line;
* momentum (4): 35<RSI14<65; RSI7>RSI14; RSI21>45; RSI14 crossing up through 40;
* Bollinger 20/2 (3): close above the lower band; below the upper band; back above the lower band
  after closing below it two bars earlier;
* volume (3): volume above its 20-bar mean; 5-bar mean above 20-bar mean; 5-bar up-day volume
  above 5-bar down-day volume;
* rate of change (4): 5-bar ROC > 0; 10-bar > -3%; 20-bar > -8%; 5-bar < 15%;
* 52-week position (2): position in the high-low range in (0.2, 0.8); above 0.3;
* stochastic 14/3 (2): %K > 20; %K above %D;
* volatility regime (2): ATR14/close below 5%; above 0.5%.

A check whose inputs are not yet defined (warm-up) counts as not passed, as in the source. The
score is NaN for the first ``min_bars - 1`` bars (the source's 60-session eligibility gate).

The threshold is the source's own and, in its words, not optimised against returns. The design is
trend-biased: it is least informative at turning points.
"""
from __future__ import annotations

import pandas as pd

N_CHECKS = 30
DEFAULT_THRESHOLD = 22
MIN_BARS = 60

CHECK_GROUPS: dict[str, tuple[str, ...]] = {
    "trend": ("c_gt_sma5", "c_gt_sma10", "c_gt_sma20", "c_gt_sma50", "sma5_gt_sma10",
              "sma10_gt_sma20", "sma20_gt_sma50", "ema12_gt_ema26", "macd_gt_0", "macd_gt_sig"),
    "momentum": ("rsi14_mid", "rsi7_gt_rsi14", "rsi21_gt_45", "rsi14_up_40"),
    "bollinger": ("c_gt_bblo", "c_lt_bbhi", "bb_reclaim"),
    "volume": ("v_gt_v20", "v5_gt_v20", "upvol_gt_dnvol"),
    "roc": ("roc5_pos", "roc10_gt_m3", "roc20_gt_m8", "roc5_lt_15"),
    "range52": ("pos52_mid", "pos52_gt_30"),
    "stochastic": ("k_gt_20", "k_gt_d"),
    "volatility": ("atrp_lt_5", "atrp_gt_05"),
}
CHECKS: tuple[str, ...] = tuple(c for group in CHECK_GROUPS.values() for c in group)
assert len(CHECKS) == N_CHECKS


def _rsi(close: pd.Series, period: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0).ewm(com=period - 1, min_periods=period).mean()
    dn = (-d).clip(lower=0.0).ewm(com=period - 1, min_periods=period).mean()
    return 100.0 - 100.0 / (1.0 + up / dn.where(dn != 0))


def confluence_checks(df: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per check (``CHECKS`` order), one row per bar of ``df``.

    ``df`` needs ``close``, ``high``, ``low`` and ``volume``.
    """
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    lo = df["low"].astype(float)
    v = df["volume"].astype(float)
    out: dict[str, pd.Series] = {}

    sma5, sma10, sma20, sma50 = (c.rolling(w).mean() for w in (5, 10, 20, 50))
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9).mean()
    out["c_gt_sma5"], out["c_gt_sma10"] = c > sma5, c > sma10
    out["c_gt_sma20"], out["c_gt_sma50"] = c > sma20, c > sma50
    out["sma5_gt_sma10"], out["sma10_gt_sma20"] = sma5 > sma10, sma10 > sma20
    out["sma20_gt_sma50"], out["ema12_gt_ema26"] = sma20 > sma50, ema12 > ema26
    out["macd_gt_0"], out["macd_gt_sig"] = macd > 0, macd > sig

    r7, r14, r21 = _rsi(c, 7), _rsi(c, 14), _rsi(c, 21)
    out["rsi14_mid"] = (r14 > 35) & (r14 < 65)
    out["rsi7_gt_rsi14"] = r7 > r14
    out["rsi21_gt_45"] = r21 > 45
    out["rsi14_up_40"] = (r14.shift(1) < 40) & (r14 > 40)

    sd20 = c.rolling(20).std()
    bb_lo, bb_hi = sma20 - 2 * sd20, sma20 + 2 * sd20
    out["c_gt_bblo"], out["c_lt_bbhi"] = c > bb_lo, c < bb_hi
    out["bb_reclaim"] = (c.shift(2) < bb_lo.shift(2)) & (c > bb_lo)

    v20, v5 = v.rolling(20).mean(), v.rolling(5).mean()
    up = (c.diff() > 0).astype(float)
    out["v_gt_v20"], out["v5_gt_v20"] = v > v20, v5 > v20
    out["upvol_gt_dnvol"] = (v * up).rolling(5).mean() > (v * (1.0 - up)).rolling(5).mean()

    roc5, roc10, roc20 = (c / c.shift(n) - 1.0 for n in (5, 10, 20))
    out["roc5_pos"], out["roc10_gt_m3"] = roc5 > 0, roc10 > -0.03
    out["roc20_gt_m8"], out["roc5_lt_15"] = roc20 > -0.08, roc5 < 0.15

    hi52 = h.rolling(252, min_periods=1).max()
    lo52 = lo.rolling(252, min_periods=1).min()
    rng = hi52 - lo52
    pos = (c - lo52) / rng.where(rng > 0)
    out["pos52_mid"] = (pos > 0.2) & (pos < 0.8)
    out["pos52_gt_30"] = pos > 0.3

    ll14, hh14 = lo.rolling(14).min(), h.rolling(14).max()
    k = (c - ll14) / (hh14 - ll14).where(hh14 > ll14) * 100.0
    d = k.rolling(3).mean()
    out["k_gt_20"], out["k_gt_d"] = k > 20, k > d

    tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atrp = tr.rolling(14).mean() / c.where(c > 0)
    out["atrp_lt_5"], out["atrp_gt_05"] = atrp < 0.05, atrp > 0.005

    return pd.DataFrame({name: out[name].fillna(False).astype(bool) for name in CHECKS}, index=df.index)


def confluence_score(df: pd.DataFrame, *, min_bars: int = MIN_BARS) -> pd.Series:
    """Number of checks passed per bar (0-30); NaN for the first ``min_bars - 1`` bars."""
    score = confluence_checks(df).sum(axis=1).astype(float)
    if min_bars > 1:
        score.iloc[: min_bars - 1] = float("nan")
    return score.rename("confluence_score")
