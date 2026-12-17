"""30-check confluence score, the confluence_30 strategy, and breadth / sector confluence.

``_reference_score`` transcribes QuantMedia's published last-bar scorer (MIT,
``scripts/daily_update.py::score_ticker``). Scoring a frame truncated at bar t with it must equal
our vectorised score at bar t: that one assertion checks parity with the source AND that bar t
reads nothing after t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.analysis.breadth import (
    breadth_band,
    breadth_series,
    breadth_snapshot,
    score_panel,
    sector_confluence,
)
from trading_live_claude.backtest import BacktestEngine
from trading_live_claude.scoring.selection import family_of
from trading_live_claude.signals.confluence import CHECKS, confluence_checks, confluence_score
from trading_live_claude.strategies import STRATEGIES
from trading_live_claude.strategies.base import StrategyContext
from trading_live_claude.strategies.examples.confluence import Confluence30


def _ohlcv(n: int = 400, seed: int = 0, drift: float = 0.0003) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
    spread = np.abs(rng.normal(0, 0.01, n)) * close
    return pd.DataFrame({
        "time": pd.date_range("2024-01-02", periods=n, freq="B", tz="UTC"),
        "open": close, "high": close + spread, "low": close - spread, "close": close,
        "volume": rng.integers(10_000, 90_000, n).astype(float),
    })


def _rsi(s: pd.Series, period: int) -> pd.Series:
    d = s.diff()
    ag = d.clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
    al = (-d).clip(lower=0).ewm(com=period - 1, min_periods=period).mean()
    return 100 - 100 / (1 + ag / al.replace(0, float("nan")))


def _reference_score(df: pd.DataFrame) -> int:
    c, v, h, lo = df["close"], df["volume"], df["high"], df["low"]
    sc = 0
    last = float(c.iloc[-1])
    sma5, sma10 = c.rolling(5).mean(), c.rolling(10).mean()
    sma20, sma50 = c.rolling(20).mean(), c.rolling(50).mean()
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    msig = macd.ewm(span=9).mean()
    sc += sum(bool(x) for x in (
        last > sma5.iloc[-1], last > sma10.iloc[-1], last > sma20.iloc[-1], last > sma50.iloc[-1],
        sma5.iloc[-1] > sma10.iloc[-1], sma10.iloc[-1] > sma20.iloc[-1], sma20.iloc[-1] > sma50.iloc[-1],
        ema12.iloc[-1] > ema26.iloc[-1], macd.iloc[-1] > 0, macd.iloc[-1] > msig.iloc[-1]))
    r7, r14, r21 = _rsi(c, 7), _rsi(c, 14), _rsi(c, 21)
    r14v = float(r14.iloc[-1])
    sc += sum(bool(x) for x in (35 < r14v < 65, r7.iloc[-1] > r14.iloc[-1], r21.iloc[-1] > 45,
                                float(r14.iloc[-2]) < 40 < r14v))
    sd20 = c.rolling(20).std()
    bb_lo, bb_hi = sma20 - 2 * sd20, sma20 + 2 * sd20
    sc += sum(bool(x) for x in (last > bb_lo.iloc[-1], last < bb_hi.iloc[-1],
                                float(c.iloc[-3]) < float(bb_lo.iloc[-3]) and last > float(bb_lo.iloc[-1])))
    vol20, vol5 = v.rolling(20).mean(), v.rolling(5).mean()
    up = (c.diff() > 0).astype(int)
    sc += sum(bool(x) for x in (
        float(v.iloc[-1]) > float(vol20.iloc[-1]), float(vol5.iloc[-1]) > float(vol20.iloc[-1]),
        float((v * up).rolling(5).mean().iloc[-1]) > float((v * (1 - up)).rolling(5).mean().iloc[-1])))
    roc5 = float((c.iloc[-1] / c.iloc[-6] - 1) * 100)
    roc10 = float((c.iloc[-1] / c.iloc[-11] - 1) * 100)
    roc20 = float((c.iloc[-1] / c.iloc[-21] - 1) * 100)
    sc += sum((roc5 > 0, roc10 > -3, roc20 > -8, roc5 < 15))
    win = min(252, len(df))
    hi52, lo52 = float(h.rolling(win).max().iloc[-1]), float(lo.rolling(win).min().iloc[-1])
    if hi52 - lo52 > 0:
        pos = (last - lo52) / (hi52 - lo52)
        sc += sum((0.20 < pos < 0.80, pos > 0.30))
    denom = (h.rolling(14).max() - lo.rolling(14).min()).replace(0, float("nan"))
    sk = (c - lo.rolling(14).min()) / denom * 100
    sd = sk.rolling(3).mean()
    sc += sum(bool(x) for x in (float(sk.iloc[-1]) > 20, float(sk.iloc[-1]) > float(sd.iloc[-1])))
    tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    atrp = float(tr.rolling(14).mean().iloc[-1]) / last if last > 0 else 1
    sc += sum((atrp < 0.05, atrp > 0.005))
    return sc


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_score_matches_source_at_every_sampled_bar(seed: int) -> None:
    df = _ohlcv(330, seed=seed, drift=(seed - 1.5) * 0.001)
    ours = confluence_score(df)
    for t in range(60, 330, 9):
        assert ours.iloc[t] == _reference_score(df.iloc[: t + 1]), t


def test_score_shape_and_warmup() -> None:
    df = _ohlcv()
    checks = confluence_checks(df)
    assert list(checks.columns) == list(CHECKS) and len(CHECKS) == 30
    s = confluence_score(df)
    assert s.iloc[:59].isna().all() and s.iloc[59:].between(0, 30).all()


def test_strategy_registered_and_contract() -> None:
    assert STRATEGIES["confluence_30"] is Confluence30
    assert family_of("confluence_30") == "momentum"
    out = Confluence30().generate_signals(_ohlcv(), StrategyContext(symbol="T"))
    assert {"entry", "exit", "atr", "score", "signal_strength", "size_hint"} <= set(out.columns)
    assert out["entry"].isin([0, 1]).all() and out["exit"].isin([0, 1]).all()
    with pytest.raises(ValueError):
        Confluence30(threshold=10, exit_threshold=15)


def test_strategy_has_no_lookahead() -> None:
    df = _ohlcv(500, seed=9)
    ctx = StrategyContext(symbol="T")
    full = Confluence30().generate_signals(df, ctx)
    part = Confluence30().generate_signals(df.iloc[:400].copy(), ctx)
    for col in ("entry", "exit", "score"):
        pd.testing.assert_series_equal(full[col].iloc[:400], part[col], check_names=False)


def test_strategy_round_trip_on_a_trend() -> None:
    """A steady uptrend should fire entries and the backtest should run end to end."""
    df = _ohlcv(600, seed=5, drift=0.002)
    res = BacktestEngine().run(Confluence30(), df, symbol="T")
    assert res.metrics.num_trades >= 1
    assert res.equity_curve.iloc[-1] > 0


def _frames() -> dict[str, pd.DataFrame]:
    return {f"UP{i}": _ohlcv(300, seed=i, drift=0.003) for i in range(4)} | \
           {f"DN{i}": _ohlcv(300, seed=10 + i, drift=-0.003) for i in range(3)}


def test_breadth_counts_only_scored_names() -> None:
    frames = _frames()
    frames["SHORT"] = _ohlcv(40, seed=99)  # never reaches the 60-bar gate
    panel = score_panel(frames)
    snap = breadth_snapshot(panel)
    assert snap.scored == 7
    assert snap.breadth_pct == pytest.approx(100.0 * snap.at_threshold / 7)
    assert sum(snap.distribution.values()) == 7
    series = breadth_series(panel)
    assert (series["scored"] <= 7).all()
    assert series["breadth_pct"].between(0, 100).all()


def test_missing_bar_is_not_carried_forward() -> None:
    frames = _frames()
    frames["UP0"] = frames["UP0"].drop(index=250)
    panel = score_panel(frames)
    day = pd.Timestamp(frames["UP1"]["time"].iloc[250]).normalize()
    assert np.isnan(panel.loc[day, "UP0"])
    assert breadth_snapshot(panel, day).scored == 6


def test_sector_confluence_ranks_and_drops_small_sectors() -> None:
    panel = score_panel(_frames())
    sectors = {"UP0": "Up", "UP1": "Up", "UP2": "Up", "UP3": "Up",
               "DN0": "Down", "DN1": "Down", "DN2": "Down"}
    sc = sector_confluence(panel, sectors)
    assert list(sc["sector"]) == ["Up", "Down"]
    assert list(sc["rank"]) == [1, 2]
    sc_small = sector_confluence(panel, {"UP0": "Up", "UP1": "Up"})
    assert sc_small.empty


def test_bands() -> None:
    assert breadth_band(75) == "broad participation"
    assert breadth_band(45) == "mixed participation"
    assert breadth_band(25) == "narrow participation"
    assert breadth_band(3) == "few qualifying setups"
