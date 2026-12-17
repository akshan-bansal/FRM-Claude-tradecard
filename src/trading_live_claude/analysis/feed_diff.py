"""Diff two daily-bar feeds for the same symbol: coverage, closes, returns, ranges and adjustment drift.

Every walk-forward parameter, backtest and calibration was fitted on Questrade bars, and equities now trade on
IB, so this answers whether those numbers transfer. It reads two sets of bars and judges nothing: a constant
price offset is harmless to a strategy, differing returns are not, and the thresholds it counts against are
the caller's to read. Pure functions over DataFrames; ``scripts/feed_diff.py`` does the loading and the report.

Frames carry ``time``, ``open``, ``high``, ``low``, ``close`` (``volume`` is ignored). Bars are matched on the
calendar date, so a feed that stamps a daily bar at midnight UTC and one that stamps it at the close still meet.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..venues import venue_for

OVER_BPS = 10.0          # a close counts as "over" when the feeds differ by more than this
_COLS = ("open", "high", "low", "close")


def cached_bars(cache_dir: Path, symbol: str, interval: str = "1d") -> pd.DataFrame:
    """Every shard cached for ``symbol`` (dots and slashes become underscores in the file name), merged.

    A later shard wins where two overlap. Empty when nothing is cached, so the caller reports a gap rather than
    a zero."""
    safe = symbol.replace(".", "_").replace("/", "_")
    frames = []
    for path in sorted(cache_dir.glob(f"{safe}_{interval}_*.parquet")):
        try:
            frames.append(pd.read_parquet(path))
        except Exception:                      # a truncated shard is a gap, not a crash
            continue
    if not frames:
        return pd.DataFrame(columns=["time", *_COLS])
    return pd.concat(frames, ignore_index=True)


def _by_date(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.assign(date=pd.Series(dtype="datetime64[ns]")).set_index("date")
    out = df.copy()
    out["date"] = pd.to_datetime(out["time"], utc=True).dt.tz_localize(None).dt.normalize()
    return out.drop_duplicates("date", keep="last").sort_values("date").set_index("date")[list(_COLS)]


def _bps(a: pd.Series, b: pd.Series) -> pd.Series:
    return (b - a) / a * 1e4


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    """One symbol's row. ``a`` is the reference feed (Questrade), ``b`` the one being checked (IB)."""
    A, B = _by_date(a), _by_date(b)
    row: dict[str, Any] = {"bars_a": len(A), "bars_b": len(B)}
    for tag, f in (("a", A), ("b", B)):
        row[f"first_{tag}"] = f.index.min().date().isoformat() if len(f) else None
        row[f"last_{tag}"] = f.index.max().date().isoformat() if len(f) else None
    both = A.index.intersection(B.index)
    row["overlap"] = len(both)
    if len(both) == 0:
        return row
    lo, hi = both.min(), both.max()
    # Missing sessions are judged inside the overlap window only: a feed that starts later is not "missing" bars.
    wa, wb = A.loc[lo:hi], B.loc[lo:hi]
    row["only_a"] = len(wa.index.difference(wb.index))
    row["only_b"] = len(wb.index.difference(wa.index))
    ca, cb = A.loc[both, "close"], B.loc[both, "close"]
    d = _bps(ca, cb)
    row.update(close_offset_bps=float(d.median()), close_mean_abs_bps=float(d.abs().mean()),
               close_max_abs_bps=float(d.abs().max()), close_over=int((d.abs() > OVER_BPS).sum()))
    ra, rb = ca.pct_change().dropna(), cb.pct_change().dropna()
    common = ra.index.intersection(rb.index)
    if len(common) > 2:
        rd = (rb.loc[common] - ra.loc[common]) * 1e4
        row.update(return_corr=float(np.corrcoef(ra.loc[common], rb.loc[common])[0, 1]),
                   return_diff_std_bps=float(rd.std()), return_diff_max_abs_bps=float(rd.abs().max()))
    for col in ("open", "high", "low"):
        row[f"{col}_mean_abs_bps"] = float(_bps(A.loc[both, col], B.loc[both, col]).abs().mean())
    row["range_a_pct"] = float(((A.loc[both, "high"] - A.loc[both, "low"]) / ca).mean() * 100)
    row["range_b_pct"] = float(((B.loc[both, "high"] - B.loc[both, "low"]) / cb).mean() * 100)
    # Dividend or split adjustment differences show up as a ratio that drifts across the window, not an offset.
    ratio = (cb / ca)
    n = max(len(ratio) // 5, 1)
    row["adjustment_drift_bps"] = float((ratio.iloc[-n:].median() / ratio.iloc[:n].median() - 1) * 1e4)
    return row


def group_of(symbol: str) -> str:
    """TSX is reported apart from US: currency, listing venue and tape differ, so a surprise is likelier there."""
    code = venue_for(symbol)[0].code
    return {"US": "US", "TSX": "TSX", "TSXV": "TSX"}.get(code, code)


def summarise(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Median of each metric per group, over symbols that overlapped."""
    df = pd.DataFrame(rows)
    if df.empty or "close_mean_abs_bps" not in df:
        return pd.DataFrame()
    df = df[df["overlap"] > 0]
    metrics = [c for c in ("overlap", "only_a", "only_b", "close_offset_bps", "close_mean_abs_bps", "close_over",
                           "return_corr", "return_diff_std_bps", "high_mean_abs_bps", "low_mean_abs_bps",
                           "adjustment_drift_bps") if c in df]
    return df.groupby("group")[metrics].median().round(3)
