"""Signal breadth and sector confluence across a universe, rebuilt point-in-time.

Two cross-sectional readings of the 30-check confluence score (``signals.confluence``), after
QuantMedia's Signal Breadth and Sector Confluence indices:

* **Breadth**: the share of scored names whose score is at or above the threshold on a date.
  The denominator is the names actually scored that date (enough history, a bar that day), not
  the nominal universe, so a data gap shrinks the base instead of reading as a bearish name.
* **Sector confluence**: mean score and breadth per sector, ranked by mean score with breadth
  breaking ties. Sectors with fewer than ``min_sector_size`` scored names are left out: an
  average of two names is an anecdote.

Where QuantMedia's series accrues one row per daily run and cannot be backfilled, these are
computed from each name's per-bar score, so the whole history is available on the first run and
any past date can be audited. The score at bar t reads bars up to t only.

Bands follow the source (60 / 40 / 20 percent). They describe participation; they are not a
regime model and nothing in the order path reads them. ``models.regime`` remains the regime gate.

Contract, same as the rest of ``analysis``: a ruler. No I/O, no orders.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..signals.confluence import DEFAULT_THRESHOLD, MIN_BARS, N_CHECKS, confluence_score

BREADTH_BANDS: tuple[tuple[float, str], ...] = (
    (60.0, "broad participation"),
    (40.0, "mixed participation"),
    (20.0, "narrow participation"),
    (0.0, "few qualifying setups"),
)
MIN_SECTOR_SIZE = 3

__all__ = [
    "BREADTH_BANDS",
    "BreadthReading",
    "breadth_band",
    "breadth_series",
    "breadth_snapshot",
    "score_panel",
    "sector_confluence",
    "universe_breadth",
]


def breadth_band(breadth_pct: float) -> str:
    for floor, label in BREADTH_BANDS:
        if breadth_pct >= floor:
            return label
    return "unknown"


def score_panel(frames: Mapping[str, pd.DataFrame], *, min_bars: int = MIN_BARS) -> pd.DataFrame:
    """Date x symbol confluence scores. Each frame needs ``time`` plus OHLCV columns.

    Dates are the bar's calendar day (UTC), so names from venues with different session clocks
    land on the same row. A symbol with no bar on a date is NaN there, not carried forward.
    """
    cols: dict[str, pd.Series] = {}
    for sym, df in frames.items():
        if df.empty or "time" not in df.columns:
            continue
        s = confluence_score(df.reset_index(drop=True), min_bars=min_bars)
        day = pd.to_datetime(df["time"].to_numpy(), utc=True).normalize()
        cols[sym] = pd.Series(s.to_numpy(), index=day).groupby(level=0).last()
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index()


def breadth_series(panel: pd.DataFrame, *, threshold: int = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Per date: names scored, names at/above ``threshold``, breadth percent, mean and median score."""
    scored = panel.notna().sum(axis=1)
    hits = (panel >= threshold).sum(axis=1)
    out = pd.DataFrame({
        "scored": scored,
        "at_threshold": hits,
        "breadth_pct": 100.0 * hits / scored.where(scored > 0),
        "mean_score": panel.mean(axis=1),
        "median_score": panel.median(axis=1),
    })
    return out[out["scored"] > 0]


def universe_breadth(frames: Mapping[str, pd.DataFrame], *, threshold: int = DEFAULT_THRESHOLD,
                     min_bars: int = MIN_BARS, min_scored: int = 5) -> pd.Series:
    """Daily breadth percent of a universe, the input ``models.regime`` takes for its breadth gate.

    Dates with fewer than ``min_scored`` names scored are left out: a percentage of three names
    swings 33 points on one of them.
    """
    panel = score_panel(frames, min_bars=min_bars)
    if panel.empty:
        return pd.Series(dtype=float, name="breadth_pct")
    s = breadth_series(panel, threshold=threshold)
    return s.loc[s["scored"] >= min_scored, "breadth_pct"].rename("breadth_pct")


@dataclass(frozen=True)
class BreadthReading:
    date: pd.Timestamp
    scored: int
    at_threshold: int
    breadth_pct: float
    band: str
    mean_score: float
    median_score: float
    score_std: float
    distribution: dict[str, int]  # 5-wide score bands, "0-4" .. "30-30"
    threshold: int


def breadth_snapshot(panel: pd.DataFrame, date: pd.Timestamp | None = None, *,
                     threshold: int = DEFAULT_THRESHOLD) -> BreadthReading:
    """The breadth reading on ``date`` (default: the last date with any score)."""
    row = _row(panel, date)
    s = row.dropna()
    if s.empty:
        raise ValueError("no scored names on that date")
    n, hits = int(s.size), int((s >= threshold).sum())
    pct = 100.0 * hits / n
    dist = {f"{lo}-{min(lo + 4, N_CHECKS)}": int(((s >= lo) & (s <= lo + 4)).sum())
            for lo in range(0, N_CHECKS + 1, 5)}
    return BreadthReading(
        date=pd.Timestamp(row.name), scored=n, at_threshold=hits, breadth_pct=pct,
        band=breadth_band(pct), mean_score=float(s.mean()), median_score=float(s.median()),
        score_std=float(s.std(ddof=0)), distribution=dist, threshold=threshold,
    )


def sector_confluence(panel: pd.DataFrame, sectors: Mapping[str, str],
                      date: pd.Timestamp | None = None, *, threshold: int = DEFAULT_THRESHOLD,
                      min_sector_size: int = MIN_SECTOR_SIZE) -> pd.DataFrame:
    """Per-sector mean score, breadth and top name on ``date``; ranked, best first.

    Names without a sector in ``sectors`` (or with an empty one) are left out, never pooled into an
    "other" bucket that would read as a sector.
    """
    s = _row(panel, date).dropna()
    rows = []
    by: dict[str, list[str]] = {}
    for sym in s.index:
        sec = sectors.get(str(sym), "")
        if sec:
            by.setdefault(sec, []).append(str(sym))
    for sec, names in by.items():
        if len(names) < min_sector_size:
            continue
        sc = s[names]
        rows.append({
            "sector": sec,
            "scored": len(names),
            "at_threshold": int((sc >= threshold).sum()),
            "breadth_pct": 100.0 * float((sc >= threshold).mean()),
            "mean_score": float(sc.mean()),
            "median_score": float(sc.median()),
            "top_symbol": str(sc.idxmax()),
            "top_score": float(sc.max()),
        })
    if not rows:
        return pd.DataFrame(columns=["sector", "scored", "at_threshold", "breadth_pct", "mean_score",
                                     "median_score", "top_symbol", "top_score", "rank"])
    out = pd.DataFrame(rows).sort_values(["mean_score", "breadth_pct"], ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    return out.reset_index(drop=True)


def _row(panel: pd.DataFrame, date: pd.Timestamp | None) -> pd.Series:
    if panel.empty:
        raise ValueError("empty score panel")
    if date is None:
        has = panel.notna().any(axis=1)
        if not has.any():
            raise ValueError("no scored names in the panel")
        return panel.loc[has[has].index[-1]]
    ts = pd.Timestamp(date)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return panel.loc[ts.normalize()]
