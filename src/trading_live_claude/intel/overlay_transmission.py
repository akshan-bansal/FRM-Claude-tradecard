"""How an overlay class-scalar change spreads to the other asset classes over time.

A *transmission* here (user's definition, 2026-12-13) is a change in one class's overlay scalar followed,
after some lag, by a change in another class's scalar. Lags are weighted with the confirmed kernel in
:mod:`trading_live_claude.models.transmission`: inverse-log decay of lag in the TARGET class's own
resolution, which is proportionate to that class's time horizon (ns for 0DTE, ms for long expiry).

For each ordered pair (source A, target B), each source move dA_k gets a response: the kernel-discounted
sum of B's moves strictly LATER within the window (``0 < lag <= max_lag``). T is the slope of response on
source move::

    R_k = sum_j w_B(t_j - t_k) * dB_j            T(A -> B) = sum_k dA_k * R_k  /  sum_k dA_k ** 2

So a target that reliably repeats half the source's move one hour later has T = 0.5 * w_B(1 h). T > 0 means
B tends to follow A in the same direction; ``n_sources`` and ``n_pairs`` say how much evidence is behind it.

What this can and cannot say (read before using a number):

* All classes are computed from ONE snapshot at the same instant (``RiskOverlay.evaluate``), so changes
  at the same timestamp are mechanical, not transmission. They are excluded from T and reported apart
  as ``coincident_share``. A lagged T is therefore the snapshot's own dynamics as each class reads them
  (for example energy stress building after a conflict spike), not a causal channel between markets.
* The journal is written at the overlay refresh cadence (900 s by default). The ns/ms resolutions are
  model settings; at that cadence they still rank classes (a fine-resolution class discounts a 15-minute
  lag harder than a coarse one) but nothing finer than the cadence is observed.
* Below ``MIN_SOURCE_CHANGES`` source changes a pair returns ``T = None``: data-first, no fake precision.
* Advisory only. Nothing here reads or changes a gate, a size or an order.

Class horizons are assumptions (see ``CLASS_HORIZON_S``); pass your own to replace them.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.transmission import YEAR_S, transmission_weight
from .overlay import OVERLAY_CLASSES

DAY_S = 86_400.0

# ASSUMED horizon per overlay class, in seconds. Replace with measured holding periods / expiries.
CLASS_HORIZON_S: Mapping[str, float] = {
    "equity": YEAR_S,              # long horizon -> 1 ms resolution
    "fixed_income": 10 * YEAR_S,   # long expiry  -> 1 ms (clipped)
    "precious_metals": YEAR_S,
    "future": 30 * DAY_S,          # front-month roll
    "commodity": 30 * DAY_S,
    "fx": 2 * DAY_S,               # spot settlement
    "crypto": 7 * DAY_S,           # perpetuals; holding period, not an expiry
}

MIN_SOURCE_CHANGES = 8      # same bar as intel.history.MIN_HISTORY
CHANGE_EPS = 1e-9           # a scalar move smaller than this is no change
DEFAULT_MAX_LAG_S = 2 * DAY_S


@dataclass(frozen=True)
class PairTransmission:
    source: str
    target: str
    T: float | None             # kernel-weighted slope; None when evidence is below the bar
    n_sources: int              # source changes with at least one later target change in the window
    n_pairs: int                # (source change, later target change) pairs used
    mean_weight: float          # average kernel weight of those pairs, in (0, 1]
    coincident_share: float     # share of source changes where the target moved at the SAME read


def class_scalars(journal: pd.DataFrame) -> pd.DataFrame:
    """``scalar_<class>`` columns of ``intel.history.load_journal`` output, renamed to class names."""
    cols = [c for c in journal.columns if str(c).startswith("scalar_")]
    out = journal[cols].rename(columns=lambda c: str(c)[len("scalar_"):])
    return out.sort_index()


def _changes(series: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times in seconds, deltas, all-read times) for the non-zero moves of one class."""
    s = series.dropna()
    if isinstance(s.index, pd.DatetimeIndex):        # unit-safe: pandas may store s, ms, us or ns
        t_all = ((s.index - pd.Timestamp(0, tz=s.index.tz)) / pd.Timedelta(seconds=1)).to_numpy(np.float64)
    else:
        t_all = s.index.to_numpy(np.float64)
    d = np.diff(s.to_numpy(float))
    t = t_all[1:]
    moved = np.abs(d) > CHANGE_EPS
    return t[moved], d[moved], t_all


def pair_transmission(scalars: pd.DataFrame, source: str, target: str, *,
                      horizon_s: Mapping[str, float] = CLASS_HORIZON_S,
                      max_lag_s: float = DEFAULT_MAX_LAG_S) -> PairTransmission:
    ts, ds, _ = _changes(scalars[source])
    tt, dt, _ = _changes(scalars[target])
    h = float(horizon_s[target])
    num = den = wsum = 0.0
    n_pairs = 0
    used_sources = 0
    coincident = 0
    for t0, d0 in zip(ts, ds, strict=True):
        if np.any(np.abs(tt - t0) < 1e-6):
            coincident += 1
        lag = tt - t0
        sel = (lag > 1e-6) & (lag <= max_lag_s)
        if not sel.any():
            continue
        w = np.asarray(transmission_weight(lag[sel], h))
        num += d0 * float(np.sum(w * dt[sel]))
        den += d0 * d0
        wsum += float(np.sum(w))
        n_pairs += int(sel.sum())
        used_sources += 1
    enough = used_sources >= MIN_SOURCE_CHANGES and den > 0
    return PairTransmission(
        source=source, target=target, T=(num / den) if enough else None,
        n_sources=used_sources, n_pairs=n_pairs, mean_weight=(wsum / n_pairs) if n_pairs else 0.0,
        coincident_share=(coincident / len(ts)) if len(ts) else 0.0,
    )


def transmission_matrix(scalars: pd.DataFrame, *, horizon_s: Mapping[str, float] = CLASS_HORIZON_S,
                        max_lag_s: float = DEFAULT_MAX_LAG_S,
                        classes: tuple[str, ...] | None = None) -> list[PairTransmission]:
    """Every ordered pair of classes present in ``scalars`` (source != target)."""
    present = [c for c in (classes or OVERLAY_CLASSES) if c in scalars.columns and c in horizon_s]
    return [pair_transmission(scalars, a, b, horizon_s=horizon_s, max_lag_s=max_lag_s)
            for a in present for b in present if a != b]


def from_journal(path: str | Path | None = None, **kw: object) -> list[PairTransmission]:
    """Load the overlay journal (degraded reads dropped) and estimate every pair."""
    from .history import load_journal

    df = load_journal(path)
    if df.empty:
        return []
    return transmission_matrix(class_scalars(df), **kw)  # type: ignore[arg-type]
