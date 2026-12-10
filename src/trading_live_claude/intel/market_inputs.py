"""Shadow market inputs: VIX term structure, credit ratios, correlation concentration. NOT WIRED INTO ANY GATE.

Three readings the thesis layer may one day weigh. Today they are only computed and journaled; no gate reads them and
they trim no size. This module is pure: closes in, readings out, no I/O and no broker call.

* ``vix_term`` is the VIX / VIX3M ratio of the latest common close, with its percentile among the last ``year`` ratios.
  Above 1 the curve is inverted (near-term fear priced over the three-month), the classic stress shape.
* ``hyg_ief_z`` and ``lqd_ief_z`` are z-scores of the log price ratio of a credit ETF over treasuries (IEF), against
  the mean and standard deviation of the last ``year`` ratios, the latest included. A falling ratio means credit is
  underperforming duration: spreads widening, read from prices alone.
* ``corr_lambda1`` is the largest eigenvalue of the watchlist's daily-return correlation matrix divided by the number
  of names (``lambda1 / N``), over the last ``window`` returns, with its percentile among the last ``year`` windows
  measured on the same names. Near ``1/N`` the names move independently; near 1 one factor drives them all, so a
  basket is diversified on paper only.

Rules:

* **Nothing is imputed.** A missing or unusable series gives a reading with ``value=None`` and a ``reason``. A
  percentile or z-score needs a full trailing ``year`` of observations; short of it the percentile is ``None`` (the
  level still stands) and the z-score is missing.
* **Percentiles** are the share of the trailing observations at or below the latest, the latest included, so the
  highest reading of the year is 1.0.
* **Correlation names** are drawn from one calendar: the dates on which at least half the names have a close. A name
  missing a close on any date of the latest window is dropped, not filled; so is a name whose price did not move. The
  reading needs ``min_names`` names left and more returns than names (``window > N``), or it is missing. A past window
  in which a kept name has a gap is skipped, not filled, and the history walks further back to replace it.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

YEAR = 252                 # trailing observations behind every percentile and z-score
CORR_WINDOW = 20           # daily returns in one correlation matrix
MIN_NAMES = 3              # fewest names a correlation reading is taken on

INPUT_NAMES = ("vix_term", "hyg_ief_z", "lqd_ief_z", "corr_lambda1")


@dataclass(frozen=True)
class MarketInput:
    """One shadow reading. ``value is None`` means missing, and ``reason`` says why; on a reading that
    stands, ``reason`` says why its ``percentile`` is missing, if it is."""

    name: str
    value: float | None
    percentile: float | None = None     # trailing-year rank of ``value`` (vix_term, corr_lambda1)
    as_of: str | None = None            # ISO date of the last close the reading used
    history: int = 0                    # trailing observations behind the percentile or z-score
    detail: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""

    @property
    def missing(self) -> bool:
        return self.value is None

    @classmethod
    def unavailable(cls, name: str, reason: str) -> MarketInput:
        return cls(name=name, value=None, reason=reason)

    def to_row(self) -> dict[str, Any]:
        """The journal form: plain JSON types, every field present."""
        return {"value": self.value, "percentile": self.percentile, "as_of": self.as_of,
                "history": self.history, "detail": dict(self.detail), "reason": self.reason}


def _clean(s: pd.Series | None) -> pd.Series:
    """Finite positive closes, one per date, oldest first."""
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    out = pd.to_numeric(s, errors="coerce").astype(float)
    out.index = pd.to_datetime(out.index).normalize()
    out = out[np.isfinite(out.to_numpy()) & (out.to_numpy() > 0)]
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def _iso(ts: Any) -> str:
    return str(pd.Timestamp(ts).date().isoformat())


def _percentile(window: np.ndarray, latest: float) -> float:
    return float(np.mean(window <= latest))


def vix_term(vix: pd.Series | None, vix3m: pd.Series | None, *, year: int = YEAR) -> MarketInput:
    """VIX / VIX3M on the latest common close, ranked among the last ``year`` common closes."""
    a, b = _clean(vix), _clean(vix3m)
    if a.empty or b.empty:
        which = " and ".join(n for n, s in (("VIX", a), ("VIX3M", b)) if s.empty)
        return MarketInput.unavailable("vix_term", f"no {which} closes")
    joined = pd.concat([a.rename("vix"), b.rename("vix3m")], axis=1, join="inner")
    if joined.empty:
        return MarketInput.unavailable("vix_term", "VIX and VIX3M share no close date")
    ratio = joined["vix"] / joined["vix3m"]
    latest = float(ratio.iloc[-1])
    trail = ratio.iloc[-year:].to_numpy()
    full = len(trail) >= year
    return MarketInput(
        name="vix_term", value=latest, percentile=_percentile(trail, latest) if full else None,
        as_of=_iso(ratio.index[-1]), history=len(trail),
        detail={"vix": float(joined["vix"].iloc[-1]), "vix3m": float(joined["vix3m"].iloc[-1])},
        reason="" if full else f"percentile needs {year} common closes, have {len(trail)}",
    )


def credit_z(name: str, risky: pd.Series | None, safe: pd.Series | None, *,
             risky_label: str, safe_label: str = "IEF", year: int = YEAR) -> MarketInput:
    """z-score of log(risky / safe) on the latest common close against the last ``year`` ratios."""
    a, b = _clean(risky), _clean(safe)
    if a.empty or b.empty:
        which = " and ".join(n for n, s in ((risky_label, a), (safe_label, b)) if s.empty)
        return MarketInput.unavailable(name, f"no {which} closes")
    joined = pd.concat([a.rename("risky"), b.rename("safe")], axis=1, join="inner")
    log_ratio = np.log(joined["risky"] / joined["safe"])
    if len(log_ratio) < year:
        return MarketInput(name=name, value=None, history=len(log_ratio),
                           as_of=_iso(log_ratio.index[-1]) if len(log_ratio) else None,
                           reason=f"z-score needs {year} common closes, have {len(log_ratio)}")
    trail = log_ratio.iloc[-year:].to_numpy()
    mean, std = float(trail.mean()), float(trail.std(ddof=1))
    latest = float(trail[-1])
    detail = {"ratio": math.exp(latest), "mean_ratio": math.exp(mean), "log_std": std,
              risky_label.lower(): float(joined["risky"].iloc[-1]),
              safe_label.lower(): float(joined["safe"].iloc[-1])}
    if not std > 0:
        return MarketInput(name=name, value=None, as_of=_iso(log_ratio.index[-1]), history=year,
                           detail=detail, reason="the ratio did not move over the year")
    return MarketInput(name=name, value=(latest - mean) / std, as_of=_iso(log_ratio.index[-1]),
                       history=year, detail=detail)


def _lambda1_share(returns: np.ndarray) -> float:
    """Largest eigenvalue of the correlation of ``returns`` (T x N), over N."""
    corr = np.corrcoef(returns, rowvar=False)
    lam = np.linalg.eigvalsh((corr + corr.T) / 2.0)
    return float(lam[-1]) / int(returns.shape[1])


def corr_lambda1(closes: Mapping[str, pd.Series | None], *, window: int = CORR_WINDOW, year: int = YEAR,
                 min_names: int = MIN_NAMES) -> MarketInput:
    """``lambda1 / N`` of the watchlist's last ``window`` daily log returns, ranked among ``year`` past windows."""
    series = {sym: s for sym, s in ((sym, _clean(raw)) for sym, raw in closes.items()) if not s.empty}
    absent = sorted(set(closes) - set(series))
    if len(series) < min_names:
        return MarketInput.unavailable(
            "corr_lambda1", f"{len(series)} names have closes, need {min_names}")
    panel = pd.concat(series, axis=1, join="outer", sort=True)
    calendar = panel[panel.notna().sum(axis=1) * 2 >= panel.shape[1]]
    if len(calendar) < window + 1:
        return MarketInput.unavailable(
            "corr_lambda1", f"{len(calendar)} shared closes, need {window + 1} for {window} returns")
    last = calendar.iloc[-(window + 1):]
    gapped = sorted(c for c in last.columns if last[c].isna().any())
    logret = np.log(last.drop(columns=gapped)).diff().iloc[1:]
    flat = sorted(c for c in logret.columns if not float(logret[c].std(ddof=1)) > 0)
    kept = [c for c in logret.columns if c not in flat]
    detail: dict[str, Any] = {"names": kept, "dropped_gaps": gapped, "dropped_flat": flat,
                              "no_closes": absent, "window": window}
    as_of = _iso(calendar.index[-1])
    n = len(kept)
    if n < min_names:
        return MarketInput(name="corr_lambda1", value=None, as_of=as_of, detail=detail,
                           reason=f"{n} names with a full {window}-return window, need {min_names}")
    if window <= n:
        return MarketInput(name="corr_lambda1", value=None, as_of=as_of, detail=detail,
                           reason=f"{window} returns for {n} names: need more returns than names")
    latest = _lambda1_share(logret[kept].to_numpy())
    detail["one_over_n"] = 1.0 / n

    # Trailing windows on the same names and calendar, newest first, skipping any with a gap.
    closes_kept = calendar[kept].to_numpy()
    shares: list[float] = []
    end = len(calendar)
    while end >= window + 1 and len(shares) < year:
        block = closes_kept[end - window - 1:end]
        end -= 1
        if np.isnan(block).any():
            continue
        rets = np.diff(np.log(block), axis=0)
        if not (rets.std(axis=0, ddof=1) > 0).all():
            continue
        shares.append(_lambda1_share(rets))
    full = len(shares) >= year
    return MarketInput(
        name="corr_lambda1", value=latest,
        percentile=_percentile(np.asarray(shares), latest) if full else None,
        as_of=as_of, history=len(shares), detail=detail,
        reason="" if full else f"percentile needs {year} measured windows, have {len(shares)}",
    )


def compute_market_inputs(
    *, vix: pd.Series | None, vix3m: pd.Series | None, hyg: pd.Series | None, lqd: pd.Series | None,
    ief: pd.Series | None, watchlist: Mapping[str, pd.Series | None], year: int = YEAR,
    window: int = CORR_WINDOW, min_names: int = MIN_NAMES,
) -> dict[str, MarketInput]:
    """All four readings, keyed by :data:`INPUT_NAMES`."""
    return {
        "vix_term": vix_term(vix, vix3m, year=year),
        "hyg_ief_z": credit_z("hyg_ief_z", hyg, ief, risky_label="HYG", year=year),
        "lqd_ief_z": credit_z("lqd_ief_z", lqd, ief, risky_label="LQD", year=year),
        "corr_lambda1": corr_lambda1(watchlist, window=window, year=year, min_names=min_names),
    }
