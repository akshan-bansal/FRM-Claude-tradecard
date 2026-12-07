"""Alternative risk estimates for the heat gate.

The router's heat gate consumes a single scalar — "open risk in dollars" — and never needs
to know how it was produced. This module supplies two swappable ways to produce it, so the
gate can budget on tail risk and credit diversification without any change to its contract:

  * :func:`per_trade_risk` — how much a single position risks. The default ``"atr"`` model is
    the ATR-stop loss (``shares x stop_distance``); ``"var"`` / ``"cvar"`` instead take the
    alpha-quantile / Expected-Shortfall of the name's own returns, capturing the fat left
    tail a symmetric ATR range misses.
  * :func:`portfolio_risk` — how open positions aggregate. ``"sum"`` is the naive,
    correlation-blind total (the current behaviour); ``"corr"`` combines the per-position
    dollar risks through the correlation of their returns, ``sqrt(r' rho r)``, so two
    correlated bank positions no longer count as fully independent risk. ``"corr_mp"`` is the
    same, with the correlation first passed through the Marchenko-Pastur filter
    (:func:`denoise_for_heat`): a sample correlation from ``T`` bars on ``N`` names carries
    estimation noise that can make two unrelated positions look like they hedge each other.

Both are pure functions of the numbers/return series handed in, so they run and test with no
broker. Missing or too-short return history degrades safely to the ATR estimate / the sum.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd

from .tail import expected_shortfall, value_at_risk

RiskModel = Literal["atr", "var", "cvar"]
HeatAggregation = Literal["sum", "corr", "corr_mp"]

_MIN_OBS = 20  # returns shorter than this can't support a tail/correlation estimate


def per_trade_risk(
    shares: float,
    price: float,
    *,
    stop_distance: float | None = None,
    returns: pd.Series | None = None,
    model: RiskModel = "atr",
    alpha: float = 0.05,
) -> float:
    """Dollar risk of one position under ``model`` (see module docstring).

    Falls back to the ATR estimate when returns are missing or too short to estimate a tail.
    """
    qty = abs(float(shares))
    clean = returns.dropna() if returns is not None else None
    if model == "atr" or clean is None or len(clean) < _MIN_OBS:
        if stop_distance is None or stop_distance <= 0:
            return 0.0
        return qty * float(stop_distance)
    pct = value_at_risk(clean, alpha) if model == "var" else expected_shortfall(clean, alpha)
    return qty * abs(float(price)) * abs(float(pct))


def lead_lag_corr(frame: pd.DataFrame, lags: int = 1) -> np.ndarray:
    """Dimson lead-lag correlation on date-aligned returns, clipped and repaired to PSD.

    Venues closing hours apart put shared news in different daily bars, so same-day correlation
    understates co-movement; covariances and variances are summed over lags ``-lags..lags``.
    """
    x = frame.to_numpy(dtype=float)
    x = x - x.mean(axis=0)
    n = len(x)
    s = x.T @ x / n
    for k in range(1, lags + 1):
        c = x[k:].T @ x[:-k] / n        # c[i, j] = cov(r_i,t , r_j,t-k)
        s = s + c + c.T
    var = np.diag(s).copy()
    plain = (x * x).sum(axis=0) / n
    var = np.where(var > 0, var, plain)
    rho = s / np.sqrt(np.outer(var, var))
    rho = np.clip((rho + rho.T) / 2.0, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    w, v = np.linalg.eigh(rho)
    if w.min() < 0:
        rho = v @ np.diag(np.clip(w, 1e-8, None)) @ v.T
        d = np.sqrt(np.diag(rho))
        rho = rho / np.outer(d, d)
    return np.asarray(rho, dtype=float)


def denoise_for_heat(rho: np.ndarray, n_obs: int) -> np.ndarray:
    """Marchenko-Pastur-filtered ``rho``, or ``rho`` itself whenever the filter cannot be trusted.

    The filter needs more bars than names (``N < T``) and a finite result; anything else returns
    the raw matrix, so the opt-in ``"corr_mp"`` can only differ from ``"corr"`` when it has
    something to say. It also returns the raw matrix when no eigenvalue clears the signal threshold:
    with few names on a short window the Tracy-Widom margin can leave even a real market mode
    "inside the noise" (measured: three Kraken names on 30 bars, 24% of books), and replacing that
    with the identity would erase true correlation, which understates heat, the unsafe direction.

    Eigenvalues below the Marchenko-Pastur lower edge are kept, not flattened: they are
    near-collinear directions (an ETF and its underlying, two share classes), and flattening them
    reads a 0.99 pair as 0.65 and understates the book's open risk by about a tenth. The settings
    are pinned (``tw_sigmas=2``, ``lower_cut`` = the MP lower edge from the same fit, constant noise
    level, one-pass sigma2), so the number is reproducible.
    """
    n = int(rho.shape[0])
    if n < 2 or n_obs <= n:
        return rho
    from ..analysis.rmt import denoise_correlation, tracy_widom_scale_lower  # lazy: opt-in only
    try:
        first = denoise_correlation(rho, n_obs)           # fixes sigma2, hence the lower edge
        edge = max(first.lambda_minus - 2.0 * tracy_widom_scale_lower(n, n_obs, first.sigma2), 0.0)
        den = denoise_correlation(rho, n_obs, lower_cut=edge)
    except (ValueError, np.linalg.LinAlgError):
        return rho
    if not bool((den.eigenvalues > den.threshold).any()):
        return rho
    clean = den.clean_corr
    return clean if bool(np.isfinite(clean).all()) else rho


def portfolio_risk(
    risks: Mapping[str, float],
    returns: Mapping[str, pd.Series | None],
    *,
    method: HeatAggregation = "sum",
    alpha: float = 0.05,
    lead_lag: int = 0,
) -> float:
    """Aggregate per-position dollar ``risks`` into one open-risk number for the heat gate.

    ``"sum"`` totals them (assumes everything moves together). ``"corr"`` combines the risks
    of names with overlapping return history via ``sqrt(r' rho r)`` — crediting
    diversification — and adds any name lacking history at its standalone risk. ``"corr_mp"``
    does the same on a Marchenko-Pastur-denoised ``rho`` (see :func:`denoise_for_heat`).
    """
    positive = {s: float(r) for s, r in risks.items() if r and r > 0}
    total = sum(positive.values())
    if method == "sum" or len(positive) < 2:
        return float(total)

    cols: dict[str, pd.Series] = {}
    for s in positive:
        ser = returns.get(s)
        if ser is None:
            continue
        clean = ser.dropna()
        if len(clean) >= _MIN_OBS:
            cols[s] = clean
    if len(cols) < 2:
        return float(total)

    frame = pd.DataFrame(cols).dropna()
    if len(frame) < _MIN_OBS:
        return float(total)

    rho = lead_lag_corr(frame, lead_lag) if lead_lag > 0 else frame.corr().to_numpy()
    if method == "corr_mp":
        rho = denoise_for_heat(rho, len(frame))
    r = np.array([positive[s] for s in frame.columns], dtype=float)
    combined = float(np.sqrt(max(float(r @ rho @ r), 0.0)))
    # Names without usable history contribute their standalone risk additively.
    modeled = float(r.sum())
    return combined + max(total - modeled, 0.0)
