"""Hierarchical Risk Parity (López de Prado, 2016) and the baselines it is judged against.

Mean-variance weights need the inverse covariance matrix. A sample covariance of correlated assets
is close to singular, and inverting it amplifies estimation noise into extreme, unstable weights.
HRP never inverts anything:

1. **Tree clustering.** Correlation becomes the distance ``d = sqrt((1 - rho) / 2)`` (a metric),
   and the assets are merged agglomeratively (single linkage by default, as in the paper).
2. **Quasi-diagonalisation.** The leaves of the tree are read off in order, so correlated assets
   sit next to each other.
3. **Recursive bisection.** The ordered list is split in halves, top-down. Each half receives risk
   in inverse proportion to its inverse-variance cluster variance.

The weights are long-only, sum to 1, and need no expected-return vector.

Two extensions over the paper, both opt-in:

* ``denoise=True`` runs the correlation through the repo's Marchenko-Pastur filter
  (:func:`trading_live_claude.analysis.rmt.denoise_correlation`) before clustering and rebuilds
  the covariance from it. With few observations per asset this is where most of HRP's remaining
  instability comes from (QuantMedia's "HRP drift anatomy" note attributes it to the correlation
  estimate, not to the tree).
* ``linkage`` accepts ``"single"``, ``"average"`` or ``"complete"``. A different tree gives
  different weights. That is a modelling choice and is recorded in :class:`HRPResult`.

Baselines (:func:`min_variance_weights`, :func:`inverse_volatility_weights`) and
:func:`portfolio_stats` exist so that ``trading hrp`` can show HRP beside them on the same window.
Comparing against an unregularised optimiser alone would overstate HRP's case, so the min-variance
baseline takes a shrinkage intensity.

Contract: weights in, weights out. Nothing here sizes an order or touches a gate. The live book is
still sized by :class:`~trading_live_claude.portfolio.allocator.PortfolioAllocator` and the Router.
Implementation is this repo's own (no scipy in the core install). It was checked against
QuantMedia's MIT reference (``hierarchical-risk-parity/hrp.py``): same ordering and weights on
shared inputs (``tests/test_hrp.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

Linkage = Literal["single", "average", "complete"]
FloatArray = npt.NDArray[np.float64]

__all__ = [
    "HRPResult",
    "correlation_distance",
    "hrp_weights",
    "inverse_volatility_weights",
    "linkage_order",
    "min_variance_weights",
    "portfolio_stats",
    "recursive_bisection",
]


def correlation_distance(corr: FloatArray) -> FloatArray:
    """``sqrt((1 - rho) / 2)``: 0 for identical assets, 1 for perfectly opposite ones."""
    d = np.sqrt(np.clip(0.5 * (1.0 - np.asarray(corr, dtype=float)), 0.0, 1.0))
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    return d


def linkage_order(dist: FloatArray, method: Linkage = "single") -> list[int]:
    """Leaf order of the agglomerative tree over ``dist`` (the quasi-diagonal order).

    Plain O(n^3) agglomeration with Lance-Williams updates; universes here are tens to a few
    hundred names. Ties merge the lowest-indexed pair first, so the order is deterministic.
    Each cluster's leaves are listed left (earlier-formed or lower index) then right, the same
    convention as scipy's linkage matrix walked by López de Prado's ``getQuasiDiag``.
    """
    n = dist.shape[0]
    if n == 0:
        return []
    if method not in ("single", "average", "complete"):
        raise ValueError(f"unknown linkage {method!r}")
    d = np.array(dist, dtype=float, copy=True)
    np.fill_diagonal(d, np.inf)
    # Each active slot holds (cluster id as scipy would number it, leaves in order, size).
    ids = list(range(n))
    leaves: list[list[int]] = [[i] for i in range(n)]
    size = [1] * n
    active = list(range(n))
    next_id = n
    while len(active) > 1:
        sub = d[np.ix_(active, active)]
        flat = int(np.argmin(sub))
        a_pos, b_pos = divmod(flat, len(active))
        a, b = active[a_pos], active[b_pos]
        # scipy lists the lower cluster id first.
        if ids[a] > ids[b]:
            a, b = b, a
        merged = leaves[a] + leaves[b]
        for k in active:
            if k in (a, b):
                continue
            if method == "single":
                v = min(d[a, k], d[b, k])
            elif method == "complete":
                v = max(d[a, k], d[b, k])
            else:
                v = (size[a] * d[a, k] + size[b] * d[b, k]) / (size[a] + size[b])
            d[a, k] = d[k, a] = v
        leaves[a], size[a], ids[a] = merged, size[a] + size[b], next_id
        next_id += 1
        d[b, :] = d[:, b] = np.inf
        active.remove(b)
    return leaves[active[0]]


def _ivp(cov: FloatArray) -> FloatArray:
    iv = 1.0 / np.diag(cov)
    out: FloatArray = iv / iv.sum()
    return out


def _cluster_var(cov: FloatArray, idx: list[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    w = _ivp(sub)
    return float(w @ sub @ w)


def recursive_bisection(cov: FloatArray, order: list[int]) -> FloatArray:
    """Top-down halving of ``order``; each half gets risk inversely to its cluster variance."""
    w = np.ones(cov.shape[0])
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters if len(c) > 1
                    for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for i in range(0, len(clusters), 2):
            left, right = clusters[i], clusters[i + 1]
            vl, vr = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1.0 - vl / (vl + vr)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
    return w


@dataclass(frozen=True)
class HRPResult:
    weights: pd.Series  # indexed by asset, sums to 1, long-only
    order: list[str]  # quasi-diagonal order
    linkage: str
    denoised: bool
    n_obs: int
    notes: list[str] = field(default_factory=list)


def hrp_weights(returns: pd.DataFrame, *, linkage: Linkage = "single",
                denoise: bool = False) -> HRPResult:
    """HRP weights from a returns panel (one column per asset, rows aligned, no NaN).

    Raises on fewer than 2 assets, NaN, or a zero-variance column (its correlation is undefined,
    and the error says which column rather than failing inside the clustering).
    """
    if returns.shape[1] < 2:
        raise ValueError("HRP needs at least 2 assets")
    if returns.isna().to_numpy().any():
        raise ValueError("returns contain NaN; align or drop before calling")
    flat = [str(c) for c, v in returns.var().items() if not v > 0]
    if flat:
        raise ValueError(f"zero-variance column(s) {flat}: drop them before calling")
    cov = returns.cov().to_numpy(dtype=float)
    corr = returns.corr().to_numpy(dtype=float)
    notes: list[str] = []
    n_obs = len(returns)
    if denoise:
        from ..analysis.rmt import denoise_correlation

        if n_obs <= returns.shape[1]:
            notes.append(f"denoise skipped: {n_obs} observations for {returns.shape[1]} assets")
        else:
            corr = denoise_correlation(corr, n_obs).clean_corr
            sd = np.sqrt(np.diag(cov))
            cov = corr * np.outer(sd, sd)
    order = linkage_order(correlation_distance(corr), linkage)
    w = recursive_bisection(cov, order)
    cols = list(returns.columns)
    return HRPResult(
        weights=pd.Series(w, index=cols, dtype=float),
        order=[str(cols[i]) for i in order],
        linkage=linkage,
        denoised=denoise and not notes,
        n_obs=n_obs,
        notes=notes,
    )


def inverse_volatility_weights(returns: pd.DataFrame) -> pd.Series:
    """``1 / sigma`` weights, normalised: the correlation-blind baseline."""
    iv = 1.0 / returns.std()
    out: pd.Series = iv / iv.sum()
    return out


def min_variance_weights(returns: pd.DataFrame, *, shrinkage: float = 0.0,
                         long_only: bool = False) -> pd.Series:
    """``S^-1 1 / (1' S^-1 1)`` with ``S`` shrunk toward its diagonal by ``shrinkage`` in [0, 1].

    Uses a pseudo-inverse so a singular sample covariance still yields an answer (an unstable one,
    which is the point of the comparison). ``long_only`` clips shorts and renormalises.
    """
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")
    cov = returns.cov().to_numpy(dtype=float)
    if shrinkage:
        cov = (1.0 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov))
    w = np.linalg.pinv(cov) @ np.ones(cov.shape[0])
    w = w / w.sum()
    if long_only:
        w = np.clip(w, 0.0, None)
        w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
    return pd.Series(w, index=returns.columns, dtype=float)


def portfolio_stats(weights: pd.Series, returns: pd.DataFrame,
                    periods_per_year: int = 252) -> dict[str, float]:
    """Realised statistics of a fixed weight vector held over ``returns`` (no rebalancing cost)."""
    w = weights.reindex(returns.columns).fillna(0.0).to_numpy(dtype=float)
    port = returns.to_numpy(dtype=float) @ w
    vol = float(np.std(port, ddof=1) * np.sqrt(periods_per_year))
    mean = float(np.mean(port) * periods_per_year)
    equity = np.cumprod(1.0 + port)
    dd = float((equity / np.maximum.accumulate(equity) - 1.0).min())
    hhi = float(np.sum(w**2))
    return {
        "annual_return": mean,
        "annual_vol": vol,
        "sharpe": mean / vol if vol > 0 else float("nan"),
        "max_drawdown": dd,
        "max_weight": float(w.max()),
        "short_weight": float(w[w < 0].sum()),
        "n_effective": 1.0 / hhi if hhi > 0 else 0.0,
    }
