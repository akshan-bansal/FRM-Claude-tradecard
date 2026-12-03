"""Hierarchical Risk Parity: tree order, weight properties, and the baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.portfolio.hrp import (
    correlation_distance,
    hrp_weights,
    inverse_volatility_weights,
    linkage_order,
    min_variance_weights,
    portfolio_stats,
)


def _blocks(seed: int = 0, n: int = 500) -> pd.DataFrame:
    """Three sectors of correlated names plus one loner, with different volatilities."""
    rng = np.random.default_rng(seed)
    cols: dict[str, np.ndarray] = {}
    for sector, (k, vol) in {"A": (4, 0.01), "B": (3, 0.02), "C": (3, 0.015)}.items():
        f = rng.standard_normal(n)
        for i in range(k):
            cols[f"{sector}{i}"] = vol * (0.8 * f + 0.6 * rng.standard_normal(n))
    cols["LONE"] = 0.012 * rng.standard_normal(n)
    return pd.DataFrame(cols)


def test_weights_are_long_only_and_sum_to_one() -> None:
    r = _blocks()
    res = hrp_weights(r)
    assert res.weights.sum() == pytest.approx(1.0)
    assert (res.weights > 0).all()
    assert sorted(res.order) == sorted(r.columns)


def test_quasi_diagonal_order_keeps_sectors_contiguous() -> None:
    order = hrp_weights(_blocks()).order
    for sector in "ABC":
        pos = [i for i, s in enumerate(order) if s.startswith(sector)]
        assert pos == list(range(min(pos), max(pos) + 1)), order


def test_identical_assets_split_one_slot() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, 400)
    y = rng.normal(0, 0.01, 400)
    r = pd.DataFrame({"X1": x, "X2": x + 1e-9 * rng.standard_normal(400), "Y": y})
    w = hrp_weights(r).weights
    assert w["X1"] == pytest.approx(w["X2"], rel=1e-3)
    assert w["X1"] + w["X2"] == pytest.approx(w["Y"], rel=0.15)


def test_riskier_cluster_gets_less() -> None:
    w = hrp_weights(_blocks()).weights
    assert w[[c for c in w.index if c.startswith("B")]].mean() < w[[c for c in w.index if c.startswith("A")]].mean()


@pytest.mark.parametrize("method", ["single", "average", "complete"])
def test_order_matches_scipy_linkage(method: str) -> None:
    hier = pytest.importorskip("scipy.cluster.hierarchy")
    dist_mod = pytest.importorskip("scipy.spatial.distance")
    for seed in range(15):
        rng = np.random.default_rng(seed)
        k = int(rng.integers(3, 20))
        x = rng.standard_normal((300, 3)) @ rng.normal(size=(3, k)) + rng.standard_normal((300, k))
        d = correlation_distance(np.corrcoef(x, rowvar=False))
        link = hier.linkage(dist_mod.squareform(d, checks=False), method=method)
        assert linkage_order(d, method) == _quasi_diag(link)


def _quasi_diag(link: np.ndarray) -> list[int]:
    """López de Prado's getQuasiDiag over a scipy linkage matrix (the reference walk)."""
    link = link.astype(int)
    n = link[-1, 3]
    s = pd.Series([link[-1, 0], link[-1, 1]])
    while s.max() >= n:
        s.index = range(0, s.shape[0] * 2, 2)
        df0 = s[s >= n]
        i, j = df0.index, df0.to_numpy() - n
        s[i] = link[j, 0]
        s = pd.concat([s, pd.Series(link[j, 1], index=i + 1)]).sort_index()
        s.index = range(s.shape[0])
    return [int(v) for v in s.tolist()]


def test_denoise_keeps_properties_and_skips_when_underdetermined() -> None:
    r = _blocks()
    res = hrp_weights(r, denoise=True)
    assert res.denoised and res.weights.sum() == pytest.approx(1.0)
    short = hrp_weights(r.iloc[:8], denoise=True)
    assert not short.denoised and short.notes


def test_bad_inputs_are_named() -> None:
    r = _blocks()
    with pytest.raises(ValueError, match="at least 2"):
        hrp_weights(r[["A0"]])
    r2 = r.copy()
    r2["FLAT"] = 0.0
    with pytest.raises(ValueError, match="FLAT"):
        hrp_weights(r2)
    r3 = r.copy()
    r3.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        hrp_weights(r3)


def test_baselines() -> None:
    r = _blocks()
    iv = inverse_volatility_weights(r)
    assert iv.sum() == pytest.approx(1.0) and iv.idxmax().startswith("A")
    mv = min_variance_weights(r)
    assert mv.sum() == pytest.approx(1.0)
    lo = min_variance_weights(r, long_only=True)
    assert (lo >= 0).all() and lo.sum() == pytest.approx(1.0)
    shrunk = min_variance_weights(r, shrinkage=1.0)
    # Full shrinkage to the diagonal is inverse-variance.
    ivar = 1.0 / r.var()
    pd.testing.assert_series_equal(shrunk, ivar / ivar.sum(), check_names=False, atol=1e-10)
    with pytest.raises(ValueError):
        min_variance_weights(r, shrinkage=1.5)


def test_portfolio_stats() -> None:
    r = _blocks()
    s = portfolio_stats(pd.Series(1.0 / r.shape[1], index=r.columns), r)
    assert s["n_effective"] == pytest.approx(r.shape[1])
    assert s["max_drawdown"] <= 0.0 and s["annual_vol"] > 0
