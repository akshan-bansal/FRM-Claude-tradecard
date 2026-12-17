"""Heat-kernel diffusion on the asset graph: Laplacian properties, kernel algebra, a planted
cross-asset effect it must recover, pure noise it must not, and the no-lookahead contract."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.analysis.graph_diffusion import (
    adjacency_from_corr,
    block_bootstrap_mean_ci,
    check_laplacian,
    cross_section_ic,
    evaluate_diffusion,
    fit_diffusion,
    fit_gain,
    normalized_laplacian,
)


def _two_blocks(n: int = 4, rho: float = 0.6) -> np.ndarray:
    block = np.full((n, n), rho)
    np.fill_diagonal(block, 1.0)
    out = np.zeros((2 * n, 2 * n))
    out[:n, :n] = block
    out[n:, n:] = block
    return out


def _clustered_returns(t: int, *, phi: float, seed: int, clusters: int = 3, per: int = 4) -> pd.DataFrame:
    """Each bar's return = cluster factor + idiosyncratic noise; next bar leans on the cluster's last mean."""
    rng = np.random.default_rng(seed)
    n = clusters * per
    r = np.zeros((t, n))
    cl = np.repeat(np.arange(clusters), per)
    for k in range(1, t):
        prev_mean = np.array([r[k - 1, cl == c].mean() for c in range(clusters)])[cl]
        factor = np.repeat(rng.normal(size=clusters), per)
        r[k] = phi * prev_mean + 0.7 * factor + 0.7 * rng.normal(size=n)
    return pd.DataFrame(r, columns=[f"S{i}" for i in range(n)])


def test_laplacian_properties_and_components() -> None:
    lap = normalized_laplacian(adjacency_from_corr(_two_blocks()))
    chk = check_laplacian(lap)
    assert chk.symmetric and chk.psd
    assert chk.components == 2                      # two disconnected blocks
    assert chk.min_eigenvalue >= -1e-9 and chk.max_eigenvalue <= 2.0 + 1e-9


def test_isolated_node_never_decays() -> None:
    corr = np.eye(5)
    corr[:4, :4] = _two_blocks(2)[:4, :4]
    lap = normalized_laplacian(adjacency_from_corr(corr))
    assert lap[4].tolist() == [0.0] * 5
    assert check_laplacian(lap).components == 3     # two blocks of two, and the lone node


def test_negative_and_sub_floor_correlation_is_not_an_edge() -> None:
    corr = np.array([[1.0, -0.8, 0.1], [-0.8, 1.0, 0.5], [0.1, 0.5, 1.0]])
    w = adjacency_from_corr(corr, floor=0.2)
    assert w[0, 1] == 0.0 and w[0, 2] == 0.0 and w[1, 2] == 0.5 and np.all(np.diag(w) == 0)


def test_kernel_algebra_and_conservation() -> None:
    fit = fit_diffusion(_clustered_returns(600, phi=0.0, seed=1))
    k0, k1, k2, k3 = (fit.kernel(t) for t in (0.0, 1.0, 2.0, 3.0))
    np.testing.assert_allclose(k0, np.eye(len(fit.symbols)), atol=1e-10)
    np.testing.assert_allclose(k1 @ k2, k3, atol=1e-9)                   # semigroup
    assert np.linalg.eigvalsh(k2).min() > -1e-10                         # PSD
    u0 = np.random.default_rng(0).normal(size=len(fit.symbols))
    null = fit.eigenvectors[:, fit.eigenvalues < 1e-9]
    np.testing.assert_allclose(null.T @ fit.diffuse(u0, 5.0), null.T @ u0, atol=1e-9)  # zero-mode mass kept
    with pytest.raises(ValueError):
        fit.kernel(-1.0)


def test_half_life_orders_by_connectivity_and_refuses_trapped_shocks() -> None:
    fit = fit_diffusion(_clustered_returns(800, phi=0.0, seed=2))
    hl = fit.spread_half_life(fit.symbols[0])
    assert hl is not None and hl > 0
    k = fit.kernel(hl)
    assert abs(k[0, 0] - 0.5) < 1e-6
    # a two-node isolated pair holds all its shock in its zero mode: no half-life
    lone = np.eye(3)
    lone[:2, :2] = [[1, 0.9], [0.9, 1]]
    lap = normalized_laplacian(adjacency_from_corr(lone))
    vals, vecs = np.linalg.eigh(lap)
    from dataclasses import replace
    stub = replace(fit, symbols=("a", "b", "c"), eigenvalues=np.clip(vals, 0, None), eigenvectors=vecs)
    assert stub.spread_half_life("c") is None


def test_recovers_a_planted_cross_asset_effect() -> None:
    r = _clustered_returns(4000, phi=0.35, seed=3)
    rep = evaluate_diffusion(r, split=2000, t_grid=(0.5, 1.0, 2.0), n_boot=300, seed=0)
    by = {row.name: row for row in rep.rows}
    assert by["diffusion t=1"].mean_ic > 0.02
    assert by["diffusion t=1"].mean_ic > by["own_lag (t=0)"].mean_ic
    paired = {row.name: row for row in rep.paired}
    assert paired["t=1 minus own_lag (t=0)"].ic_lo > 0       # the whole interval sits above zero
    assert rep.n_trials == 3 and rep.check.components >= 1


def test_pure_noise_has_no_effect() -> None:
    r = pd.DataFrame(np.random.default_rng(4).normal(size=(4000, 12)), columns=[f"S{i}" for i in range(12)])
    rep = evaluate_diffusion(r, split=2000, t_grid=(1.0,), n_boot=300, seed=0)
    row = next(x for x in rep.rows if x.name == "diffusion t=1")
    assert row.ic_lo <= 0.0 <= row.ic_hi


def test_forecast_never_reads_a_later_bar() -> None:
    r = _clustered_returns(1500, phi=0.3, seed=5)
    fit = fit_diffusion(r.iloc[:1000])
    gain = fit_gain(fit, r.iloc[:1000], 1.0)
    base = fit.forecast(r.iloc[1000:], 1.0, gain)
    k = 200
    bent = r.iloc[1000:].copy()
    bent.iloc[k + 1:] = bent.iloc[k + 1:] * 50.0 + 9.0       # corrupt everything after bar k
    after = fit.forecast(bent, 1.0, gain)
    pd.testing.assert_frame_equal(base.iloc[: k + 1], after.iloc[: k + 1])
    assert not np.allclose(base.iloc[k + 1:], after.iloc[k + 1:])


def test_fit_ignores_test_rows_and_uses_training_moments() -> None:
    r = _clustered_returns(1500, phi=0.3, seed=6)
    a = fit_diffusion(r.iloc[:1000])
    shifted = r.copy()
    shifted.iloc[1000:] = shifted.iloc[1000:] + 5.0
    b = fit_diffusion(shifted.iloc[:1000])
    np.testing.assert_array_equal(a.weights, b.weights)
    z = a.standardise(shifted.iloc[1000:])
    assert z.mean() > 3.0                                    # not re-centred on the test window


def test_ic_and_bootstrap_helpers() -> None:
    f = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [1.0, 1.0, 1.0]])
    y = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    ic = cross_section_ic(f, y)
    assert ic[0] == pytest.approx(1.0) and ic[1] == pytest.approx(-1.0) and np.isnan(ic[2])
    m, lo, hi = block_bootstrap_mean_ci(np.random.default_rng(0).normal(0.5, 1, 500), block=10, seed=1)
    assert lo < m < hi
    assert np.isnan(block_bootstrap_mean_ci(np.arange(5.0), block=10)[1])
