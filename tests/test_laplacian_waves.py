"""Field models, Step 2: Laplacian waves. Synthetic round trips, noise, lookahead and the coupling guard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.analysis.laplacian_waves import (
    C_MAX,
    _fit_wave,
    _Moments,
    accept_coupling,
    ar2_lag1,
    evaluate_waves,
    fit_coupling,
    fit_waves,
    free_frequency,
    interference,
    mode_energy,
    remove_top_modes,
    spearman,
)


def _clusters(t: int, *, k: float, seed: int, clusters: int = 3, per: int = 4, market: float = 0.6,
              interact: float = 0.0) -> pd.DataFrame:
    """Market + cluster + own noise. Next bar: each cluster's mean persists (+k) and each asset's deviation
    from its cluster reverses (-k), the smooth-persists, rough-reverses pattern a wave predicts.
    ``interact`` adds ``interact * m_0 * m_1`` (the first two clusters' means) to cluster 0 next bar."""
    rng = np.random.default_rng(seed)
    n = clusters * per
    cl = np.repeat(np.arange(clusters), per)
    r = np.zeros((t, n))
    for i in range(1, t):
        prev = r[i - 1]
        means = np.array([prev[cl == c].mean() for c in range(clusters)])
        cm = means[cl]
        r[i] = (k * cm - k * (prev - cm) + market * rng.normal() + 0.7 * rng.normal(size=clusters)[cl]
                + 0.7 * rng.normal(size=n))
        r[i, cl == 0] += interact * means[0] * means[1]
    return pd.DataFrame(r, columns=[f"S{i}" for i in range(n)])


def test_removing_the_market_mode_leaves_a_unit_diagonal_residual() -> None:
    n, rho = 6, 0.5
    eq = np.full((n, n), rho)
    np.fill_diagonal(eq, 1.0)
    np.testing.assert_array_equal(remove_top_modes(eq, 0), eq)
    res = remove_top_modes(eq, 1)
    np.testing.assert_allclose(np.diag(res), 1.0)
    np.testing.assert_allclose(res, res.T)
    off = res[~np.eye(n, dtype=bool)]
    np.testing.assert_allclose(off, -1.0 / (n - 1), atol=1e-12)   # one factor out: nothing positive left
    with pytest.raises(ValueError):
        remove_top_modes(eq, -1)
    with pytest.raises(ValueError):
        remove_top_modes(eq, n)


def test_free_frequency_and_ar2_lag1() -> None:
    r, w = 0.8, 1.0
    assert free_frequency(2 * r * np.cos(w), -r * r) == pytest.approx(w)
    assert free_frequency(0.5, 0.1) == 0.0                         # dominant real root positive: persists
    assert free_frequency(-0.3, 0.0) == pytest.approx(np.pi)       # negative: flips each bar, period 2
    np.testing.assert_allclose(ar2_lag1(np.array([0.5]), 0.0), [0.5])
    np.testing.assert_allclose(ar2_lag1(np.array([0.6]), -0.2), [0.5])
    assert np.isnan(spearman(np.ones(4), np.arange(4.0)))
    assert spearman(np.arange(5.0), -np.arange(5.0)) == pytest.approx(-1.0)


def test_fitter_recovers_a_planted_speed_and_damping() -> None:
    rng = np.random.default_rng(0)
    lam = np.linspace(0.0, 2.0, 9)
    c, r, t = 1.4, 0.6, 20000
    p1, p2 = 2 * r * np.cos(c * np.sqrt(lam)), -r * r
    a = np.zeros((t, len(lam)))
    for i in range(2, t):
        a[i] = p1 * a[i - 1] + p2 * a[i - 2] + rng.normal(size=len(lam))
    m = _Moments.of(a[:-2], a[1:-1], a[2:])
    c_hat, r_hat = _fit_wave(lam, m)
    assert c_hat == pytest.approx(c, abs=0.03)
    assert r_hat == pytest.approx(r, abs=0.02)
    assert 0.0 <= c_hat <= C_MAX


def test_recovers_a_planted_wave_pattern() -> None:
    rep = evaluate_waves(_clusters(4000, k=0.3, seed=3), split=2000, n_boot=300, seed=0)
    by = {row.name: row for row in rep.rows}
    paired = {row.name: row for row in rep.paired}
    assert by["wave"].ic_lo > 0                                    # whole interval above zero
    assert paired["wave minus own_lag"].ic_lo > 0
    assert rep.dispersion.lo > 0                                   # modes rank as the waves predict
    assert rep.fit.c > 0 and rep.fit.crossover_lambda is not None  # some modes reverse
    assert rep.fit.removed == 1 and rep.n_train == 2000 and rep.n_test == 2000
    assert rep.noise_modes == 0                                    # every mode carries the planted dynamics


def test_pure_noise_has_no_effect() -> None:
    r = pd.DataFrame(np.random.default_rng(4).normal(size=(4000, 12)), columns=[f"S{i}" for i in range(12)])
    rep = evaluate_waves(r, split=2000, n_boot=300, seed=0)
    row = next(x for x in rep.rows if x.name == "wave")
    assert np.isnan(row.mean_ic) or row.ic_lo <= 0.0 <= row.ic_hi
    assert rep.noise_modes >= 9                                    # most modes are white noise
    d = rep.dispersion
    assert np.isnan(d.value) or np.isnan(d.lo) or d.lo <= 0.0


def test_forecast_never_reads_a_later_bar() -> None:
    r = _clusters(1500, k=0.3, seed=5)
    fit = fit_waves(r.iloc[:1000])
    k = 200
    bent = r.iloc[1000:].copy()
    bent.iloc[k + 1:] = bent.iloc[k + 1:] * 50.0 + 9.0           # corrupt everything after bar k
    for model in ("wave", "free"):
        base, after = fit.forecast(r.iloc[1000:], model), fit.forecast(bent, model)
        pd.testing.assert_frame_equal(base.iloc[: k + 1], after.iloc[: k + 1])
        assert not np.allclose(base.iloc[k + 1:], after.iloc[k + 1:])
        assert base.iloc[0].isna().all()                           # row 0 has no tau-1


def test_fit_ignores_test_rows_and_uses_training_moments() -> None:
    r = _clusters(1500, k=0.3, seed=6)
    a = fit_waves(r.iloc[:1000])
    shifted = r.copy()
    shifted.iloc[1000:] = shifted.iloc[1000:] + 5.0
    b = fit_waves(shifted.iloc[:1000])
    np.testing.assert_array_equal(a.weights, b.weights)
    assert (a.c, a.r) == (b.c, b.r)
    assert a.standardise(shifted.iloc[1000:]).mean() > 3.0         # not re-centred on the test window


def test_laplacian_is_valid_and_energy_is_conserved() -> None:
    r = _clusters(1500, k=0.3, seed=7)
    fit = fit_waves(r.iloc[:1000])
    assert fit.check.symmetric and fit.check.psd and fit.check.max_eigenvalue <= 2.0 + 1e-9
    e = mode_energy(fit, r.iloc[1000:])
    z = fit.standardise(r.iloc[1000:])
    np.testing.assert_allclose(e["total"], (z * z).sum(axis=1))  # U is orthogonal
    assert ((e["low_share"] + e["high_share"]) <= 1.0 + 1e-12).all()
    with pytest.raises(ValueError):
        mode_energy(fit, r.iloc[1000:], band=7)


def test_a_coupling_that_is_not_contractive_is_refused() -> None:
    np.testing.assert_array_equal(accept_coupling(0.5 * np.eye(3)), 0.5 * np.eye(3))
    with pytest.raises(ValueError, match="not contractive"):
        accept_coupling(np.eye(3))
    r = _clusters(1500, k=0.3, seed=8)
    fit = fit_waves(r.iloc[:1000])
    j = fit_coupling(fit, r.iloc[:1000])
    assert j.shape == (12, 12) and np.isfinite(j).all()


def test_interference_finds_a_planted_product_and_not_one_that_is_absent() -> None:
    planted = _clusters(6000, k=0.0, seed=9, clusters=2, per=5, interact=0.8)
    fit = fit_waves(planted.iloc[:3000])
    est = interference(fit, planted.iloc[:3000], planted.iloc[3000:], block=10, n_boot=300, seed=0)
    assert len(est) == 2 and any(e.lo > 0 for e in est)
    plain = _clusters(6000, k=0.0, seed=9, clusters=2, per=5, interact=0.0)
    fit0 = fit_waves(plain.iloc[:3000])
    est0 = interference(fit0, plain.iloc[:3000], plain.iloc[3000:], block=10, n_boot=300, seed=0)
    assert len(est0) == 2 and all(e.lo <= 0.0 <= e.hi for e in est0)
