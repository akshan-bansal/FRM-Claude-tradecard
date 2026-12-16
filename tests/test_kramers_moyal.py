"""Kramers-Moyal D1..D4 on bars, the Fokker-Planck flow and the Pawula jump flag (BSM_Spectral/bsm_kramers_moyal.py)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "BSM_Spectral"))

import bsm_kramers_moyal as km
import bsm_microstructure as ms

THETA, SIGMA = 0.05, 0.1          # OU: dx = -theta x dt + sigma dW, so D1 = -theta x, D2 = sigma^2 / 2


def _ou(n, seed, jump_rate=0.0, jump_sd=0.0):
    rng = np.random.default_rng(seed)
    a = math.exp(-THETA)
    sd = SIGMA * math.sqrt((1 - a * a) / (2 * THETA))
    x = np.empty(n)
    x[0] = 0.0
    z = rng.standard_normal(n) * sd
    j = np.sqrt(rng.poisson(jump_rate, n)) * rng.standard_normal(n) * jump_sd   # N jumps summed
    for t in range(1, n):
        x[t] = a * x[t - 1] + z[t] + j[t]
    return x


def test_trend_state_reads_no_future_closes() -> None:
    close = np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 400)))
    x = km.trend_state(close, 63)
    later = close.copy()
    later[300:] *= 1.5
    y = km.trend_state(later, 63)
    assert np.isnan(x[:63]).all()
    np.testing.assert_array_equal(x[:300], y[:300])


def test_trend_state_matches_its_definition() -> None:
    close = np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 200)))
    x = km.trend_state(close, 20)
    lp, t = np.log(close), 150
    r = np.diff(lp)[t - 20:t]
    expect = (lp[t] - lp[t - 19:t + 1].mean()) / (np.std(r, ddof=1) * math.sqrt(20))
    assert x[t] == pytest.approx(expect, rel=1e-10)


def test_d1_to_d4_match_the_tick_function_on_a_regular_grid() -> None:
    x = _ou(20000, 2)
    ts = np.arange(20000, dtype=float)                          # one UTC day, one-second ticks
    ref = ms.kramers_moyal(ts, x, dt=1, bins=10, min_count=50)
    mine = km.coefficients(x, dt=1, bins=10, min_count=50, n_boot=50)
    np.testing.assert_allclose(mine.x, ref[:, 0], rtol=1e-12)
    for n in range(1, 5):
        np.testing.assert_allclose(mine.D(n), ref[:, n], rtol=1e-10, atol=1e-15)


def test_ou_drift_and_diffusion_are_recovered() -> None:
    c = km.coefficients(_ou(200000, 3), dt=1, bins=10, n_boot=50)
    slope = np.polyfit(c.x, c.D(1), 1)[0]
    # an exact AR(1) step: E[dx | x] = (e^-theta - 1) x, Var = sigma^2 (1 - e^-2theta) / (2 theta)
    assert slope == pytest.approx(math.exp(-THETA) - 1, rel=0.1)
    d2 = SIGMA ** 2 * (1 - math.exp(-2 * THETA)) / (4 * THETA)
    assert np.median(c.D(2)) == pytest.approx(d2, rel=0.1)


def test_pawula_flag_quiet_on_diffusion_and_firing_on_jumps() -> None:
    diff = km.jump_flag(km.coefficients(_ou(100000, 4), dt=1, bins=8))
    assert not diff.flagged.any()
    x = _ou(100000, 5, jump_rate=0.05, jump_sd=0.3)
    c = km.coefficients(x, dt=1, bins=8)
    assert km.jump_flag(c).flagged.all()
    _, dx = km.increments(x, 1)
    _, k4, k6 = km._cumulants(dx)
    s2 = k6 / (5 * k4)
    assert k4 == pytest.approx(3 * 0.05 * 0.3 ** 4, rel=0.15)      # kappa4 = 3 lambda s^4
    assert math.sqrt(s2) == pytest.approx(0.3, rel=0.15)
    assert k4 / (3 * s2 * s2) == pytest.approx(0.05, rel=0.5)        # the rate carries s^4's noise


def test_jumps_fade_from_the_flag_as_bars_lengthen() -> None:
    x = _ou(200000, 6, jump_rate=0.05, jump_sd=0.3)
    k1, k50 = (np.median(km.coefficients(x, dt=dt, bins=6, n_boot=50).K) for dt in (1, 50))
    assert k1 > 2.0 and k50 < k1 / 2


def test_random_walk_shows_no_drift_beyond_the_surrogate() -> None:
    close = km.synthetic_bars('diffusion', days=15)
    x = km.trend_state(close, 60)
    c = km.attach_null(km.coefficients(x, dt=1, bins=6, n_boot=50), close, 60, n=20)
    assert np.abs(c.D(1)).max() > 0.01              # the state itself reverts ...
    assert not c.significant(z=3.0).any()           # ... but no more than a random walk does


def _linear_fit(d2=SIGMA ** 2 / 2):
    return km.Fit(np.array([-THETA, 0.0]), np.array([d2]), 1e-12, -1.0, 1.0)


def test_flow_conserves_mass_and_relaxes_like_ou() -> None:
    fl = km.flow(_linear_fit(), 0.8, horizon=20, n=401)
    h = fl.grid[1] - fl.grid[0]
    np.testing.assert_allclose(fl.p.sum(1) * h, 1.0, atol=1e-9)
    assert fl.mean[-1] == pytest.approx(0.8 * math.exp(-THETA * 20), rel=0.02)
    mid = len(fl.J) // 2
    i0 = int(np.argmin(abs(fl.grid - fl.mean[mid])))
    assert fl.J[mid, i0] < 0                         # mass flows back toward the fixed point


def test_stationary_density_and_fixed_point_of_ou() -> None:
    f = _linear_fit()
    grid = np.linspace(-1.5, 1.5, 3001)
    p = km.stationary_density(f, grid)
    var = SIGMA ** 2 / (2 * THETA)
    np.testing.assert_allclose(p, np.exp(-grid ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var), atol=1e-3)
    assert np.abs(km.current(f, grid, p)).max() < 1e-4
    assert km.fixed_points(f) == [(0.0, 'stable')]
