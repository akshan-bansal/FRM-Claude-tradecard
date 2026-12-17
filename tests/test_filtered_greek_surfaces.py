"""The filtered greek estimator reduces to Black-Scholes when the filter is constant vol with normal shocks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "BSM_Spectral"))

import bsm_event as be
import bsm_spacetime as st
import filtered_greek_surfaces as fgs
from greek_surfaces import contract
from scipy.special import ndtri


class _Normal:
    def ppf(self, u):
        return ndtri(u)


@pytest.fixture(scope="module")
def constant_vol():
    flat = be.GJRParams(omega=0.0, alpha=0.0, gamma=0.0, beta=1.0, mu=0.0)
    spots = np.array([90.0, 100.0, 110.0])
    days = np.array([63, 126])
    return spots, days, fgs.grid(flat, _Normal(), 0.2, spots, days, 100.0, 0.04, 0.015, 40000, 11)


@pytest.mark.parametrize("name", ["delta", "gamma", "vega", "volga", "theta", "charm", "veta"])
def test_constant_vol_gaussian_filter_is_black_scholes(constant_vol, name):
    spots, days, Z = constant_vol
    model = contract()
    scale = max(abs(st.greeks(model, s, 0.2, d / 252)[name]) for d in days for s in spots)
    for i, d in enumerate(days):
        for j, s in enumerate(spots):
            exact = st.greeks(model, s, 0.2, d / 252)[name]
            assert abs(Z[name][i, j] - exact) <= 0.05 * scale, (name, s, d, Z[name][i, j], exact)


def test_paths_match_the_engine_recursion():
    p, _, _ = fgs.fit_filter()
    z = np.random.default_rng(0).standard_normal((500, 20))
    s2 = 0.2 ** 2 / 252
    mine = [R for d, R in fgs.walk(p, s2, z)][-1]
    assert np.allclose(mine, be.gjr_paths(p, s2, z))
