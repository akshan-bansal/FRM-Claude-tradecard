"""Spectral VaR gate: one-day closed form and multi-day GJR paths (risk/spectral_var.py)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from trading_live_claude.audit.versioning import content_hash
from trading_live_claude.risk.spectral_var import (
    SpectralVarGate,
    attach_spectral_gate,
    estimate_tail,
    load_engine,
)


def _leveraged_closes(n: int = 1500) -> list[float]:
    """Closes from the engine's synthetic GJR market (skew-t shocks, gamma = 0.12 leverage)."""
    _, S, _ = load_engine().synthetic_market(n=n, seed=7)
    return [float(x) for x in S]


def _rescaled_loss(closes: list[float], level: float, h: int) -> tuple[float, float]:
    """The old shortcut: mu h + sqrt(horizon_variance) times the 1-day law's quantile."""
    be = load_engine()
    r = np.diff(np.log(np.asarray(closes)))
    p, s2, z = be.fit_gjr(r)
    q = float(be.SemiParamGPD(z, tail_frac=0.10).ppf(np.array([1.0 - level]))[0])
    sd = math.sqrt(float(be.horizon_variance(float(s2[-1]), p, h)))
    return 1.0 - math.exp(p.mu * h + q * sd), q


def test_one_day_is_the_laws_quantile_on_the_next_days_sd() -> None:
    closes = _leveraged_closes()
    est = estimate_tail(closes, level=0.99, horizon_days=1)
    loss, q = _rescaled_loss(closes, 0.99, 1)
    assert est.q_level == q
    assert math.isclose(est.loss_fraction, loss, rel_tol=1e-12)


def test_multi_day_runs_the_gjr_paths_and_is_deterministic() -> None:
    closes = _leveraged_closes()
    a = estimate_tail(closes, level=0.99, horizon_days=10)
    b = estimate_tail(closes, level=0.99, horizon_days=10)
    assert a == b
    rescaled, q1 = _rescaled_loss(closes, 0.99, 10)
    # leverage pushes the variance path up after losses: the 10-day tail is heavier than the
    # rescaled 1-day law, so the gate now caps more tightly than the shortcut did
    assert a.loss_fraction > rescaled
    assert a.q_level < q1


# ------------------------------------------------------------------ tail index (section 12.1)

def test_tail_k_none_is_the_hill_estimate_the_gate_always_used() -> None:
    closes = _leveraged_closes()
    hill = estimate_tail(closes, level=0.99, horizon_days=1)
    assert estimate_tail(closes, level=0.99, horizon_days=1, tail_k=None) == hill


def test_a_fixed_tail_k_sets_the_lower_tail_shape_and_changes_the_var() -> None:
    closes = _leveraged_closes()
    hill = estimate_tail(closes, level=0.99, horizon_days=1)
    k10 = estimate_tail(closes, level=0.99, horizon_days=1, tail_k=10.0)
    assert math.isclose(k10.xi_lower, 0.1)
    assert k10.loss_fraction != hill.loss_fraction
    be = load_engine()
    r = np.diff(np.log(np.asarray(closes)))
    p, s2, z = be.fit_gjr(r)
    q = float(be.SemiParamGPD(z, tail_frac=0.10, k=10.0).ppf(np.array([0.01]))[0])
    assert math.isclose(k10.loss_fraction, 1.0 - math.exp(p.mu + q * math.sqrt(float(s2[-1]))),
                        rel_tol=1e-9)


def test_tail_k_reaches_the_multi_day_paths() -> None:
    closes = _leveraged_closes()
    a = estimate_tail(closes, level=0.99, horizon_days=5, tail_k=4.0)
    b = estimate_tail(closes, level=0.99, horizon_days=5, tail_k=10.0)
    assert (a.xi_lower, b.xi_lower) == (0.25, 0.1)
    assert a.loss_fraction != b.loss_fraction


@pytest.mark.parametrize("horizon", [1, 5])
def test_hill_understates_the_99pct_loss_against_k10_on_the_synthetic_market(horizon: int) -> None:
    """Section 12.1's mechanism, pinned: Hill's large xi inflates the law's sd, and restandardising
    by it squeezes the body, so the 99% quantile comes out LESS extreme than with a lighter fixed
    tail. A heavier tail index is not a tighter gate here; switching to k = 10 tightens it."""
    closes = _leveraged_closes()
    hill = estimate_tail(closes, level=0.99, horizon_days=horizon)
    k10 = estimate_tail(closes, level=0.99, horizon_days=horizon, tail_k=10.0)
    assert hill.xi_lower > 0.3
    assert k10.loss_fraction > hill.loss_fraction


@pytest.mark.parametrize("bad", [0.0, -3.0, float("nan"), float("inf")])
def test_a_tail_k_that_is_not_a_positive_index_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="tail_k"):
        estimate_tail(_leveraged_closes(), level=0.99, horizon_days=1, tail_k=bad)
    with pytest.raises(ValueError, match="tail_k"):
        SpectralVarGate(lambda _s: [], cap_pct=0.01, tail_k=bad)


def test_the_gate_uses_and_records_its_tail_k_and_it_moves_the_version() -> None:
    closes = _leveraged_closes()
    hill = SpectralVarGate(lambda _s: closes, cap_pct=0.01)
    k10 = SpectralVarGate(lambda _s: closes, cap_pct=0.01, tail_k=10)
    assert hill.thresholds()["tail_k"] is None and k10.thresholds()["tail_k"] == 10.0
    assert k10.check("AAA", shares=10, entry=100.0, equity=1e5).observed["xi_lower"] == 0.1
    assert content_hash(hill.thresholds()) != content_hash(k10.thresholds())


def test_attach_passes_tail_k_to_the_gate() -> None:
    router = SimpleNamespace(spectral_gate=None)
    gate = attach_spectral_gate(router, SimpleNamespace(), cap_pct=0.01, tail_k=6.0)
    assert gate is not None and router.spectral_gate is gate and gate.tail_k == 6.0
