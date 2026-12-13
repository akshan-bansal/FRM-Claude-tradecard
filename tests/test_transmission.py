from __future__ import annotations

import math

import numpy as np
import pytest

from trading_live_claude.models.transmission import (
    COARSEST_S,
    DEFAULT_HORIZON_S,
    FINEST_S,
    SESSION_S,
    YEAR_S,
    TransmissionKernel,
    cross_asset_weights,
    lag_for_weight,
    resolution_seconds,
    transmission_weight,
)


def test_anchors_are_ns_for_0dte_and_ms_for_long_expiry() -> None:
    assert resolution_seconds(DEFAULT_HORIZON_S["0dte_option"]) == pytest.approx(1e-9)
    assert resolution_seconds(DEFAULT_HORIZON_S["equity"]) == pytest.approx(1e-3)
    assert resolution_seconds(DEFAULT_HORIZON_S["bond_10y"]) == pytest.approx(1e-3)   # clipped, never coarser
    assert resolution_seconds(60.0) == pytest.approx(FINEST_S)                        # shorter than a session


def test_resolution_is_log_linear_and_monotone_in_horizon() -> None:
    hs = np.geomspace(SESSION_S, YEAR_S, 25)
    res = [resolution_seconds(float(h)) for h in hs]
    assert res == sorted(res)
    mid = math.sqrt(SESSION_S * YEAR_S)           # geometric midpoint of the horizons
    assert resolution_seconds(mid) == pytest.approx(math.sqrt(FINEST_S * COARSEST_S))   # midpoint in log10 too


def test_weight_is_one_at_zero_lag_decays_slowly_and_never_hits_zero() -> None:
    assert transmission_weight(0.0, SESSION_S) == 1.0
    lags = np.geomspace(1e-9, 1e4, 60)
    w = np.asarray(transmission_weight(lags, SESSION_S))
    assert np.all(np.diff(w) < 0) and w.min() > 0.0
    # heavy tail: 13 decades of lag past one resolution still leaves a visible weight
    assert transmission_weight(1e4, SESSION_S) > 0.03


def test_same_wall_clock_lag_means_different_things_per_horizon() -> None:
    w = cross_asset_weights(1e-6, {"0dte": DEFAULT_HORIZON_S["0dte_option"], "bond": DEFAULT_HORIZON_S["bond_10y"]})
    assert w["0dte"] == pytest.approx(0.1263, abs=1e-3)   # 1,000 ns-ticks
    assert w["bond"] > 0.998                              # a thousandth of a ms-tick


def test_kernel_is_scale_invariant_in_its_own_resolution() -> None:
    a, b = TransmissionKernel(SESSION_S), TransmissionKernel(YEAR_S)
    for ticks in (0.5, 3.0, 1e4):
        assert a.weight(ticks * a.resolution_s) == pytest.approx(b.weight(ticks * b.resolution_s))


def test_lag_for_weight_inverts_the_weight() -> None:
    for h in (SESSION_S, 5 * 86400.0, YEAR_S):
        for w in (0.9, 0.5, 0.2):
            assert transmission_weight(lag_for_weight(w, h), h) == pytest.approx(w)
    assert TransmissionKernel(YEAR_S).half_weight_lag_s() == pytest.approx(lag_for_weight(0.5, YEAR_S))


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
def test_bad_horizons_are_refused(bad: float) -> None:
    with pytest.raises(ValueError):
        resolution_seconds(bad)


def test_bad_lags_and_weights_are_refused() -> None:
    with pytest.raises(ValueError):
        transmission_weight(-1e-3, YEAR_S)
    with pytest.raises(ValueError):
        lag_for_weight(0.0, YEAR_S)
