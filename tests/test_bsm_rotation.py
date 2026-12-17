"""Rotation, curl and dispersion of a geometric state (BSM_Spectral/bsm_rotation.py): research only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "BSM_Spectral"))
import bsm_rotation as rot


def test_the_module_selftest_passes() -> None:
    assert rot.selftest()


def test_a_covariance_must_be_positive_definite() -> None:
    with pytest.raises(ValueError):
        rot.LogLinearProcess(np.zeros((2, 2)), np.zeros(2), np.array([[1.0, 2.0], [2.0, 1.0]]), np.zeros(2))


def test_time_must_be_positive() -> None:
    with pytest.raises(ValueError):
        rot.moments(rot.preset("gbm"), 0.0)


@pytest.mark.parametrize("omega", [-2.0, 0.5, 3.0])
def test_angular_momentum_is_omega_times_trace_for_isotropic_rotation(omega: float) -> None:
    p = rot.LogLinearProcess(np.array([[-0.3, -omega], [omega, -0.3]]), np.zeros(2), 0.05 * np.eye(2), np.ones(2))
    _, cov = rot.moments(p, 1.7)
    assert rot.angular_momentum(p, cov) == pytest.approx(omega * np.trace(cov), rel=1e-10)
    assert p.curl == pytest.approx(2 * omega)


def test_reversing_the_rotation_reverses_the_angular_momentum() -> None:
    def build(w: float) -> rot.LogLinearProcess:
        return rot.LogLinearProcess(np.array([[-0.3, -w], [w, -0.3]]), np.zeros(2), 0.05 * np.eye(2), np.ones(2))

    a, b = build(1.0), build(-1.0)
    assert rot.angular_momentum(a, rot.moments(a, 2.0)[1]) == pytest.approx(-rot.angular_momentum(b, rot.moments(b, 2.0)[1]))


def test_long_horizon_prices_mean_above_median() -> None:
    row = rot.report(rot.preset("gbm"), [30.0])[0]
    assert row["mean"] > row["median"] > row["p05"]
