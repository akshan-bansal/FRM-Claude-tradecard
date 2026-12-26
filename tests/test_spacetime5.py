"""Fifth-order greeks, skew as a jet variable, and Taylor P&L explain (BSM_Spectral/bsm_spacetime.py)."""
from __future__ import annotations

import math
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "BSM_Spectral"))
import bsm_event as be
import bsm_spacetime as st

DIGITAL = be.BSMDigital(strike=100.0, expiry=0.25, rate=0.04, dividend=0.015, skew=-0.3)
POINT = (101.0, 0.22, 0.25)


def _digital(m, S, v, tau, skew):
    F = S * math.exp((m.rate - m.dividend) * tau)
    lnFK = math.log(F / m.strike)
    sig = v - skew * lnFK
    d2 = (lnFK - 0.5 * sig * sig * tau) / (sig * math.sqrt(tau))
    return math.exp(-m.rate * tau) * (0.5 * math.erfc(-d2 / math.sqrt(2))
                                      - math.exp(-0.5 * d2 * d2) / math.sqrt(2 * math.pi) * math.sqrt(tau) * skew)


@pytest.mark.parametrize("name", sorted(st.GREEKS5))
def test_fifth_order_is_the_difference_of_fourth(name) -> None:
    """Each order-5 entry equals a central difference of an order-4 derivative from a degree-4 jet."""
    e = st.GREEKS5[name]
    i = next(k for k in range(3) if e[k])                 # differentiate along the first nonzero axis
    lower = tuple(x - (k == i) for k, x in enumerate(e))
    h = (1e-3, 1e-5, 1e-6)[i]

    def d4(shift):
        p = list(POINT)
        p[i] += shift
        return st.spacetime_jet(DIGITAL, *p, deg=4)[0].derivative(lower)
    fd = (d4(h) - d4(-h)) / (2 * h) * (-1) ** e[2]
    assert st.greeks(DIGITAL, *POINT, deg=5)[name] == pytest.approx(fd, rel=1e-4, abs=1e-9)


def test_degree_four_greeks_unchanged() -> None:
    assert set(st.greeks(DIGITAL, *POINT)) == set(st.GREEKS)
    assert set(st.greeks(DIGITAL, *POINT, deg=5)) == set(st.GREEKS) | set(st.GREEKS5)


def test_skew_jet_value_and_skew_derivative() -> None:
    J, _ = st.skew_jet(DIGITAL, *POINT)
    assert J.value == pytest.approx(DIGITAL.price(*POINT), rel=1e-13)
    h = 1e-6
    fd = (_digital(DIGITAL, *POINT, -0.3 + h) - _digital(DIGITAL, *POINT, -0.3 - h)) / (2 * h)
    assert J.derivative((0, 0, 0, 1)) == pytest.approx(fd, rel=1e-7)
    with pytest.raises(TypeError):
        st.skew_jet(be.SmileOption(base=DIGITAL, strike=100.0, kind="call"), *POINT)


def test_taylor_pnl_converges_with_order_for_small_moves() -> None:
    m = be.BSMDigital(strike=100.0, expiry=63 / 252, skew=-0.3)
    J, _ = st.skew_jet(m, 100.0, 0.2, 63 / 252)
    dx = np.array([[0.5, 0.002, -1 / 252, 0.005]])
    exact = _digital(m, 100.5, 0.202, 62 / 252, -0.295) - J.value
    errs = [abs(exact - st.taylor_pnl(J, dx, o)[0]) for o in range(1, 6)]
    assert all(b < a for a, b in pairwise(errs))
    assert errs[-1] < 1e-9
