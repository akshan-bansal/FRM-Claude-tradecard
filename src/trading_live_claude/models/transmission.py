"""Horizon-proportionate transmission model: how fast a shock is allowed to matter, per asset.

Two pieces, both pure functions (no I/O, no broker, no Router, no state):

1. ``resolution_seconds(horizon_s)``: the time scale an asset's transmissions are modelled at. It is
   proportionate to the asset's own horizon, on a log scale: a 0DTE option (horizon of at most one
   session) is modelled at ``FINEST_S`` = 1 ns, and an asset with a long horizon (bonds, equities, a year
   or more) at ``COARSEST_S`` = 1 ms. Horizons in between are interpolated linearly in log10 of the
   horizon, so each decade of horizon moves the resolution by the same number of decades.

2. ``transmission_weight(lag_s, horizon_s)``: the weight a shock still carries ``lag_s`` seconds after it
   arrived, as an inverse-log decay in lag measured in that asset's own resolution::

       w = 1 / (1 + ln(1 + lag / resolution))        w(0) = 1, falling slowly (heavy tail), never 0

   Because the lag is divided by the asset's resolution, the same wall-clock lag means different things:
   1 us after a shock a 0DTE option has decayed to w = 0.13 (1,000 of its ticks), while a bond is at
   w = 0.999 (a thousandth of its tick). Equal *proportionate* lags get equal weights.

The anchors (1 ns, 1 ms) and the horizon classes below are modelling parameters taken from the user's
direction of 2026-12-12/13, not measurements. In particular this framework polls on a seconds cadence and
its clocks are good to about a millisecond at best, so nanosecond lags can only be *modelled* here (for a
synthetic or future high-frequency feed), never observed. Nothing in this module changes a gate, a size
or an order; it is advisory input for research, in line with the data-first rule.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

FINEST_S: float = 1e-9      # 1 ns: the resolution of a 0DTE option
COARSEST_S: float = 1e-3    # 1 ms: the resolution of a long-expiry asset (bonds, equities)

SESSION_S: float = 6.5 * 3600.0          # one US equity session: the longest a 0DTE option can live
YEAR_S: float = 365.25 * 24 * 3600.0     # at or beyond this horizon an asset sits at COARSEST_S

# Default horizons by class, in seconds. Assumptions to be replaced by per-position values
# (time to expiry for a derivative or bond, intended holding period for an equity).
DEFAULT_HORIZON_S: Mapping[str, float] = {
    "0dte_option": SESSION_S,
    "weekly_option": 5 * 24 * 3600.0,
    "monthly_option": 30 * 24 * 3600.0,
    "equity": YEAR_S,
    "bond_2y": 2 * YEAR_S,
    "bond_10y": 10 * YEAR_S,
}


def resolution_seconds(horizon_s: float, *, short_s: float = SESSION_S, long_s: float = YEAR_S,
                       finest_s: float = FINEST_S, coarsest_s: float = COARSEST_S) -> float:
    """Resolution for a horizon: ``finest_s`` at ``short_s`` or less, ``coarsest_s`` at ``long_s`` or more.

    Log-linear between the two: ``log10(res)`` moves in proportion to ``log10(horizon)``.
    """
    if not (horizon_s > 0 and math.isfinite(horizon_s)):
        raise ValueError(f"horizon must be positive and finite, got {horizon_s!r}")
    if not (0 < short_s < long_s and 0 < finest_s <= coarsest_s):
        raise ValueError("need 0 < short_s < long_s and 0 < finest_s <= coarsest_s")
    frac = (math.log10(horizon_s) - math.log10(short_s)) / (math.log10(long_s) - math.log10(short_s))
    frac = min(1.0, max(0.0, frac))
    return float(10.0 ** (math.log10(finest_s) + frac * (math.log10(coarsest_s) - math.log10(finest_s))))


def transmission_weight(lag_s: float | np.ndarray, horizon_s: float) -> float | np.ndarray:
    """Weight of a shock ``lag_s`` seconds after it arrived, for an asset with this horizon (in (0, 1])."""
    res = resolution_seconds(horizon_s)
    lag = np.asarray(lag_s, dtype=float)
    if np.any(lag < 0) or not np.all(np.isfinite(lag)):
        raise ValueError("lag must be finite and non-negative")
    w = 1.0 / (1.0 + np.log1p(lag / res))
    return float(w) if np.ndim(lag_s) == 0 else w


def lag_for_weight(weight: float, horizon_s: float) -> float:
    """The lag (seconds) at which an asset's transmission has decayed to ``weight``; inverse of the above."""
    if not 0.0 < weight <= 1.0:
        raise ValueError("weight must be in (0, 1]")
    return resolution_seconds(horizon_s) * math.expm1(1.0 / weight - 1.0)


@dataclass(frozen=True)
class TransmissionKernel:
    """One asset's kernel, fixed by its horizon."""

    horizon_s: float

    @property
    def resolution_s(self) -> float:
        return resolution_seconds(self.horizon_s)

    def weight(self, lag_s: float | np.ndarray) -> float | np.ndarray:
        return transmission_weight(lag_s, self.horizon_s)

    def half_weight_lag_s(self) -> float:
        """Lag at which the weight has fallen to 0.5."""
        return lag_for_weight(0.5, self.horizon_s)


def cross_asset_weights(lag_s: float, horizons: Mapping[str, float]) -> dict[str, float]:
    """Weight each asset gives one shared lag. Same wall-clock lag, different horizons, different weights."""
    return {name: float(transmission_weight(lag_s, h)) for name, h in horizons.items()}
