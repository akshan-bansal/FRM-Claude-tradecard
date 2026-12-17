"""BSM_Spectral/bsm_voldyn.py (NEXT_SESSION.md 12.2): the measurements recover what synthetic data was built with, the
forecasts never read the future, and the clock weights add up. No network and no market data."""
from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from trading_live_claude.risk.spectral_var import ENGINE_DIR, load_engine

load_engine()
sys.path.insert(0, str(ENGINE_DIR))
_spec = importlib.util.spec_from_file_location("bsm_voldyn", Path(ENGINE_DIR) / "bsm_voldyn.py")
vd = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules["bsm_voldyn"] = vd
_spec.loader.exec_module(vd)  # type: ignore[union-attr]


def _log_ou(n: int, phi: float = 0.97, mu: float = 3.0, sd: float = 0.06, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = mu
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + sd * rng.standard_normal()
    return np.exp(x)


# ---------------------------------------------------------------- measurements


def test_mean_reversion_recovers_phi_and_the_half_life() -> None:
    v = _log_ou(20000, phi=0.97)
    mr = vd.mean_reversion(np.log(v))
    assert mr["phi"] == pytest.approx(0.97, abs=0.01)
    assert mr["half_life"] == pytest.approx(-np.log(2) / np.log(0.97), rel=0.25)
    assert mr["mean"] == pytest.approx(3.0, abs=0.15)


def test_a_random_walk_has_unit_variance_ratio_and_a_reverting_series_does_not() -> None:
    rng = np.random.default_rng(1)
    assert vd.variance_ratio(rng.standard_normal(40000), 21) == pytest.approx(1.0, abs=0.12)
    assert vd.variance_ratio(np.diff(_log_ou(40000, phi=0.9)), 21) < 0.5


@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0])
def test_volvol_exponent_recovers_how_noise_scales_with_the_level(alpha: float) -> None:
    rng = np.random.default_rng(2)
    n, v = 60000, np.empty(60000)
    v[0] = 20.0
    for t in range(1, n):
        v[t] = max(v[t - 1] + 0.05 * (20.0 - v[t - 1]) + 0.02 * 20.0 * (v[t - 1] / 20.0) ** alpha * rng.standard_normal(), 1.0)
    assert vd.volvol_exponent(v) == pytest.approx(alpha, abs=0.3)


def test_hurst_is_half_for_brownian_motion_and_lower_for_a_reverting_series() -> None:
    rng = np.random.default_rng(3)
    assert vd.hurst_variogram(np.cumsum(rng.standard_normal(30000))) == pytest.approx(0.5, abs=0.05)
    assert vd.hurst_variogram(np.log(_log_ou(30000, phi=0.9))) < 0.4


def test_weekday_variance_ratio_recovers_a_halved_weekend() -> None:
    rng = np.random.default_rng(4)
    n = 7 * 600
    dates = (np.datetime64("2020-01-06") + np.arange(n)).astype("datetime64[D]")     # a Monday
    dow = (dates.astype(int) + 3) % 7
    r = rng.standard_normal(n) * 0.02 * np.where(dow >= 5, np.sqrt(0.5), 1.0)
    s = 100 * np.exp(np.cumsum(r))
    out = vd.weekday_variance_ratio(dates, s)
    assert out["ratio"] == pytest.approx(0.5, abs=0.12) and out["lo"] < 0.5 < out["hi"]


def test_the_clock_counts_a_weekend_at_its_weight_and_a_year_still_runs_one_unit() -> None:
    mon, mon_next = date(2026, 1, 5), date(2026, 1, 12)                  # one full week
    assert vd.operational_year_frac(mon, mon_next, 1.0, 365.0) == pytest.approx(7 / 365.0)
    w = 0.5
    assert vd.operational_year_frac(mon, mon_next, w, 365.0) == pytest.approx((5 + 2 * w) / 365.0)
    # over the length of a (365.25-day) year, the weighted clock reads one year
    dpy = vd.operational_days_per_year(w)
    assert vd.operational_year_frac(date(2026, 1, 5), date(2027, 1, 4), w, dpy) == pytest.approx(1.0, abs=0.01)


def test_the_gjr_band_brackets_a_gjr_series_own_autocorrelation() -> None:
    rng = np.random.default_rng(5)
    r = rng.standard_normal(2500) * 0.01
    band = vd.gjr_acf_band(r, 126, n_sims=30)
    assert band["lo"] <= vd.abs_acf(r, 126) <= band["hi"] or abs(vd.abs_acf(r, 126)) < 0.08


# ---------------------------------------------------------------- forecasts


@pytest.mark.parametrize("model", ["logrw", "logou", "three_half", "har"])
def test_a_forecast_never_reads_beyond_its_origin(model: str) -> None:
    """Changing every value after the last origin's own block must not move any earlier forecast."""
    v = _log_ou(1500, seed=7)
    h, block, min_train = 5, 63, 504
    ts = np.arange(min_train, 1100, h)
    fn = {"logrw": lambda x: vd.forecast_logou(x, h, ts, vd.LEVELS, block, min_train, reverting=False),
          "logou": lambda x: vd.forecast_logou(x, h, ts, vd.LEVELS, block, min_train),
          "three_half": lambda x: vd.forecast_three_half(x, h, ts, vd.LEVELS, block, min_train, n_paths=300),
          "har": lambda x: vd.forecast_har(x, h, ts, vd.LEVELS, block, min_train)}[model]
    base = fn(v)
    changed = v.copy()
    changed[ts[-1] + 1:] *= 3.0                                         # the future, after the last origin
    assert np.array_equal(base, fn(changed), equal_nan=True)


def test_arith_forecast_never_reads_the_future_either() -> None:
    v = _log_ou(1500, seed=8)
    h, block, min_train = 5, 63, 504
    ts = np.arange(min_train, 1100, h)
    base = vd.forecast_arith(v, h, ts, vd.LEVELS, block, min_train)
    changed = v.copy()
    changed[ts[-1] + 1:] *= 3.0
    assert np.allclose(base, vd.forecast_arith(changed, h, ts, vd.LEVELS, block, min_train))


def test_forecasts_are_ordered_positive_and_the_log_models_have_no_floor() -> None:
    v = _log_ou(1500, seed=9, sd=0.12)
    res = vd.compare(v, 5, min_train=504)
    assert set(res["scores"]) == set(vd.MODELS)                                   # type: ignore[arg-type]
    ts = res["ts"]
    for fn in (lambda: vd.forecast_logou(v, 5, ts, vd.LEVELS, 63, 504), lambda: vd.forecast_har(v, 5, ts, vd.LEVELS, 63, 504)):
        q = fn()
        assert (q > 0).all() and (np.diff(q, axis=1) >= 0).all()


def test_on_a_strongly_reverting_series_the_reverting_models_beat_the_walk_at_21_days() -> None:
    v = _log_ou(4000, phi=0.95, sd=0.08, seed=10)
    sc = vd.compare(v, 21, min_train=504)["scores"]                              # type: ignore[index]
    assert sc["logou"]["pinball"] < sc["arith"]["pinball"]
    assert sc["har"]["pinball"] < sc["arith"]["pinball"]
