"""Shadow market inputs: VIX term ratio, credit z-scores, correlation concentration (lambda1 / N)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.intel.market_inputs import (
    INPUT_NAMES,
    MarketInput,
    compute_market_inputs,
    corr_lambda1,
    credit_z,
    vix_term,
)


def _days(n: int, start: str = "2025-01-01", freq: str = "B") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq=freq)


def _walk(n: int, seed: int, vol: float = 0.01, start: float = 100.0, freq: str = "B") -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(start * np.exp(np.cumsum(rng.normal(0, vol, n))), index=_days(n, freq=freq))


# --- vix_term ------------------------------------------------------------------------------------------

def test_vix_term_is_the_latest_ratio_ranked_in_the_trailing_year() -> None:
    idx = _days(300)
    vix3m = pd.Series(20.0, index=idx)
    vix = pd.Series(np.linspace(14.0, 19.0, 300), index=idx)
    vix.iloc[-1] = 24.0                                   # inverted on the last day: highest of the year
    r = vix_term(vix, vix3m)
    assert r.value == pytest.approx(1.2)
    assert r.percentile == 1.0
    assert r.history == 252 and r.as_of == idx[-1].date().isoformat()
    assert r.detail == {"vix": 24.0, "vix3m": 20.0} and r.reason == ""


def test_vix_term_keeps_the_level_but_not_a_percentile_on_a_short_history() -> None:
    idx = _days(40)
    r = vix_term(pd.Series(15.0, index=idx), pd.Series(18.0, index=idx))
    assert r.value == pytest.approx(15 / 18)
    assert r.percentile is None and r.history == 40
    assert "needs 252" in r.reason


def test_vix_term_is_missing_with_a_reason_never_imputed() -> None:
    idx = _days(10)
    assert vix_term(None, pd.Series(18.0, index=idx)).reason == "no VIX closes"
    assert vix_term(pd.Series(dtype=float), None).reason == "no VIX and VIX3M closes"
    apart = vix_term(pd.Series(15.0, index=_days(5, "2025-01-01")),
                     pd.Series(18.0, index=_days(5, "2025-03-01")))
    assert apart.missing and "share no close date" in apart.reason


def test_vix_term_drops_unusable_closes() -> None:
    idx = _days(5)
    vix = pd.Series([15.0, float("nan"), -1.0, 0.0, 16.0], index=idx)
    r = vix_term(vix, pd.Series(20.0, index=idx))
    assert r.value == pytest.approx(0.8) and r.history == 2


# --- credit_z --------------------------------------------------------------------------------------------

def test_credit_z_is_the_latest_log_ratio_against_the_trailing_year() -> None:
    ief = _walk(300, seed=1, vol=0.003)
    hyg = _walk(300, seed=2, vol=0.004)
    r = credit_z("hyg_ief_z", hyg, ief, risky_label="HYG")
    trail = np.log(hyg / ief).iloc[-252:].to_numpy()
    assert r.value == pytest.approx((trail[-1] - trail.mean()) / trail.std(ddof=1))
    assert r.history == 252 and r.as_of == ief.index[-1].date().isoformat()
    assert r.detail["ratio"] == pytest.approx(float(hyg.iloc[-1] / ief.iloc[-1]))
    assert set(r.detail) == {"ratio", "mean_ratio", "log_std", "hyg", "ief"}


def test_credit_z_sees_credit_underperforming() -> None:
    idx = _days(260)
    ief = pd.Series(100.0, index=idx)
    hyg = pd.Series(80.0 + np.sin(np.arange(260) / 7.0), index=idx)
    hyg.iloc[-1] = 74.0                                 # a sharp drop against treasuries
    assert credit_z("hyg_ief_z", hyg, ief, risky_label="HYG").value < -3


def test_credit_z_is_missing_short_of_a_year_or_on_a_flat_ratio() -> None:
    short = credit_z("lqd_ief_z", _walk(100, 3), _walk(100, 4), risky_label="LQD")
    assert short.missing and short.history == 100 and "needs 252" in short.reason
    idx = _days(260)
    flat = credit_z("lqd_ief_z", pd.Series(110.0, index=idx), pd.Series(95.0, index=idx),
                    risky_label="LQD")
    assert flat.missing and "did not move" in flat.reason
    assert credit_z("lqd_ief_z", None, _walk(300, 5), risky_label="LQD").reason == "no LQD closes"


# --- corr_lambda1 ------------------------------------------------------------------------------------------

def _factor_panel(n_names: int, n_days: int, loading: np.ndarray | float, seed: int = 0,
                  freq: str = "B") -> dict[str, pd.Series]:
    """Closes driven by one common factor with per-day loading; idiosyncratic noise otherwise."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.01, n_days)
    load = np.broadcast_to(np.asarray(loading, dtype=float), (n_days,))
    idx = _days(n_days, freq=freq)
    out = {}
    for i in range(n_names):
        r = load * f + rng.normal(0, 0.01, n_days) * np.sqrt(np.maximum(1 - load**2, 1e-6))
        out[f"S{i}"] = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
    return out


def test_corr_lambda1_reads_one_factor_near_one_and_independence_low() -> None:
    together = corr_lambda1(_factor_panel(6, 40, 0.99))
    apart = corr_lambda1(_factor_panel(6, 40, 0.0))
    assert together.value is not None and together.value > 0.9
    assert apart.value is not None and apart.value < 0.6
    assert together.detail["names"] == [f"S{i}" for i in range(6)]
    assert together.detail["one_over_n"] == pytest.approx(1 / 6)


def test_corr_lambda1_ranks_a_correlation_spike_at_the_top_of_its_year() -> None:
    n_days = 300
    loading = np.zeros(n_days)
    loading[-20:] = 0.99                                  # the last 20 returns move as one
    r = corr_lambda1(_factor_panel(5, n_days, loading, seed=7))
    assert r.history == 252 and r.percentile is not None and r.percentile >= 0.99
    assert r.reason == ""


def test_corr_lambda1_drops_names_with_gaps_and_flat_names_not_filled() -> None:
    panel = _factor_panel(5, 60, 0.5)
    panel["S0"] = panel["S0"].drop(panel["S0"].index[-3])          # a hole inside the latest window
    panel["FLAT"] = pd.Series(50.0, index=panel["S1"].index)
    r = corr_lambda1(panel)
    assert r.detail["dropped_gaps"] == ["S0"]
    assert r.detail["dropped_flat"] == ["FLAT"]
    assert r.detail["names"] == ["S1", "S2", "S3", "S4"]
    assert r.value is not None


def test_corr_lambda1_is_missing_below_the_floor_with_a_reason() -> None:
    two = corr_lambda1(_factor_panel(2, 60, 0.5))
    assert two.missing and "need 3" in two.reason
    crowded = corr_lambda1(_factor_panel(20, 60, 0.5))             # 20 returns for 20 names
    assert crowded.missing and "more returns than names" in crowded.reason
    short = corr_lambda1(_factor_panel(5, 15, 0.5))
    assert short.missing and "need 21" in short.reason
    none = corr_lambda1({"A": None, "B": pd.Series(dtype=float), "C": _walk(60, 1)})
    assert none.missing and "1 names have closes" in none.reason


def test_corr_lambda1_keeps_a_short_history_reading_without_a_percentile() -> None:
    r = corr_lambda1(_factor_panel(4, 60, 0.3))
    assert r.value is not None and r.percentile is None
    assert r.history == 40 and "needs 252" in r.reason


def test_corr_lambda1_uses_the_majority_calendar() -> None:
    """A 7-day name among weekday names: weekends are off the calendar, so neither side is dropped."""
    panel = _factor_panel(4, 60, 0.4)
    panel["BTC"] = _walk(84, 9, freq="D")
    r = corr_lambda1(panel)
    assert "BTC" in r.detail["names"] and r.detail["dropped_gaps"] == []
    assert len(r.detail["names"]) == 5


def test_a_past_window_with_a_gap_is_skipped_and_replaced_from_further_back() -> None:
    panel = _factor_panel(4, 320, 0.3, seed=3)
    panel["S1"] = panel["S1"].drop(panel["S1"].index[200])        # a hole well inside the history
    r = corr_lambda1(panel)
    assert r.detail["names"] == ["S0", "S1", "S2", "S3"]
    assert r.history == 252                                       # 21 gapped windows skipped, refilled


# --- the bundle ---------------------------------------------------------------------------------------------

def test_compute_market_inputs_returns_every_input_and_rows_are_json() -> None:
    idx = _days(300)
    out = compute_market_inputs(
        vix=pd.Series(15.0, index=idx), vix3m=pd.Series(18.0, index=idx),
        hyg=_walk(300, 1), lqd=None, ief=_walk(300, 2), watchlist=_factor_panel(4, 300, 0.3))
    assert tuple(out) == INPUT_NAMES
    assert out["lqd_ief_z"].missing and out["lqd_ief_z"].reason == "no LQD closes"
    assert not out["hyg_ief_z"].missing and not out["corr_lambda1"].missing
    rows = {k: v.to_row() for k, v in out.items()}
    assert json.loads(json.dumps(rows)) == rows
    assert all(set(r) == {"value", "percentile", "as_of", "history", "detail", "reason"}
               for r in rows.values())


def test_unavailable_is_missing() -> None:
    m = MarketInput.unavailable("vix_term", "IB read failed: timeout")
    assert m.missing and m.to_row()["reason"] == "IB read failed: timeout"
    assert m.to_row()["value"] is None and m.history == 0
