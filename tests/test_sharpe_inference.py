"""PSR / DSR / MinTRL: closed-form values, null behaviour, and the advisory wiring into tune.

The closed-form reference values come from the table published with QuantMedia's ``dsr-trials``
experiment (MIT): SR 1.5, n 120, skew -0.8, raw kurtosis 6, sd(SR) 0.5. They are deterministic
functions of the inputs, so they pin the formulas, not a simulation.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

import trading_live_claude.tune as tune_mod
from trading_live_claude.backtest import BacktestEngine
from trading_live_claude.backtest.sharpe_inference import (
    TrialDeflation,
    deflate_trials,
    dsr,
    effective_trials,
    expected_max_sharpe,
    min_track_record_length,
    psr,
    sharpe_moments,
)
from trading_live_claude.strategies import STRATEGIES
from trading_live_claude.tune import deflate_grid, run_tune

SR, N, G3, G4, SD = 1.5, 120, -0.8, 6.0, 0.5


@pytest.mark.parametrize(
    ("trials", "max_sr", "dsr_v"),
    [
        (10, 0.787299150672875, 0.9997422693387422),
        (100, 1.2653014466008423, 0.8735956887897156),
        (1000, 1.6275607568263615, 0.267124878968316),
    ],
)
def test_closed_form_matches_published_table(trials: int, max_sr: float, dsr_v: float) -> None:
    assert expected_max_sharpe(SD, trials) == pytest.approx(max_sr, rel=1e-9)
    assert dsr(SR, N, G3, G4, sd_sr=SD, n_trials=trials) == pytest.approx(dsr_v, rel=1e-6)


def test_one_trial_is_plain_psr() -> None:
    assert expected_max_sharpe(SD, 1) == 0.0
    assert dsr(SR, N, G3, G4, sd_sr=SD, n_trials=1) == psr(SR, 0.0, N, G3, G4)
    assert psr(SR, 0.0, N, G3, G4) == pytest.approx(0.9999999999998651, abs=1e-12)


def test_fat_left_tail_lowers_psr() -> None:
    sr, n = 0.1, 250
    assert psr(sr, 0.0, n, -1.0, 8.0) < psr(sr, 0.0, n, 0.0, 3.0)


def test_undefined_inputs_are_nan_not_fabricated() -> None:
    assert math.isnan(psr(0.1, 0.0, 1))
    assert math.isnan(psr(math.nan, 0.0, 100))
    # A variance term <= 0 (impossible moments) cannot be turned into a probability.
    assert math.isnan(psr(3.0, 0.0, 100, skew=5.0, kurtosis=1.0))
    m = sharpe_moments([0.01] * 50)  # zero variance
    assert math.isnan(m.sr)


def test_min_trl_inverts_psr() -> None:
    sr, g3, g4 = 0.08, -0.3, 4.5
    trl = min_track_record_length(sr, 0.0, g3, g4, prob=0.95)
    assert psr(sr, 0.0, math.ceil(trl), g3, g4) >= 0.95
    assert psr(sr, 0.0, math.floor(trl) - 1, g3, g4) < 0.95
    assert math.isinf(min_track_record_length(-0.1))


def test_sharpe_moments_on_normal_draws() -> None:
    x = np.random.default_rng(1).normal(0.001, 0.01, 50_000)
    m = sharpe_moments(x)
    assert m.n == 50_000
    assert m.sr == pytest.approx(0.1, abs=0.01)
    assert m.skew == pytest.approx(0.0, abs=0.05)
    assert m.kurtosis == pytest.approx(3.0, abs=0.1)


def test_expected_max_matches_monte_carlo_under_null() -> None:
    rng = np.random.default_rng(20261203)
    trials, n, reps = 100, 120, 400
    maxes, sds = [], []
    for _ in range(reps):
        x = rng.standard_normal((trials, n))
        s = x.mean(axis=1) / x.std(axis=1, ddof=1)
        maxes.append(s.max())
        sds.append(s.std(ddof=1))
    assert float(np.mean(maxes)) == pytest.approx(expected_max_sharpe(float(np.mean(sds)), trials),
                                                  rel=0.03)


def test_dsr_controls_false_positives_that_psr_lets_through() -> None:
    """Pick the best of 50 no-skill strategies: naive PSR calls it real often, DSR rarely."""
    rng = np.random.default_rng(7)
    trials, n, reps = 50, 250, 200
    naive = deflated = 0
    for _ in range(reps):
        x = rng.standard_normal((trials, n))
        td = deflate_trials({i: pd.Series(x[i]) for i in range(trials)})
        best = max(td.rows.values(), key=lambda r: r.moments.sr)
        naive += best.psr > 0.95
        deflated += best.dsr > 0.95
    assert naive / reps > 0.5
    assert deflated / reps < 0.10


def test_effective_trials_nets_out_correlation() -> None:
    rng = np.random.default_rng(3)
    base = rng.standard_normal(500)
    clones = pd.DataFrame({i: base for i in range(10)})
    indep = pd.DataFrame(rng.standard_normal((500, 10)))
    assert effective_trials(clones) == pytest.approx(1.0)
    assert effective_trials(indep) == pytest.approx(10.0, abs=0.5)
    assert effective_trials(pd.DataFrame({0: base})) == 1.0


def test_deflate_trials_keeps_ids_and_never_beats_psr() -> None:
    rng = np.random.default_rng(11)
    trials = {("s", f"X{i}"): pd.Series(rng.normal(0.0005 * i, 0.01, 500)) for i in range(8)}
    td = deflate_trials(trials)
    assert set(td.rows) == set(trials)
    assert td.n_trials == 8 and 1.0 <= td.n_effective <= 8.0
    for row in td.rows.values():
        if row.moments.sr > 0:
            assert row.dsr <= row.psr + 1e-12


def test_backtest_reports_psr(random_walk_df: pd.DataFrame) -> None:
    res = BacktestEngine().run(STRATEGIES["ema_crossover"](), random_walk_df, symbol="T")
    if res.metrics.psr is not None:
        assert 0.0 <= res.metrics.psr <= 1.0
        assert "PSR (SR > 0)" in res.summary_markdown()


def test_deflate_grid_needs_two_trials() -> None:
    rng = np.random.default_rng(5)
    rets = {("a", f"S{i}"): pd.Series(rng.normal(0.0004, 0.01, 300)) for i in range(4)}
    td = deflate_grid(rets)
    assert td is not None and set(td.rows) == set(rets)
    assert all(0.0 <= r.dsr <= 1.0 for r in td.rows.values())
    assert deflate_grid({("a", "S0"): rets[("a", "S0")]}) is None


class _FakeMarket:
    def __init__(self, *_a: object, **_k: object) -> None:
        pass

    def history(self, symbol: str, years: float, interval: str) -> pd.DataFrame:
        rng = np.random.default_rng(sum(map(ord, symbol)))
        n = 600
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
        return pd.DataFrame({
            "time": pd.date_range("2022-01-03", periods=n, freq="B", tz="UTC"),
            "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
            "volume": rng.integers(1_000, 5_000, n).astype(float),
        })


def test_run_tune_deflation_sink_leaves_the_board_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tune_mod, "MarketData", _FakeMarket)
    stub: Any = object()
    kw: dict[str, Any] = {"symbols": ("AAA", "BBB", "CCC"), "strategies": ("bollinger", "ema_crossover"),
                          "years": 2.0, "parallel": 1}
    plain = run_tune(stub, stub, **kw)
    sink: list[TrialDeflation] = []
    deflated = run_tune(stub, stub, deflation_sink=sink, **kw)
    board = [(r.strategy, r.symbol, r.score) for r in plain]
    assert board == [(r.strategy, r.symbol, r.score) for r in deflated]
    assert len(sink) == 1
    assert set(sink[0].rows) == {(r.strategy, r.symbol) for r in plain}
