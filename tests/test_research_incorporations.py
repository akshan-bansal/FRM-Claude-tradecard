"""The QuantMedia follow-ups wired into the desk: HRP as an allocator mode, breadth in the regime,
the DSR tune filter and its walk-forward, and the session knobs that carry them."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tests.test_session import _plan, _settings
from trading_live_claude.analysis.breadth import universe_breadth
from trading_live_claude.backtest.costs import CostModel
from trading_live_claude.backtest.sharpe_inference import (
    DeflatedSharpe,
    SharpeMoments,
    TrialDeflation,
)
from trading_live_claude.models.regime import RegimeClassifier
from trading_live_claude.monitor.session import SessionError, SessionOptions
from trading_live_claude.portfolio import (
    PortfolioAllocator,
    backtest_book,
    backtest_books,
    build_book,
    compare_allocators,
)
from trading_live_claude.tune import TuneResult, apply_tune, pick_config, walk_forward_dsr_filter


def _universe(n_names: int = 14, days: int = 800, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    t = pd.date_range("2021-01-01", periods=days, freq="B", tz="UTC")
    market = rng.normal(0.0003, 0.008, days)
    out = {}
    for i in range(n_names):
        c = 100.0 * np.exp(np.cumsum(market + rng.normal(0.0, 0.010 + 0.002 * (i % 4), days)))
        out[f"N{i:02d}"] = pd.DataFrame({"time": t, "open": c, "high": c * 1.01, "low": c * 0.99,
                                         "close": c, "volume": rng.integers(5e5, 2e6, days).astype(float)})
    return out


# --------------------------------------------------------------------------- HRP allocator mode

def _rets(n: int = 6, seed: int = 1) -> tuple[dict[str, pd.Series], dict[str, float]]:
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(400)
    rets = {f"S{i}": pd.Series(0.01 * (0.6 * f + rng.standard_normal(400))) for i in range(n)}
    return rets, {k: 1.0 + 0.1 * i for i, k in enumerate(rets)}


def test_default_allocator_is_unchanged() -> None:
    rets, scores = _rets()
    a = PortfolioAllocator().allocate(rets, scores, regime_scalar=0.8)
    b = PortfolioAllocator(method="score_vol").allocate(rets, scores, regime_scalar=0.8)
    assert a == b and a.method == "score_vol"


def test_hrp_mode_respects_caps_regime_and_edge_filter() -> None:
    rets, scores = _rets()
    scores["S0"] = -1.0                                    # no edge: no risk, whatever HRP thinks
    res = PortfolioAllocator(max_weight=0.25, method="hrp").allocate(rets, scores, regime_scalar=0.7)
    assert res.method == "hrp" and "S0" not in res.weights
    assert res.gross_exposure == pytest.approx(0.7)
    assert max(res.weights.values()) <= 0.25 * 0.7 + 1e-9
    den = PortfolioAllocator(max_weight=1.0, method="hrp", hrp_denoise=True).allocate(rets, scores)
    assert den.method == "hrp" and den.gross_exposure == pytest.approx(1.0)


def test_hrp_falls_back_and_says_so() -> None:
    rets, scores = _rets(n=1)
    res = PortfolioAllocator(max_weight=1.0, method="hrp").allocate(rets, scores)
    assert res.method == "score_vol" and res.gross_exposure == pytest.approx(1.0)
    with pytest.raises(ValueError):
        PortfolioAllocator(method="mvo")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- pipeline walk-forward

def test_single_allocator_path_matches_the_multi_allocator_walk() -> None:
    uni = _universe()
    cost = CostModel(slippage_bps=0, half_spread_bps=10)
    one = backtest_book(uni, horizon=21, train_min=300, cost=cost)
    many = backtest_books(uni, {"a": PortfolioAllocator(), "b": PortfolioAllocator(method="hrp")},
                          horizon=21, train_min=300, cost=cost)
    np.testing.assert_allclose(one.net_curve, many["a"].net_curve)
    assert many["a"].bench_return == many["b"].bench_return       # same rebalances, same universe
    assert many["a"].n_rebalances == many["b"].n_rebalances >= 3


def test_compare_allocators_reports_three_books() -> None:
    books = compare_allocators(_universe(seed=2), horizon=21, train_min=300)
    assert set(books) == {"current", "hrp", "hrp_denoised"}
    assert all(np.isfinite(b.sharpe_net) for b in books.values())


def test_breadth_needs_a_benchmark() -> None:
    uni = _universe(seed=3)
    b = universe_breadth(uni)
    with pytest.raises(ValueError, match="regime_benchmark"):
        build_book(uni, regime_breadth=b)
    bench = pd.Series(uni["N00"]["close"].to_numpy(), index=pd.Index(uni["N00"]["time"]))
    res = backtest_book(uni, horizon=21, train_min=300, regime_benchmark=bench, regime_breadth=b)
    assert res.n_rebalances >= 3


# --------------------------------------------------------------------------- breadth in the regime

def _bench(days: int = 400) -> pd.Series:
    t = pd.date_range("2024-01-01", periods=days, freq="B", tz="UTC")
    r = np.random.default_rng(0).normal(0.0008, 0.008, days)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=t)


def test_no_breadth_leaves_the_regime_as_it_was() -> None:
    p = _bench()
    a = RegimeClassifier().series(p)
    b = RegimeClassifier().series(p, None)
    pd.testing.assert_frame_equal(a, b)
    assert "breadth" not in a.columns


def test_narrow_breadth_stands_the_book_down_a_bar_later() -> None:
    p = _bench()
    base = RegimeClassifier(floor=0.2).series(p)["risk_scalar"]
    breadth = pd.Series(60.0, index=p.index)
    breadth.iloc[-50:] = 5.0                                    # participation collapses
    s = RegimeClassifier(floor=0.2).series(p, breadth)["risk_scalar"]
    first_low = len(p) - 50
    # Broad participation leaves the regime exactly as the benchmark gates set it.
    pd.testing.assert_series_equal(s.iloc[: first_low + 1], base.iloc[: first_low + 1])
    assert s.iloc[first_low] == base.iloc[first_low]            # shifted: bar t reads breadth at t-1
    np.testing.assert_allclose(s.iloc[first_low + 1:], 0.2)    # then the floor
    assert (s <= base + 1e-12).all()                            # breadth can only stand down
    st = RegimeClassifier().classify(p, breadth)
    assert st.breadth == pytest.approx(5.0) and st.label == "risk_off"


def test_breadth_aligns_by_calendar_day_and_gaps_are_neutral() -> None:
    p = _bench(300)
    base = RegimeClassifier().series(p)["risk_scalar"]
    days = p.index.normalize()
    breadth = pd.Series(5.0, index=days[:-30] + pd.Timedelta(hours=23))   # stamped late in the day
    s = RegimeClassifier().series(p, breadth)["risk_scalar"]
    assert s.iloc[-40] == pytest.approx(0.2)                     # matched by day despite the hour
    assert s.iloc[-1] == base.iloc[-1]                           # no reading: neutral, not carried
    with pytest.raises(ValueError):
        RegimeClassifier(breadth_lo=40, breadth_hi=20)


def test_universe_breadth_is_a_percent_series() -> None:
    b = universe_breadth(_universe(seed=4))
    assert len(b) > 100 and b.between(0, 100).all()


# --------------------------------------------------------------------------- DSR tune filter

def _row(strategy: str, symbol: str, score: float) -> TuneResult:
    return TuneResult(strategy, symbol, 1.0, -0.1, 0.1, 0.5, 30, score)


def _deflation(dsr: dict[tuple[str, str], float]) -> TrialDeflation:
    m = SharpeMoments(0.05, 500, 0.0, 3.0)
    return TrialDeflation(n_trials=len(dsr), n_effective=float(len(dsr)), sd_sr=0.03, sr_benchmark=0.06,
                          rows={k: DeflatedSharpe(m, 0.9, v, 900.0) for k, v in dsr.items()})


def test_dsr_filter_off_by_default_and_unchanged() -> None:
    rows = [_row("a", "X", 3.0), _row("b", "Y", 2.0)]
    assert pick_config(rows) is not None
    plain = pick_config(rows)
    assert plain is not None and "dsr_filter" not in plain["last_tune"]  # type: ignore[operator]


def test_dsr_filter_skips_lucky_winners() -> None:
    rows = [_row("a", "X", 3.0), _row("b", "Y", 2.0), _row("b", "Z", 1.0)]
    td = _deflation({("a", "X"): 0.40, ("b", "Y"): 0.97, ("b", "Z"): 0.96})
    upd = pick_config(rows, dsr_min=0.95, deflation=td)
    assert upd is not None and upd["default_strategy"] == "b" and upd["default_symbols"] == "Y,Z"
    f = upd["last_tune"]["dsr_filter"]  # type: ignore[index]
    assert f["dsr_min"] == 0.95 and f["picked_dsr"] == {"Y": 0.97, "Z": 0.96}
    assert pick_config(rows, dsr_min=0.99, deflation=td) is None
    assert apply_tune(rows, dry_run=True, dsr_min=0.99, deflation=td) is None
    with pytest.raises(ValueError):
        pick_config(rows, dsr_min=0.95)
    unmeasured = _deflation({("a", "X"): math.nan, ("b", "Y"): 0.97})
    upd2 = pick_config(rows[:2], dsr_min=0.95, deflation=unmeasured)
    assert upd2 is not None and upd2["default_strategy"] == "b"


def test_walk_forward_of_the_filter_on_noise() -> None:
    frames = {k: v for k, v in list(_universe(n_names=5, days=1300, seed=7).items())}
    wf = walk_forward_dsr_filter(frames, ["bollinger", "ema_crossover"], dsr_min=0.95, folds=2,
                                 train_days=3 * 365, test_days=120, min_trades=1, max_drawdown_cap=-1.0)
    assert len(wf.folds) == 2 and set(wf.summary) == {"baseline", "dsr"}
    assert all(f.n_trials > 2 for f in wf.folds)
    # The filter only removes eligibility, so it can sit in cash more often, never less.
    assert wf.summary["dsr"]["abstained"] >= wf.summary["baseline"]["abstained"]
    for f in wf.folds:
        assert f.test_start < f.test_end and f.train_start < f.test_start
        if f.picks["dsr"] is None:
            assert f.oos_return["dsr"] == 0.0


# --------------------------------------------------------------------------- session knobs

def test_vpin_and_allocator_reach_the_plan() -> None:
    off = _plan(_settings())
    assert off.vpin is None and off.allocator_method == "score_vol"
    on = _plan(_settings(vpin_max_cdf=0.9, vpin_window=40, allocator_method="hrp"))
    assert on.vpin == {"max_cdf": 0.9, "max_age_s": 900.0, "lookback_hours": 6.0,
                       "buckets_per_day": 500, "window": 40}
    assert on.allocator_method == "hrp" and on.fingerprint() != off.fingerprint()
    flag = _plan(_settings(), options=SessionOptions(vpin_max_cdf=0.8, allocator_method="hrp"))
    assert flag.vpin is not None and flag.vpin["max_cdf"] == 0.8 and flag.allocator_method == "hrp"


def test_a_bad_allocator_method_refuses_to_start() -> None:
    with pytest.raises(SessionError, match="allocator_method"):
        _plan(_settings(), options=SessionOptions(allocator_method="mvo"))
