from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.config.settings import Settings
from trading_live_claude.risk.risk_model import per_trade_risk, portfolio_risk


def test_shipped_defaults_are_tail_and_correlation_aware() -> None:
    s = Settings()
    assert s.risk_model == "cvar"        # tail-aware per-trade risk
    assert s.heat_aggregation == "corr"  # covariance-aware heat


def _rets(n: int = 120, seed: int = 0, scale: float = 0.02) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0.0, scale, n))


# ---- per-trade risk (#1) --------------------------------------------------------

def test_atr_model_is_shares_times_stop_distance() -> None:
    assert per_trade_risk(100, 50.0, stop_distance=2.0, model="atr") == 200.0


def test_cvar_is_at_least_as_large_as_var() -> None:
    r = _rets(seed=1)
    var = per_trade_risk(100, 50.0, returns=r, model="var")
    cvar = per_trade_risk(100, 50.0, returns=r, model="cvar")
    assert cvar >= var > 0.0  # Expected Shortfall is the mean beyond VaR


def test_tail_models_fall_back_to_atr_without_history() -> None:
    assert per_trade_risk(100, 50.0, stop_distance=2.0, returns=None, model="cvar") == 200.0
    assert per_trade_risk(100, 50.0, stop_distance=2.0, returns=_rets(n=5), model="cvar") == 200.0


def test_zero_when_no_basis() -> None:
    assert per_trade_risk(100, 50.0, model="atr") == 0.0  # no stop distance, no returns


# ---- portfolio aggregation (#2) -------------------------------------------------

def test_sum_is_correlation_blind_total() -> None:
    risks = {"A": 100.0, "B": 100.0}
    assert portfolio_risk(risks, {"A": None, "B": None}, method="sum") == 200.0


def test_perfectly_correlated_equals_the_sum() -> None:
    r = _rets(seed=2)
    risks = {"A": 100.0, "B": 100.0}
    combined = portfolio_risk(risks, {"A": r, "B": r.copy()}, method="corr")
    assert combined == pytest.approx(200.0, abs=1e-6)


def test_diversification_credits_below_the_sum() -> None:
    risks = {"A": 100.0, "B": 100.0}
    combined = portfolio_risk(risks, {"A": _rets(seed=3), "B": _rets(seed=4)}, method="corr")
    assert 100.0 < combined < 200.0  # two ~uncorrelated names ~ sqrt(2)*100 ≈ 141


def test_corr_falls_back_to_sum_without_history() -> None:
    risks = {"A": 100.0, "B": 100.0}
    assert portfolio_risk(risks, {"A": None, "B": None}, method="corr") == 200.0


def test_names_without_history_added_standalone() -> None:
    r = _rets(seed=5)
    # A and B correlate; C has no history → added on top at its standalone risk.
    risks = {"A": 100.0, "B": 100.0, "C": 50.0}
    combined = portfolio_risk(risks, {"A": r, "B": r.copy(), "C": None}, method="corr")
    assert combined == pytest.approx(250.0, abs=1e-6)



# ---- corr_mp: Marchenko-Pastur-denoised heat aggregation (opt-in) ------------------

def _panel(n_names: int, n_obs: int, seed: int = 0, factor: float = 0.0) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, 0.01, n_obs)
    return {f"S{i}": pd.Series(factor * common + rng.normal(0.0, 0.01, n_obs)) for i in range(n_names)}


def test_default_aggregation_is_unchanged_by_the_new_option() -> None:
    assert Settings().heat_aggregation == "corr"
    assert Settings(heat_aggregation="corr_mp").heat_aggregation == "corr_mp"
    with pytest.raises(ValueError):
        Settings(heat_aggregation="mp")


def test_corr_mp_is_deterministic_and_does_not_touch_corr() -> None:
    rets = _panel(6, 80, seed=3, factor=1.0)
    risks = {s: 100.0 for s in rets}
    before = portfolio_risk(risks, rets, method="corr")
    a = portfolio_risk(risks, rets, method="corr_mp")
    b = portfolio_risk(risks, rets, method="corr_mp")
    assert a == b
    assert portfolio_risk(risks, rets, method="corr") == before


def test_corr_mp_stays_between_the_independent_and_fully_correlated_bounds() -> None:
    rets = _panel(6, 80, seed=4, factor=1.0)
    risks = {s: 100.0 for s in rets}
    got = portfolio_risk(risks, rets, method="corr_mp")
    assert 100.0 * np.sqrt(len(risks)) - 1e-6 <= got <= sum(risks.values()) + 1e-6


def test_corr_mp_refuses_to_filter_when_names_outnumber_bars() -> None:
    # 25 names on 22 bars: the filter has no basis (N >= T), so the answer is plain "corr".
    rets = _panel(25, 22, seed=5, factor=0.5)
    risks = {s: 50.0 for s in rets}
    assert portfolio_risk(risks, rets, method="corr_mp") == portfolio_risk(risks, rets, method="corr")


def test_corr_mp_falls_back_to_sum_without_history_like_corr() -> None:
    risks = {"A": 100.0, "B": 50.0}
    assert portfolio_risk(risks, {"A": None, "B": None}, method="corr_mp") == 150.0
    assert portfolio_risk(risks, {"A": _rets(n=5), "B": _rets(n=5)}, method="corr_mp") == 150.0


def test_corr_mp_with_lead_lag_runs_and_is_bounded() -> None:
    rets = _panel(5, 90, seed=6, factor=1.0)
    risks = {s: 100.0 for s in rets}
    got = portfolio_risk(risks, rets, method="corr_mp", lead_lag=1)
    assert 0.0 < got <= sum(risks.values()) + 1e-6


def test_denoise_for_heat_returns_a_valid_unit_diagonal_psd_matrix() -> None:
    from trading_live_claude.risk.risk_model import denoise_for_heat
    frame = pd.DataFrame(_panel(8, 120, seed=7, factor=1.0))
    out = denoise_for_heat(frame.corr().to_numpy(), len(frame))
    assert np.allclose(np.diag(out), 1.0)
    assert np.allclose(out, out.T)
    assert np.linalg.eigvalsh(out).min() > -1e-9


def test_denoise_for_heat_never_erases_correlation_when_nothing_clears_the_signal_threshold() -> None:
    # Seed 13: three names on 30 bars, pairwise correlation 0.41-0.66, no eigenvalue above the MP edge
    # plus its Tracy-Widom margin. The bare filter returns the identity (all correlation gone); the
    # heat gate must keep the raw matrix, since erasing real correlation understates open risk.
    from trading_live_claude.analysis.rmt import denoise_correlation
    from trading_live_claude.risk.risk_model import denoise_for_heat
    rng = np.random.default_rng(13)
    common = rng.normal(0.0, 0.01, 30)
    frame = pd.DataFrame({f"S{i}": 0.8 * common + rng.normal(0.0, 0.01, 30) for i in range(3)})
    rho = frame.corr().to_numpy()
    assert np.allclose(denoise_correlation(rho, 30).clean_corr, np.eye(3), atol=0.05)   # the failure mode
    assert np.array_equal(denoise_for_heat(rho, 30), rho)
    risks = {s: 100.0 for s in frame}
    rets = {s: frame[s] for s in frame}
    assert portfolio_risk(risks, rets, method="corr_mp") == portfolio_risk(risks, rets, method="corr")


def test_corr_mp_keeps_a_near_clone_pair_at_its_full_correlation() -> None:
    # An ETF and its underlying: correlation 0.99. Treating the near-collinear eigenvalue as noise reads
    # the pair as ~0.65 and understates the book's risk by ~11%, so the lower end must be kept as structure.
    rng = np.random.default_rng(5)
    f = rng.normal(0.0, 0.01, 90)
    rets = {"H": pd.Series(f), "A": pd.Series(f + rng.normal(0.0, 0.001, 90)),
            "B": pd.Series(rng.normal(0.0, 0.01, 90)), "C": pd.Series(rng.normal(0.0, 0.01, 90))}
    risks = {s: 100.0 for s in rets}
    raw = portfolio_risk(risks, rets, method="corr")
    assert portfolio_risk(risks, rets, method="corr_mp") >= 0.98 * raw
