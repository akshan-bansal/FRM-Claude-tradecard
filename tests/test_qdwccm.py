"""Correctness tests for BSM_Spectral/bsm_qdwccm.py (distribution identities, test statistics, null size)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "BSM_Spectral"))
import bsm_qdwccm as q

FAMILIES = [q.Normal(0.1, 2.0), q.HansenSkewT(5.0, -0.4, 0.2, 1.5), q.HansenSkewT(8.0, 0.3),
            q.HansenSkewT(4.0, 0.0)]
U = np.array([0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999])


@pytest.mark.parametrize("f", FAMILIES)
def test_pdf_cdf_qf_qdf_identities(f) -> None:
    assert integrate.quad(lambda x: float(f.pdf(x)), -np.inf, np.inf)[0] == pytest.approx(1, abs=1e-6)
    assert np.allclose(f.cdf(f.qf(U)), U, atol=1e-9)                      # CDF(QF(u)) = u
    x = np.linspace(-4, 4, 9)
    num = (f.cdf(x + 1e-5) - f.cdf(x - 1e-5)) / 2e-5
    assert np.allclose(num, f.pdf(x), rtol=1e-4, atol=1e-8)                # CDF' = PDF
    num_q = (f.qf(U + 1e-7) - f.qf(U - 1e-7)) / 2e-7
    assert np.allclose(num_q, f.qdf(U), rtol=1e-3)                         # QF' = QDF


def test_hansen_standardised_moments_and_skew_sign() -> None:
    f = q.HansenSkewT(6.0, -0.3)
    m = integrate.quad(lambda x: x * float(f.pdf(x)), -np.inf, np.inf)[0]
    v = integrate.quad(lambda x: x * x * float(f.pdf(x)), -np.inf, np.inf)[0]
    s3 = integrate.quad(lambda x: x ** 3 * float(f.pdf(x)), -np.inf, np.inf)[0]
    assert m == pytest.approx(0, abs=1e-6) and v == pytest.approx(1, abs=1e-5) and s3 < 0
    g = q.HansenSkewT(200.0, 0.0)  # lam=0, large eta -> near normal
    assert abs(float(g.cdf(1.0)) - stats.norm.cdf(1.0)) < 2e-3


def test_hansen_fit_recovers_skew() -> None:
    rng = np.random.default_rng(3)
    f = q.HansenSkewT(5.0, -0.4, 0.0, 1.0)
    x = f.qf(rng.uniform(size=4000))
    g = q.HansenSkewT.fit(x)
    assert g.lam == pytest.approx(-0.4, abs=0.08) and g.eta == pytest.approx(5.0, abs=1.5)


def test_christoffersen_known_values() -> None:
    hits = np.zeros(100, bool)
    hits[[10, 30, 50, 70, 90]] = True  # exactly 5%: LR_uc = 0, no clustering
    r = q.christoffersen(hits, 0.05)
    assert r["lr_uc"] == pytest.approx(0, abs=1e-9) and r["lr_ind_p"] > 0.3
    clustered = np.zeros(100, bool)
    clustered[40:45] = True
    assert q.christoffersen(clustered, 0.05)["lr_ind_p"] < 0.01


def test_expected_shortfall_normal_closed_form() -> None:
    f = q.Normal(0, 1)
    assert q.expected_shortfall(f, 0.05, 4000) == pytest.approx(-stats.norm.pdf(1.645) / 0.05, abs=2e-3)


def test_null_size_and_power() -> None:
    rng = np.random.default_rng(11)
    n = 500
    truth = [q.HansenSkewT(5.0, -0.4)] * n
    y = np.array([float(f.qf(rng.uniform())) for f in truth])
    good = q.null_calibrated(y, truth, 0.05, n_sims=100, seed=2)
    bad = q.null_calibrated(y, [q.Normal(0, 0.6)] * n, 0.05, n_sims=100, seed=2)
    assert good["berkowitz_lr_mc_p"] > 0.01 and good["lr_cc_mc_p"] > 0.01
    assert bad["berkowitz_lr_mc_p"] < 0.05 and bad["lr_uc_mc_p"] < 0.05


def test_moment_guards() -> None:
    m = q.HansenSkewT(3.5, -0.3).moments()
    assert np.isfinite(m["skew"]) and np.isnan(m["excess_kurt"])
    assert np.isnan(q.HansenSkewT(2.5, -0.3).moments()["skew"])
    assert q.HansenSkewT(8.0, -0.3).moments()["skew"] < 0


def test_mixture_identities() -> None:
    f = q.Mixture((0.7, 0.3), (q.StudentT(5.0, 0.0, 1.0), q.StudentT(4.0, -0.5, 3.0)))
    assert np.allclose(f.cdf(f.qf(U)), U, atol=1e-9)
    assert integrate.quad(lambda x: float(f.pdf(x)), -np.inf, np.inf)[0] == pytest.approx(1, abs=1e-6)


def test_hmm_fit_separates_regimes() -> None:
    rng = np.random.default_rng(4)
    true = q.StudentTHMM(np.array([[0.98, 0.02], [0.05, 0.95]]),
                         (q.StudentT(6.0, 0.0, 0.5), q.StudentT(6.0, 0.0, 2.0)))
    s, x = 0, []
    for _ in range(1500):
        x.append(float(true.comps[s].qf(rng.uniform())))
        s = int(rng.uniform() > true.P[s, s]) ^ s
    h = q.StudentTHMM.fit(np.array(x))
    assert h.comps[0].scale == pytest.approx(0.5, rel=0.25) and h.comps[1].scale == pytest.approx(2.0, rel=0.25)
    assert h.P[0, 0] > 0.9 and h.loglik(np.array(x)) > true.loglik(np.array(x)) - 10


def test_weighted_coverage_null_and_alternative() -> None:
    rng = np.random.default_rng(8)
    good = q.weighted_coverage(rng.uniform(size=2000))
    assert good["wcc_p"] > 0.001
    bad = q.weighted_coverage(np.clip(rng.uniform(size=2000) ** 1.4, 0, 1))  # forecast left tail too heavy
    assert bad["wcc_p"] < 1e-4 and bad["wcc_stat"] > 5 * good["wcc_stat"]


def test_composite_is_calibrated_and_detects() -> None:
    rng = np.random.default_rng(12)
    n = 400
    truth = [q.Normal(0, 1)] * n
    y = rng.standard_normal(n)
    good = q.null_calibrated(y, truth, n_sims=80, seed=1)
    bad = q.null_calibrated(y, [q.Normal(0, 0.7)] * n, n_sims=80, seed=1)
    assert good["composite_mc_p"] > 0.05 and bad["composite_mc_p"] < 0.05


def test_size_power_shapes() -> None:
    def dgp(n, rng):
        return rng.standard_normal(n), [q.Normal(0, 1)] * n
    res = q.size_power(dgp, {"ok": lambda t: t, "wide": lambda t: [q.Normal(0, 1.5)] * len(t)},
                       n=300, n_rep=60, seed=3)
    assert res["ok"]["lr_cc"] < 0.15 and res["ok"]["wcc_wald"] < 0.2
    assert res["wide"]["berkowitz_lr"] > 0.8


def test_refit_null_runs_and_is_uniformish() -> None:
    rng = np.random.default_rng(21)
    hist, y = rng.standard_normal(200), rng.standard_normal(150)

    def fc(past):
        w = past[-200:]
        return q.Normal(float(w.mean()), float(w.std()))
    r = q.refit_null(y, hist, fc, n_sims=25, seed=2)
    assert 0 < r["composite_mc_p"] <= 1 and r["berkowitz_lr_mc_p"] > 0.02


def test_gjr_forecasts_wrap_the_engine() -> None:
    rng = np.random.default_rng(5)
    r = 0.01 * rng.standard_t(6, 900) / np.sqrt(1.5)
    y, fc = q.gjr_forecasts(r, "skewt", block=63, min_train=504)
    assert len(y) == len(fc) == 900 - 504
    assert all(isinstance(f, q.HansenSkewT) for f in fc)
    res = q.evaluate(y, fc)
    assert 0 < res["hit_rate"] < 0.2
