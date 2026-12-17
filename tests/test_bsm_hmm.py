"""The 4-D regime model: exact filtering, atoms kept only for what they earn held out, simulation that
reproduces the chain, features and filters that never see ahead, and a spectral feed that leaves the engine
file alone."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from trading_live_claude.risk.spectral_var import ENGINE_DIR, engine_version, load_engine

be = load_engine()
sys.path.insert(0, str(ENGINE_DIR))
_spec = importlib.util.spec_from_file_location("bsm_hmm", Path(ENGINE_DIR) / "bsm_hmm.py")
hm = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules["bsm_hmm"] = hm
_spec.loader.exec_module(hm)  # type: ignore[union-attr]

TRUTH = hm._truth()
X_TRUE, S_TRUE = hm.sample_truth(TRUTH, 3000, seed=3)


def _small() -> tuple:
    rng = np.random.default_rng(1)
    h = hm.GaussianHMM(np.array([0.7, 0.3]), np.array([[0.9, 0.1], [0.2, 0.8]]),
                       rng.standard_normal((2, 4)) * 0.5, np.array([np.eye(4), 2 * np.eye(4)]))
    return h, rng.standard_normal((6, 4))


def test_forward_backward_is_exact_against_enumeration() -> None:
    h, X = _small()
    logB = h.log_emission(X)
    T = len(X)
    paths = list(np.ndindex(*(2,) * T))
    lp = np.array([math.log(h.pi[p[0]]) + logB[0, p[0]]
                   + sum(math.log(h.A[p[t - 1], p[t]]) + logB[t, p[t]] for t in range(1, T)) for p in paths])
    ll, alpha, gamma, xi = hm.forward_backward(logB, h.pi, h.A)
    assert ll == pytest.approx(np.logaddexp.reduce(lp), abs=1e-10)
    w = np.exp(lp - np.logaddexp.reduce(lp))
    for t in range(T):
        exact = [w[[p[t] == k for p in paths]].sum() for k in range(2)]
        assert np.allclose(gamma[t], exact)
    assert np.allclose(xi.sum(axis=1), gamma[:-1].sum(axis=0))
    assert hm.predictive(h, X, h.pi).sum() == pytest.approx(ll, abs=1e-10)
    assert np.allclose(alpha.sum(axis=1), 1.0)


def test_emission_matches_scipy() -> None:
    from scipy.stats import multivariate_normal

    for k in range(TRUTH.K):
        want = multivariate_normal(TRUTH.mu[k], TRUTH.cov[k]).logpdf(X_TRUE[:50])
        assert np.allclose(TRUTH.log_emission(X_TRUE[:50])[:, k], want)


def test_a_known_three_regime_model_is_recovered() -> None:
    h = hm.fit_hmm(X_TRUE, 3, n_init=3, seed=0)
    assert np.allclose(np.sqrt(h.cov[:, 0, 0]), np.sqrt(TRUTH.cov[:, 0, 0]), rtol=0.15)
    stay = np.array([np.mean(S_TRUE[1:][S_TRUE[:-1] == k] == k) for k in range(3)])
    assert np.allclose(np.diag(h.A), stay, atol=0.04)
    assert np.allclose(h.A.sum(axis=1), 1.0) and h.pi.sum() == pytest.approx(1.0)
    _, _, g, _ = hm.forward_backward(h.log_emission(X_TRUE), h.pi, h.A)
    assert (g.argmax(1) == S_TRUE).mean() > 0.85
    assert [len(r) for r in h.resid] == list(np.bincount(g.argmax(1), minlength=3))


def test_selection_keeps_the_true_atoms_and_no_more() -> None:
    sel = hm.select_atoms(X_TRUE, k_max=5, n_init=2, seed=0, log=lambda *a: None)
    assert sel.K == 3 and sel.model.K == 3
    assert [row["K"] for row in sel.table] == [1, 2, 3, 4, 5]
    assert [row["kept"] for row in sel.table] == [True, True, True, False, False]
    assert all(row["min_contribution"] >= 0.005 for row in sel.table if row["kept"] and row["K"] > 1)


def test_selection_never_passes_k_max_and_one_regime_data_keeps_one() -> None:
    X = np.random.default_rng(4).standard_normal((800, 4))
    sel = hm.select_atoms(X, k_max=3, n_init=2, seed=0, log=lambda *a: None)
    assert sel.K == 1 and len(sel.table) <= 3
    with pytest.raises(SystemExit):
        hm.main(["--k-max", str(hm.K_MAX + 1)])
    assert hm.K_MAX == 10


def test_too_few_rows_are_refused() -> None:
    with pytest.raises(ValueError):
        hm.fit_hmm(X_TRUE[:60], 3)


def test_dropping_an_atom_renormalises_and_true_atoms_earn_their_place() -> None:
    d = hm.drop_atom(TRUTH, 2)
    assert d.K == 2 and np.allclose(d.A.sum(axis=1), 1.0) and d.pi.sum() == pytest.approx(1.0)
    assert np.array_equal(d.mu, TRUTH.mu[:2])
    contrib = hm.atom_contributions(TRUTH, X_TRUE[2000:])
    assert contrib.shape == (3,) and np.all(contrib > 0.005)


def test_simulation_follows_the_chain_from_the_origin() -> None:
    post = np.array([0.2, 0.3, 0.5])
    X, st = hm.simulate(TRUTH, post, 2, 200_000, seed=5)
    occ = np.bincount(st[:, 0], minlength=3) / len(st)
    assert np.allclose(occ, post @ TRUTH.A, atol=0.005)
    pair = np.zeros((3, 3))
    np.add.at(pair, (st[:, 0], st[:, 1]), 1)
    assert np.allclose(pair / pair.sum(axis=1, keepdims=True), TRUTH.A, atol=0.01)
    for k in range(3):
        rows = X[st[:, 0] == k, 0]
        assert np.allclose(rows.mean(0), TRUTH.mu[k], atol=0.05 * np.sqrt(np.diag(TRUTH.cov[k])).max())
        sd_true = np.sqrt(np.diag(TRUTH.cov[k]))
        assert np.allclose(rows.std(0), sd_true, rtol=0.03)
        assert np.allclose(np.corrcoef(rows.T), TRUTH.cov[k] / np.outer(sd_true, sd_true), atol=0.03)


def test_fhs_shocks_are_the_regime_residuals_recoloured() -> None:
    h = hm.fit_hmm(X_TRUE, 3, n_init=2, seed=0)
    X, st = hm.simulate(h, np.eye(3)[0], 1, 500, seed=9, shocks="fhs")
    L = h.chol()
    z = np.linalg.solve(L[0], (X[:, 0] - h.mu[0]).T).T
    pool = {tuple(np.round(r, 9)) for r in h.resid[0]}
    on0 = st[:, 0] == 0
    assert on0.any() and all(tuple(np.round(r, 9)) in pool for r in z[on0])


def test_state_paths_compound_the_two_state_variables() -> None:
    X = np.zeros((2, 3, 4))
    X[:, :, 0] = 0.01
    X[:, :, 1] = -0.1
    Sp, Vp = hm.state_paths(X, 100.0, 20.0)
    assert Sp.shape == (2, 4) and Sp[0, 0] == 100.0 and Sp[0, -1] == pytest.approx(100 * math.exp(0.03))
    assert Vp[1, -1] == pytest.approx(20 * math.exp(-0.3))


def test_features_and_filters_never_see_ahead() -> None:
    _, S, V = be.synthetic_market(n=900, seed=3)
    F1 = hm.features(S, V, min_train=504)
    S2, V2 = S.copy(), V.copy()
    S2[700:] *= 1.3
    V2[700:] *= 2.0
    F2 = hm.features(S2, V2, min_train=504)
    assert np.array_equal(F1.t, F2.t)
    early = F1.t < 699
    assert np.allclose(F1.X[early], F2.X[early])
    assert not np.allclose(F1.X[F1.t == 699], F2.X[F2.t == 699])
    assert F1.X.shape[1] == len(hm.VARIABLES) == 4 and F1.t.min() >= 504
    _, a1 = hm.filtered(TRUTH, X_TRUE)
    X2 = X_TRUE.copy()
    X2[1500:] += 1.0
    _, a2 = hm.filtered(TRUTH, X2)
    assert np.allclose(a1[:1500], a2[:1500]) and not np.allclose(a1[1500], a2[1500])


def test_bad_prices_are_refused() -> None:
    with pytest.raises(ValueError):
        hm.features(np.array([1.0, 2.0, -1.0]), np.array([10.0, 10.0, 10.0]))


def test_spectral_feed_whitens_the_regime_shocks() -> None:
    _, S, V = be.synthetic_market(n=900, seed=3)
    F = hm.features(S, V, min_train=504)
    h = hm.fit_hmm(F.X, 2, n_init=2)
    _, alpha = hm.filtered(h, F.X, h.pi)
    model = be.BSMDigital(strike=float(S[-1]), expiry=21 / be.TRADING_DAYS, skew=-0.3)
    fd = hm.spectral_feed(h, alpha[-1], float(S[-1]), float(V[-1]), model, 5, n=6000)
    assert np.allclose(np.cov(fd["z_hmm"].T), np.eye(2), atol=1e-8)
    for name in ("hmm", "gaussian"):
        assert set(fd[name]["var"]) == {0.95, 0.99}
        assert all(np.isfinite(v) for v in fd[name]["var"].values())
        assert fd[name]["var"][0.99] >= fd[name]["var"][0.95]


def test_export_is_what_a_page_reads(tmp_path: Path) -> None:
    post = np.array([0.1, 0.2, 0.7])
    doc = hm.export_json(TRUTH, post, 252, "truth", tmp_path / "hmm.json")
    back = json.loads((tmp_path / "hmm.json").read_text())
    assert back == json.loads(json.dumps(doc))
    assert back["K"] == 3 and len(back["atoms"]) == 3 and back["variables"] == list(hm.VARIABLES)
    assert np.allclose(np.sum(back["A"], axis=1), 1.0) and sum(back["now"]) == pytest.approx(1.0)
    assert back["atoms"][2]["sd_r"] == pytest.approx(0.028)
    assert back["atoms"][0]["duration_days"] == pytest.approx(1 / 0.03)


def test_the_gate_still_hashes_only_the_engine_file() -> None:
    want = hashlib.sha256((Path(ENGINE_DIR) / "bsm_event.py").read_bytes()).hexdigest()[:16]
    assert engine_version() == want
