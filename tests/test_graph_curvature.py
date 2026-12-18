"""Field models, Step 3: graph curvature. Known graphs, the transport memory, lookahead, maturity, B's inputs."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.analysis import graph_curvature as gc


def _unit(edges: list[tuple[int, int]], n: int, w: float = 1.0) -> np.ndarray:
    a = np.zeros((n, n))
    for i, j in edges:
        a[i, j] = a[j, i] = w
    return a


def _two_triangles_and_a_bridge(w: float = 0.6) -> np.ndarray:
    return _unit([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)], 6, w)


def test_forman_reads_four_minus_degrees_on_an_unweighted_graph() -> None:
    k4 = gc.forman_ricci(_unit([(i, j) for i in range(4) for j in range(i + 1, 4)], 4))
    assert np.allclose(k4[np.triu_indices(4, 1)], 4 - 3 - 3)
    path = gc.forman_ricci(_unit([(0, 1), (1, 2)], 3))
    assert path[0, 1] == pytest.approx(4 - 1 - 2) and np.isnan(path[0, 2])


def test_distances_are_shortest_correlation_paths() -> None:
    d = gc.graph_distances(_unit([(0, 1), (1, 2)], 4, 0.5))
    assert d[0, 1] == pytest.approx(1.0) and d[0, 2] == pytest.approx(2.0) and np.isinf(d[0, 3])


def test_ollivier_marks_the_bridge_below_the_clusters_and_memory_changes_nothing() -> None:
    w = _two_triangles_and_a_bridge()
    mem = gc.OllivierMemory()
    k = gc.ollivier_ricci(w, memory=mem)
    assert k[2, 3] < k[0, 1] and k[2, 3] < k[4, 5]        # the bridge is the least curved edge
    first = mem.misses
    again = gc.ollivier_ricci(w, memory=mem)
    np.testing.assert_array_equal(np.nan_to_num(k), np.nan_to_num(again))
    assert mem.misses == first and mem.hits >= 7          # every transport was remembered
    with pytest.raises(ValueError):
        gc.ollivier_ricci(w, alpha=1.0)


def test_fiedler_split_and_cross_cluster_correlation() -> None:
    side = gc.fiedler_split(_two_triangles_and_a_bridge())
    assert side is not None and set(np.flatnonzero(side)) in ({0, 1, 2}, {3, 4, 5})
    rng = np.random.default_rng(0)
    f = rng.normal(size=(2000, 2))
    x = np.column_stack([f[:, 0] + 0.3 * rng.normal(size=2000) for _ in range(3)]
                        + [f[:, 1] + 0.3 * rng.normal(size=2000) for _ in range(3)])
    assert abs(gc.cross_cluster_corr(x, np.array([True] * 3 + [False] * 3))) < 0.1


def test_surface_tendencies_count_every_interior_point() -> None:
    r = pd.DataFrame(np.random.default_rng(1).normal(size=(100, 6)))
    c = gc.surface_tendencies(r, order=range(6))
    assert sum(c.values()) == (4 - 2) * (6 - 2)


def _regimes(t: int, *, seed: int, planted: bool, per: int = 5, phase: int = 40) -> pd.DataFrame:
    """Two clusters. When ``planted``, every so often bridges open between the clusters for ``phase`` bars
    (asset k of one cluster couples with asset k of the other, the mean cross level held at zero), then the
    two clusters couple for ``phase`` bars: the curvature change comes first, the cross-cluster rise after."""
    rng = np.random.default_rng(seed)
    n = 2 * per
    side = np.repeat([0, 1], per)
    state = np.zeros(t, dtype=int)
    i = phase
    while i < t - 2 * phase:
        if planted and rng.random() < 0.5:
            state[i:i + phase], state[i + phase:i + 2 * phase] = 1, 2
        i += 3 * phase
    out = np.zeros((t, n))
    params = {0: (0.6, 0.0, 0.0), 1: (0.6, -0.075, 0.3), 2: (0.6, 0.5, 0.5)}  # state 1: mean cross level stays 0
    for s, (within, cross, bridge) in params.items():
        c = np.where(side[:, None] == side[None, :], within, cross)
        for k in range(per):                                 # bridges: asset k of cluster 0 with asset k of 1
            c[k, per + k] = c[per + k, k] = bridge if bridge else cross
        np.fill_diagonal(c, 1.0)
        chol = np.linalg.cholesky(c)
        m = state == s
        out[m] = rng.normal(size=(int(m.sum()), n)) @ chol.T
    return pd.DataFrame(out, index=pd.bdate_range("2015-01-01", periods=t), columns=[f"S{k}" for k in range(n)])


def _rows(r: pd.DataFrame, seed: int) -> pd.DataFrame:
    bars = np.arange(0, len(r), 5)
    curv = gc.curvature_at(r, bars, window=20, remove=1)
    side = gc.fiedler_split(gc.residual_graph(r.iloc[:400], remove=0))
    assert side is not None
    noise = np.random.default_rng(seed).normal(size=(len(r), 2))
    base = pd.DataFrame(noise, index=r.index, columns=["gjr_vol", "vol_premium"])
    return gc.design(r, side, curv, base, bars, horizon=20)


def test_curvature_tells_a_hub_precursor_from_calm() -> None:
    """A hub asset linking to the whole other cluster: Forman separates it from calm on 60-bar windows."""
    per, rng = 5, np.random.default_rng(0)
    side = np.repeat([0, 1], per)

    def corr(cross: float, hub: float) -> np.ndarray:
        c = np.where(side[:, None] == side[None, :], 0.6, cross)
        if hub:
            c[0, per:] = c[per:, 0] = hub
        np.fill_diagonal(c, 1.0)
        return c

    def readings(c: np.ndarray) -> np.ndarray:
        chol = np.linalg.cholesky(c)
        return np.array([gc.summarise(gc.forman_ricci(gc.residual_graph(rng.normal(size=(60, 2 * per)) @ chol.T,
                                                                          remove=0)))[0] for _ in range(40)])

    calm, hub = readings(corr(0.0, 0.0)), readings(corr(-0.1, 0.4))
    assert (hub.mean() - calm.mean()) / calm.std() > 0.5


def test_a_target_that_follows_curvature_is_found_end_to_end() -> None:
    """Semi-planted: curvature is computed from returns as in a run; the target is built to follow its
    change (plus mean reversion and noise). Checks everything downstream of the curvature. Measured in
    session: a fully planted regime lead moved curvature by about one sd and did not survive into a
    tercile forecast, so the frozen test is recorded as low-powered (docs/FIELD_STEP3_CURVATURE_PREREG.md)."""
    rows = _rows(_regimes(6000, seed=2, planted=True), seed=2)
    cc = rows["curvature_change"]
    noise = np.random.default_rng(12).normal(0.0, 1.0, len(rows))
    rows["target"] = np.where(rows["target"].notna(), -0.6 * (cc - cc.mean()) / cc.std() - 0.3 * rows["cross_now"]
                              + noise, np.nan)
    rep = gc.evaluate_curvature(rows, first_eval=300, reps=500)
    assert rep.refits > 0 and rep.n_eval > 500
    assert rep.gain_lo > 0                                  # the whole interval says curvature helps
    assert rep.curvature_sign < 0                           # and it learned the planted direction


def test_no_lead_gives_no_gain() -> None:
    rows = _rows(_regimes(6000, seed=3, planted=False), seed=3)
    rep = gc.evaluate_curvature(rows, first_eval=300, reps=500)
    assert rep.gain_lo <= 0.0                               # no false gain; two idle inputs may cost a little


def test_design_never_reads_a_later_bar() -> None:
    r = _regimes(1200, seed=4, planted=True)
    rows = _rows(r, seed=4)
    t = 600
    bent = r.copy()
    bent.iloc[t + 1:] = bent.iloc[t + 1:] * 40.0 + 3.0
    after = _rows(bent, seed=4)
    early = rows["bar"] <= t
    feats = ["gjr_vol", "vol_premium", "curvature_change", "negative_share", "cross_now"]
    pd.testing.assert_frame_equal(rows.loc[early, feats], after.loc[early, feats])
    matured = rows["bar"] + 20 <= t
    pd.testing.assert_series_equal(rows.loc[matured, "target"], after.loc[matured, "target"])
    assert rows["target"].iloc[-1:].isna().all()             # the last row's next 20 bars are not there


def test_a_refit_sees_only_matured_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(_regimes(3000, seed=5, planted=True), seed=5)
    seen: list[int] = []
    real = gc.fit_softmax

    def spy(x: np.ndarray, c: np.ndarray, k: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
        seen.append(len(x))
        return real(x, c, k, lam)

    monkeypatch.setattr(gc, "fit_softmax", spy)
    rep = gc.evaluate_curvature(rows, first_eval=200, refit_every=50, horizon_rows=4, reps=50)
    valid = (rows["target"].notna() & rows[list(gc.CHALLENGER_COLS)].notna().all(axis=1)).to_numpy()
    starts = list(range(200, len(rows), 50))[: rep.refits]
    assert seen[::2] == [int(valid[: b - 3].sum()) for b in starts]   # rows 0 .. b-4 only: the last 3 are unmatured


def test_basket_b_atoms_align_and_never_read_ahead() -> None:
    def wf(r: np.ndarray, block: int, min_train: int) -> SimpleNamespace:
        s2 = np.full(len(r) + 1, np.nan)
        for t in range(min_train, len(r) + 1):
            s2[t] = float(np.var(r[:t]))
        return SimpleNamespace(sigma2=s2)

    eng = SimpleNamespace(walk_forward_gjr=wf, gjr_vol_index=lambda s, td: np.full(len(s), 20.0))
    idx = pd.bdate_range("2020-01-01", periods=600)
    closes = pd.DataFrame(np.exp(np.cumsum(np.random.default_rng(6).normal(0, 0.01, (600, 2)), 0)),
                          index=idx, columns=["A", "B"])
    out = gc.basket_b_atoms(closes, engine=eng)  # type: ignore[arg-type]
    assert out.index.equals(idx)
    assert out["gjr_vol"].iloc[: gc.B_MIN_TRAIN].isna().all() and out["gjr_vol"].iloc[gc.B_MIN_TRAIN:].notna().all()
    bent = closes.copy()
    bent.iloc[550:] *= 3.0
    after = gc.basket_b_atoms(bent, engine=eng)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(out.iloc[:550], after.iloc[:550])
