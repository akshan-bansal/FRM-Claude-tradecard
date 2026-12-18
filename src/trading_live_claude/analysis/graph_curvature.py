"""Edge curvature of the asset graph and what it tells about the clusters (field models, Step 3).

RESEARCH ONLY. Nothing here places, sizes or gates an order, and the Router, gates and runners never
import it. Wiring it into any order path needs a pre-registered test it has passed plus the user's
go-ahead (NEXT_SESSION.md, "Field models"; pre-registration in docs/FIELD_STEP3_CURVATURE_PREREG.md).

The graph. Each decision day, the correlation of the trailing ``window`` bars with its top ``remove``
eigencomponents taken out and rescaled to a unit diagonal (Step 2's market-mode-removed graph,
``laplacian_waves.remove_top_modes``), weights its positive part above ``floor``.

Curvature, two kinds, staged (the user's choice, 2026-12-18): Forman-Ricci first, Ollivier-Ricci built
beside it with a memory of its transport solutions, to take over once Forman's run has given experience.

- Forman-Ricci (Sreejith et al. 2016, node weights 1, no triangle term): for an edge ``e = (u, v)``,
  ``F(e) = w_e (2 / w_e - sum_{e' at u, e' != e} 1 / sqrt(w_e w_e') - sum_{e'' at v, e'' != e} 1 / sqrt(w_e w_e''))``.
  Closed form and instant. On an unweighted graph it is ``4 - deg(u) - deg(v)``, so on a dense graph it
  mostly reads degree.
- Ollivier-Ricci (Ollivier 2009; Sandhu et al. 2016 for markets): ``kappa(u, v) = 1 - W1(m_u, m_v) / d(u, v)``,
  with the lazy walk ``m_u = alpha delta_u + (1 - alpha) w_u. / sum w_u.``, the ground distance the
  shortest path with edge length ``sqrt(2 (1 - w))`` (the correlation distance), and ``W1`` the optimal
  transport cost (a linear program). Weights are quantised to ``quantum`` first, and every solved
  transport is kept in an ``OllivierMemory`` keyed by the exact quantised inputs, so a neighbourhood
  seen before is looked up, never re-solved: the answer is the same either way.

Positive curvature marks tight clusters; negative marks bridge edges where contagion crosses clusters.

The test (frozen separately, run on unseen bars). Clusters: the sign of the training graph's Fiedler
vector. Target: the change in mean cross-cluster correlation, the next ``horizon`` bars against the
trailing ``horizon`` bars, cut into training terciles. Baseline: forecaster B's own two inputs
(``gjr_vol``, ``vol_premium``, here the basket mean; ``basket_b_atoms``) in B's own model (multinomial
logistic, ``quantum.panel.fit_softmax``, walk-forward refits), plus the current cross-cluster
correlation in both models: the target mean-reverts by construction, and any statistic of the trailing
window (curvature included) would otherwise win by proxying that reversion (a no-signal test found it).
Challenger: the same model with the curvature change and the negative-edge share added. Two-sided: the logistic model may use the
curvature in either direction; the sign it found is reported.

Lookahead. A decision row at bar t reads bars up to t. Its target reads bars t+1..t+horizon and so is
unknown until bar t+horizon: a refit uses only rows whose target had matured by its own decision day.

Pure numpy, pandas and scipy, no I/O. Unknown is NaN or None, never 0.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from types import ModuleType
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize

from trading_live_claude.analysis.graph_diffusion import adjacency_from_corr, normalized_laplacian
from trading_live_claude.analysis.laplacian_waves import remove_top_modes
from trading_live_claude.quantum.panel import fit_softmax, predict_softmax

FloatArray = npt.NDArray[np.float64]
Kind = Literal["forman", "ollivier"]

TD = 252          # trading days a year, as forecaster B uses
B_MIN_TRAIN = 504  # B's first GJR fit needs this many returns (quantum.atoms.MIN_TRAIN)


# ---- curvature ---------------------------------------------------------------------------------

def residual_graph(window: pd.DataFrame | FloatArray, *, remove: int = 1, floor: float = 0.0) -> FloatArray:
    """Weights from one window of returns: correlation, top ``remove`` modes out, positive part above ``floor``."""
    x = np.asarray(window, dtype=np.float64)
    corr = np.atleast_2d(np.asarray(np.corrcoef(x, rowvar=False), dtype=np.float64))
    if not np.isfinite(corr).all():
        raise ValueError("a column is constant or missing in this window")
    return adjacency_from_corr(remove_top_modes(corr, remove), floor=floor)


def forman_ricci(w: FloatArray) -> FloatArray:
    """Forman-Ricci curvature per edge (symmetric matrix); NaN where there is no edge."""
    n = w.shape[0]
    out = np.full((n, n), np.nan)
    with np.errstate(divide="ignore"):
        inv_sqrt = np.where(w > 0, 1.0 / np.sqrt(np.where(w > 0, w, 1.0)), 0.0)
    row = inv_sqrt.sum(axis=1)
    iu, ju = np.nonzero(np.triu(w > 0, 1))
    for i, j in zip(iu, ju, strict=True):
        we = w[i, j]
        s = 1.0 / np.sqrt(we)
        f = we * (2.0 / we - s * (row[i] - s) - s * (row[j] - s))
        out[i, j] = out[j, i] = f
    return out


def graph_distances(w: FloatArray) -> FloatArray:
    """All-pairs shortest path with edge length ``sqrt(2 (1 - w))``; inf between components."""
    n = w.shape[0]
    d = np.where(w > 0, np.sqrt(np.clip(2.0 * (1.0 - w), 0.0, None)), np.inf)
    np.fill_diagonal(d, 0.0)
    for k in range(n):
        d = np.minimum(d, d[:, k:k + 1] + d[k:k + 1, :])
    return np.asarray(d, dtype=np.float64)


@dataclass
class OllivierMemory:
    """Solved transports, keyed by their exact quantised inputs. Hits return the stored cost unchanged."""

    store: dict[bytes, float] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def cost(self, key: bytes, solve: Callable[[], float]) -> float:
        if key in self.store:
            self.hits += 1
            return self.store[key]
        self.misses += 1
        value = solve()
        self.store[key] = value
        return value


def _w1(mu: FloatArray, nu: FloatArray, cost: FloatArray) -> float:
    """Earth mover's distance between two discrete measures by linear programming (HiGHS)."""
    a, b = len(mu), len(nu)
    rows = np.zeros((a + b, a * b))
    for i in range(a):
        rows[i, i * b:(i + 1) * b] = 1.0
    for j in range(b):
        rows[a + j, j::b] = 1.0
    res = optimize.linprog(cost.ravel(), A_eq=rows, b_eq=np.concatenate([mu, nu]), bounds=(0, None),
                           method="highs")
    if not res.success:
        raise RuntimeError(f"transport did not solve: {res.message}")
    return float(res.fun)


def ollivier_ricci(w: FloatArray, *, alpha: float = 0.5, quantum: float = 0.01,
                   memory: OllivierMemory | None = None) -> FloatArray:
    """Ollivier-Ricci curvature per edge on weights quantised to ``quantum``; NaN where there is no edge."""
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    wq = np.round(w / quantum) * quantum
    wq[wq < quantum / 2] = 0.0
    n = wq.shape[0]
    d = graph_distances(wq)
    mem = memory if memory is not None else OllivierMemory()
    out = np.full((n, n), np.nan)

    def measure(u: int) -> tuple[npt.NDArray[np.int64], FloatArray]:
        nb = np.flatnonzero(wq[u] > 0)
        support = np.concatenate([[u], nb]).astype(np.int64)
        mass = np.concatenate([[alpha], (1.0 - alpha) * wq[u, nb] / wq[u, nb].sum()])
        return support, mass

    iu, ju = np.nonzero(np.triu(wq > 0, 1))
    for i, j in zip(iu, ju, strict=True):
        si, mi = measure(int(i))
        sj, mj = measure(int(j))
        sub = d[np.ix_(si, sj)]
        key = b"".join(np.ascontiguousarray(x).tobytes() for x in (mi, mj, sub, np.array([alpha])))
        w1 = mem.cost(key, partial(_w1, mi, mj, sub))
        out[i, j] = out[j, i] = 1.0 - w1 / d[i, j]
    return out


def summarise(k: FloatArray) -> tuple[float, float, int]:
    """Mean edge curvature, share of negative edges, number of edges (NaN, NaN, 0 with no edges)."""
    v = k[np.triu_indices_from(k, 1)]
    v = v[~np.isnan(v)]
    if not len(v):
        return float("nan"), float("nan"), 0
    return float(v.mean()), float((v < 0).mean()), len(v)


def curvature_at(returns: pd.DataFrame, bars: npt.ArrayLike, *, window: int = 63, kind: Kind = "forman",
                 remove: int = 1, floor: float = 0.0, memory: OllivierMemory | None = None) -> pd.DataFrame:
    """Curvature summary at each bar position in ``bars``, from returns rows ``t-window+1 .. t`` only."""
    x = returns.to_numpy(dtype=np.float64)
    rows: list[tuple[float, float, int]] = []
    idx = []
    for t in np.asarray(bars, dtype=np.int64):
        idx.append(returns.index[t])
        if t + 1 < window:
            rows.append((float("nan"), float("nan"), 0))
            continue
        w = residual_graph(x[t + 1 - window:t + 1], remove=remove, floor=floor)
        k = forman_ricci(w) if kind == "forman" else ollivier_ricci(w, memory=memory)
        rows.append(summarise(k))
    return pd.DataFrame(rows, index=idx, columns=["mean_curvature", "negative_share", "edges"])


# ---- clusters and the target -------------------------------------------------------------------

def fiedler_split(w: FloatArray) -> npt.NDArray[np.bool_] | None:
    """Two clusters by the sign of the Fiedler vector (the first non-zero mode); None if one is empty."""
    vals, vecs = np.linalg.eigh(normalized_laplacian(w))
    nonzero = np.flatnonzero(vals > 1e-9)
    if not len(nonzero):
        return None
    v = vecs[:, nonzero[0]]
    side = v > 0 if v[np.argmax(np.abs(v))] > 0 else v < 0
    return side if 0 < side.sum() < len(side) else None


def cross_cluster_corr(window: FloatArray, side: npt.NDArray[np.bool_]) -> float:
    """Mean correlation between assets on opposite sides, over one window of returns."""
    c = np.atleast_2d(np.asarray(np.corrcoef(np.asarray(window, dtype=np.float64), rowvar=False)))
    return float(c[np.ix_(side, ~side)].mean())


def design(returns: pd.DataFrame, side: npt.NDArray[np.bool_], curvature: pd.DataFrame,
           baseline: pd.DataFrame, bars: npt.ArrayLike, *, horizon: int = 20) -> pd.DataFrame:
    """One row per decision bar: baseline inputs, curvature inputs and the (possibly unknown) target.

    ``curvature`` is indexed like ``returns`` at the decision bars; its change is against the decision
    bar ``horizon`` bars earlier. The target is NaN when the next ``horizon`` bars are not all there."""
    x = returns.to_numpy(dtype=np.float64)
    n = len(x)
    out = []
    for t in np.asarray(bars, dtype=np.int64):
        if t + 1 < horizon:
            continue
        here, back = returns.index[t], (returns.index[t - horizon] if t >= horizon else None)
        k_now = curvature.at[here, "mean_curvature"] if here in curvature.index else np.nan
        k_then = curvature.at[back, "mean_curvature"] if back is not None and back in curvature.index else np.nan
        trail = cross_cluster_corr(x[t + 1 - horizon:t + 1], side)
        y = (cross_cluster_corr(x[t + 1:t + 1 + horizon], side) - trail) if t + horizon < n else np.nan
        row = {"bar": int(t), "date": here, **{c: float(baseline.at[here, c]) for c in baseline.columns},
               "curvature_change": float(k_now - k_then),
               "negative_share": float(curvature.at[here, "negative_share"]) if here in curvature.index else np.nan,
               "cross_now": trail, "target": float(y)}
        out.append(row)
    return pd.DataFrame(out).set_index("date")


def basket_b_atoms(closes: pd.DataFrame, engine: ModuleType | None = None) -> pd.DataFrame:
    """Forecaster B's two inputs per bar, averaged over the basket, built exactly as ``quantum.atoms`` does
    for an underlying with no vol index: ``gjr_vol`` from ``walk_forward_gjr(returns, 63, 504)`` and
    ``vol_premium = log(stand-in / gjr_vol)``, the stand-in being ``gjr_vol_index`` (the engine's own).

    Indexed like ``closes``; value t uses closes up to t. NaN until B's first fit."""
    if engine is None:
        from trading_live_claude.risk.spectral_var import load_engine
        engine = load_engine()
    gv, vp = [], []
    for col in closes.columns:
        s = closes[col].to_numpy(dtype=np.float64)
        wf = engine.walk_forward_gjr(np.diff(np.log(s)), 63, B_MIN_TRAIN)
        vol = np.sqrt(TD * np.asarray(wf.sigma2, dtype=np.float64))
        stand_in = np.asarray(engine.gjr_vol_index(s, TD), dtype=np.float64) / 100.0
        with np.errstate(invalid="ignore", divide="ignore"):
            prem = np.where((stand_in > 0) & (vol > 0), np.log(stand_in / vol), np.nan)
        gv.append(vol)
        vp.append(prem)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns before B's first fit
        return pd.DataFrame({"gjr_vol": np.nanmean(np.vstack(gv), axis=0),
                             "vol_premium": np.nanmean(np.vstack(vp), axis=0)}, index=closes.index)


# ---- the walk-forward comparison ---------------------------------------------------------------

def _terciles(y_tr: FloatArray, y: FloatArray) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    cuts = np.quantile(y_tr, [1 / 3, 2 / 3])
    return np.digitize(y_tr, cuts).astype(np.int64), np.digitize(y, cuts).astype(np.int64)


def _week_bootstrap(d: FloatArray, *, block: int, reps: int, seed: int,
                    level: float = 0.95) -> tuple[float, float, float]:
    """Mean and a circular-block bootstrap interval over decision rows (overlapping targets)."""
    n = len(d)
    if n < 2 * block:
        return float(d.mean()) if n else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, nb))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(reps, -1)[:, :n]
    means = d[idx].mean(axis=1)
    q = (1.0 - level) / 2.0
    return float(d.mean()), float(np.quantile(means, q)), float(np.quantile(means, 1.0 - q))


@dataclass(frozen=True)
class CurvatureReport:
    n_eval: int
    logloss_baseline: float
    logloss_challenger: float
    gain: float                  # baseline minus challenger log loss per row: > 0 means curvature helps
    gain_lo: float
    gain_hi: float
    curvature_sign: float        # last refit: weight of curvature_change on the "rise" class minus "fall"
    refits: int


BASELINE_COLS = ("gjr_vol", "vol_premium", "cross_now")
CHALLENGER_COLS = (*BASELINE_COLS, "curvature_change", "negative_share")


def evaluate_curvature(rows: pd.DataFrame, *, first_eval: int, refit_every: int = 13, horizon_rows: int = 4,
                       l2: float = 1.0, min_train: int = 30, block: int = 8, reps: int = 5000,
                       seed: int = 20261128) -> CurvatureReport:
    """Walk forward over the decision rows of ``design``: refit every ``refit_every`` rows from row
    ``first_eval`` on, each refit seeing only rows whose target matured by its decision day (at least
    ``horizon_rows`` rows back). Scores the log loss of B's inputs and the current level against the
    same plus curvature."""
    feats_b, feats_c = list(BASELINE_COLS), list(CHALLENGER_COLS)
    y = rows["target"].to_numpy(dtype=np.float64)
    xb, xc = rows[feats_b].to_numpy(dtype=np.float64), rows[feats_c].to_numpy(dtype=np.float64)
    lb, lc, sign, refits = [], [], float("nan"), 0
    for b in range(first_eval, len(rows), refit_every):
        ev = np.arange(b, min(b + refit_every, len(rows)))
        tr = np.arange(0, max(b - horizon_rows + 1, 0))
        ok = tr[np.isfinite(y[tr]) & np.isfinite(xc[tr]).all(axis=1)]
        if len(ok) < min_train:
            continue
        refits += 1
        c_tr, c_all = _terciles(y[ok], np.where(np.isfinite(y), y, 0.0))
        fits = []
        for x in (xb, xc):
            mu, sd = x[ok].mean(0), x[ok].std(0)
            sd = np.where(sd > 0, sd, 1.0)
            w, bias = fit_softmax((x[ok] - mu) / sd, c_tr, 3, l2)
            fits.append((w, bias, mu, sd))
        sign = float(fits[1][0][3, 2] - fits[1][0][3, 0])
        for i in ev:
            if not (np.isfinite(y[i]) and np.isfinite(xc[i]).all()):
                continue
            ps = [predict_softmax(((x[i:i + 1] - mu) / sd), w, bias)[0] for x, (w, bias, mu, sd)
                  in zip((xb, xc), fits, strict=True)]
            lb.append(-np.log(max(ps[0][c_all[i]], 1e-12)))
            lc.append(-np.log(max(ps[1][c_all[i]], 1e-12)))
    if not lb:
        nan = float("nan")
        return CurvatureReport(0, nan, nan, nan, nan, nan, nan, refits)
    d = np.asarray(lb) - np.asarray(lc)
    m, lo, hi = _week_bootstrap(d, block=block, reps=reps, seed=seed)
    return CurvatureReport(len(d), float(np.mean(lb)), float(np.mean(lc)), m, lo, hi, sign, refits)


# ---- descriptive: tendencies on the return surface ---------------------------------------------

def surface_tendencies(returns: pd.DataFrame, order: npt.ArrayLike, horizons: tuple[int, ...] = (1, 5, 20, 63),
                       *, tol: float = 1e-12) -> dict[str, int]:
    """Classify interior points of the surface (horizon x symbol, symbols in ``order``, e.g. along the
    Fiedler vector) by the signs of its discrete Hessian: peak, pit, saddle, or flat-ish (ridge or valley).

    Value at horizon h for a symbol is its trailing h-bar log return at the last bar. Descriptive only."""
    x = returns.to_numpy(dtype=np.float64)[:, np.asarray(order, dtype=np.int64)]
    surf = np.stack([x[-h:].sum(axis=0) for h in horizons])
    counts = {"peak": 0, "pit": 0, "saddle": 0, "ridge_or_valley": 0}
    for a in range(1, surf.shape[0] - 1):
        for b in range(1, surf.shape[1] - 1):
            fhh = surf[a + 1, b] - 2 * surf[a, b] + surf[a - 1, b]
            fss = surf[a, b + 1] - 2 * surf[a, b] + surf[a, b - 1]
            fhs = (surf[a + 1, b + 1] - surf[a + 1, b - 1] - surf[a - 1, b + 1] + surf[a - 1, b - 1]) / 4.0
            det, tr = fhh * fss - fhs * fhs, fhh + fss
            if abs(det) <= tol:
                counts["ridge_or_valley"] += 1
            elif det < 0:
                counts["saddle"] += 1
            elif tr < 0:
                counts["peak"] += 1
            else:
                counts["pit"] += 1
    return counts
