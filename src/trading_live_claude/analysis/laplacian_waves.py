"""Laplacian waves on the asset graph: spectral modes and their propagation (field models, Step 2).

RESEARCH ONLY. Nothing here places, sizes or gates an order, and the Router, gates and runners never
import it. Wiring it into any order path needs a pre-registered test it has passed plus the user's
go-ahead (NEXT_SESSION.md, "Field models"; pre-registration in docs/FIELD_STEP2_WAVES_PREREG.md).

The graph. Step 1 found the plain correlation graph nearly uniform: one market mode linked 98% of the
crypto pairs, so diffusion on it only smoothed toward the market. This step takes the top ``remove``
eigencomponents out of the training correlation and rescales what is left to a unit diagonal (the
correlation that remains once the market factor is held fixed), then builds Step 1's positive-part
weights and normalised Laplacian from it (``graph_diffusion.adjacency_from_corr`` and
``normalized_laplacian``, imported rather than copied, so Step 1's frozen file is untouched).

Modes. ``L = U Lambda U'`` with ``0 <= lambda_0 <= ... <= lambda_(N-1) <= 2``. The amplitude of mode k at
bar tau is ``a_k(tau) = u_k' z_tau``, with ``z`` standardised by the training mean and std. ``U`` is
orthogonal, so the energies ``a_k(tau)^2`` add up to ``|z_tau|^2``. Low modes are smooth over the graph
(linked assets moving together); high modes are rough (linked assets moving against each other).

Waves. ``u_tt = -c^2 L u`` splits into one oscillator per mode, with frequency ``omega_k = c sqrt(lambda_k)``.
Sampled once a bar, with one damping ``r`` shared by every mode, its exact discrete solution is the AR(2)

    a_k(tau+1) = 2 r cos(omega_k) a_k(tau) - r^2 a_k(tau-1) + shock

so the model has two numbers, ``c`` and ``r``, against ``2N`` for a free AR(2) per mode. What it claims
is the dispersion relation: smooth modes persist (``cos omega > 0``) and rough modes reverse
(``cos omega < 0``), crossing over at ``lambda = (pi / 2c)^2``. ``c`` is capped at ``pi / sqrt(2)`` so no
frequency passes the Nyquist limit ``pi`` (every ``lambda <= 2``), where it would alias.

Noise is not forced. Each mode also gets a free AR(2), and its frequency is read from its roots: the
angle of a complex pair, or 0 or pi for a real dominant root (persisting or flipping each bar). A mode
whose training lag-1 autocorrelation and lag-2 partial autocorrelation are both inside ``2 / sqrt(n)``
cannot be told from white noise, so it has no frequency to speak of: ``WaveFit.noise`` flags it and the
report counts it, rather than reading a frequency into it.

Coupling. The wave modes are independent by construction. ``fit_coupling`` measures the lag-1
cross-mode coupling ``J`` left in the wave model's training residuals. A ``J`` with ``||J||_2 >= 1`` is
not contractive, and ``accept_coupling`` refuses it. Nothing here forecasts with ``J``.

Interference. ``interference`` splits the graph in two (the sign of the first non-zero mode, or the
largest connected component against the rest) and regresses each side's next-bar mean on both sides'
means and their product. A linear wave field superposes, so its product coefficient is zero; a product
coefficient whose interval excludes zero is interference the model cannot represent.

Lookahead. The graph, the moments, ``c``, ``r``, the free AR(2)s and ``J`` are fitted on training rows
only. Forecast row tau reads bars tau and tau-1 and predicts bar tau+1; ``tests/test_laplacian_waves.py``
fails if it reads a later bar.

Pure numpy and pandas, no I/O. Unknown is NaN or None, never 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from trading_live_claude.analysis.graph_diffusion import (
    ZERO_EIG,
    EvalRow,
    LaplacianCheck,
    adjacency_from_corr,
    block_bootstrap_mean_ci,
    check_laplacian,
    cross_section_ic,
    normalized_laplacian,
)
from trading_live_claude.analysis.rmt import fit_rmt

FloatArray = npt.NDArray[np.float64]
GraphSource = Literal["raw", "denoised"]
Model = Literal["wave", "free"]

C_MAX = float(np.pi / np.sqrt(2.0))  # omega_k = c sqrt(lambda_k) stays <= pi for every lambda_k <= 2
R_MAX = 0.95                          # damping cap; r = 1 is an undamped, unit-root oscillator
C_STEPS, R_STEPS, REFINE = 1441, 951, 21


def remove_top_modes(corr: FloatArray, k: int) -> FloatArray:
    """``corr`` minus its top ``k`` eigencomponents, rescaled to a unit diagonal. ``k = 0`` changes nothing.

    An asset the removed modes explain entirely has no residual variance; that is refused, not divided by."""
    if k < 0:
        raise ValueError("k must be >= 0")
    c = np.asarray((corr + corr.T) / 2.0, dtype=np.float64)
    if k == 0:
        return c.copy()
    if k >= c.shape[0]:
        raise ValueError(f"cannot remove {k} modes from {c.shape[0]} assets")
    vals, vecs = np.linalg.eigh(c)
    top = np.argsort(vals)[::-1][:k]
    res = c - (vecs[:, top] * vals[top]) @ vecs[:, top].T
    d = np.diag(res).copy()
    if (d <= 1e-12).any():
        raise ValueError("the removed modes explain an asset entirely; it has no residual correlation")
    s = 1.0 / np.sqrt(d)
    out = res * s[:, None] * s[None, :]
    out = (out + out.T) / 2.0
    np.fill_diagonal(out, 1.0)
    return np.asarray(out, dtype=np.float64)


def free_frequency(phi1: float, phi2: float) -> float:
    """Frequency in [0, pi] of the AR(2) ``x' = phi1 x + phi2 x_prev``: the angle of a complex root pair,
    else 0 or pi as the dominant real root is positive or negative (``0`` for an all-zero AR(2))."""
    disc = phi1 * phi1 + 4.0 * phi2
    if disc < 0.0:
        return float(np.arccos(np.clip(phi1 / (2.0 * float(np.sqrt(-phi2))), -1.0, 1.0)))
    roots = ((phi1 + np.sqrt(disc)) / 2.0, (phi1 - np.sqrt(disc)) / 2.0)
    dominant = max(roots, key=abs)
    return float(np.pi) if dominant < 0 else 0.0


def ar2_lag1(phi1: FloatArray, phi2: FloatArray | float) -> FloatArray:
    """Lag-1 autocorrelation of a stationary AR(2): ``phi1 / (1 - phi2)`` (Yule-Walker)."""
    return np.asarray(phi1 / (1.0 - np.asarray(phi2, dtype=np.float64)), dtype=np.float64)


def spearman(x: FloatArray, y: FloatArray) -> float:
    """Rank correlation with average ranks for ties; NaN when either side is constant."""
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def _triples(z: FloatArray, u: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mode amplitudes at tau-1, tau and tau+1 for every tau with all three bars present."""
    a = z @ u
    prev, cur, nxt = a[:-2], a[1:-1], a[2:]
    ok = ~(np.isnan(prev).any(axis=1) | np.isnan(cur).any(axis=1) | np.isnan(nxt).any(axis=1))
    return prev[ok], cur[ok], nxt[ok]


@dataclass(frozen=True)
class _Moments:
    """Per-mode sums over the training triples: everything an AR(2) squared loss needs."""

    s00: FloatArray
    s01: FloatArray
    s02: FloatArray
    s11: FloatArray
    s12: FloatArray
    s22: FloatArray

    @classmethod
    def of(cls, prev: FloatArray, cur: FloatArray, nxt: FloatArray) -> _Moments:
        return cls((nxt * nxt).sum(0), (nxt * cur).sum(0), (nxt * prev).sum(0), (cur * cur).sum(0),
                   (cur * prev).sum(0), (prev * prev).sum(0))

    def loss(self, phi1: FloatArray, phi2: FloatArray) -> FloatArray:
        """Squared one-step error per mode (broadcasts over leading axes of ``phi1``/``phi2``)."""
        return np.asarray(self.s00 - 2 * phi1 * self.s01 - 2 * phi2 * self.s02 + phi1 * phi1 * self.s11
                          + 2 * phi1 * phi2 * self.s12 + phi2 * phi2 * self.s22, dtype=np.float64)


def _fit_wave(eigenvalues: FloatArray, m: _Moments) -> tuple[float, float]:
    """Least-squares ``(c, r)`` over every mode at once: a grid, then a finer grid around its best point.

    Deterministic. A flat loss (no signal at all) resolves to the smallest ``c`` and ``r`` on the grid."""
    root = np.sqrt(np.clip(eigenvalues, 0.0, None))

    def search(cs: FloatArray, rs: FloatArray) -> tuple[float, float, float]:
        best = (np.inf, 0.0, 0.0)
        rr = rs[:, None]
        for c in cs:
            total = m.loss(2.0 * rr * np.cos(c * root)[None, :], -(rr * rr)).sum(axis=1)
            j = int(np.argmin(total))
            if total[j] < best[0] - 1e-12:
                best = (float(total[j]), float(c), float(rs[j]))
        return best

    cs, rs = np.linspace(0.0, C_MAX, C_STEPS), np.linspace(0.0, R_MAX, R_STEPS)
    _, c0, r0 = search(cs, rs)
    dc, dr = cs[1] - cs[0], rs[1] - rs[0]
    _, c1, r1 = search(np.clip(np.linspace(c0 - dc, c0 + dc, REFINE), 0.0, C_MAX),
                       np.clip(np.linspace(r0 - dr, r0 + dr, REFINE), 0.0, R_MAX))
    return c1, r1


def _fit_free(m: _Moments) -> tuple[FloatArray, FloatArray]:
    """Ordinary least squares AR(2) per mode, from the same moments."""
    a = np.stack([np.stack([m.s11, m.s12], -1), np.stack([m.s12, m.s22], -1)], -2)
    b = np.stack([m.s01, m.s02], -1)
    sol = np.array([np.linalg.lstsq(a[k], b[k], rcond=None)[0] for k in range(len(b))], dtype=np.float64)
    return sol[:, 0], sol[:, 1]


@dataclass(frozen=True)
class WaveFit:
    symbols: tuple[str, ...]
    n_obs: int
    mean: FloatArray
    std: FloatArray
    source: GraphSource
    removed: int              # top correlation modes taken out before the graph was built
    floor: float
    weights: FloatArray
    laplacian: FloatArray
    eigenvalues: FloatArray   # ascending, of the Laplacian
    eigenvectors: FloatArray  # columns, aligned; each signed so its largest entry is positive
    check: LaplacianCheck
    c: float                  # wave speed
    r: float                  # damping per bar, shared by every mode
    free_phi1: FloatArray     # free AR(2) per mode, the 2N-number baseline
    free_phi2: FloatArray
    noise: npt.NDArray[np.bool_]  # per mode: indistinguishable from white noise on the training bars
    n_triples: int

    @property
    def omega(self) -> FloatArray:
        return np.asarray(self.c * np.sqrt(np.clip(self.eigenvalues, 0.0, None)), dtype=np.float64)

    def wave_phi(self) -> tuple[FloatArray, float]:
        return np.asarray(2.0 * self.r * np.cos(self.omega), dtype=np.float64), -self.r * self.r

    @property
    def crossover_lambda(self) -> float | None:
        """Eigenvalue where modes turn from persisting to reversing; None if no mode reverses (``> 2``)."""
        if self.c <= 0:
            return None
        lam = float((np.pi / (2.0 * self.c)) ** 2)
        return lam if lam <= 2.0 else None

    @property
    def at_cap(self) -> bool:
        """True when ``c`` sits on its anti-aliasing cap: the data wanted faster waves than may be fitted."""
        return self.c >= C_MAX - (C_MAX / (C_STEPS - 1)) / 2.0

    def free_frequencies(self) -> list[float]:
        return [free_frequency(float(p1), float(p2)) for p1, p2 in zip(self.free_phi1, self.free_phi2, strict=True)]

    def standardise(self, returns: pd.DataFrame) -> FloatArray:
        """Standardise with the TRAINING mean and std, never the frame's own."""
        x = returns.rename(columns=str).loc[:, list(self.symbols)].to_numpy(dtype=np.float64)
        return np.asarray((x - self.mean) / self.std, dtype=np.float64)

    def amplitudes(self, returns: pd.DataFrame) -> pd.DataFrame:
        """``a_k(tau)`` per bar, mode 0 the smoothest."""
        a = self.standardise(returns) @ self.eigenvectors
        return pd.DataFrame(a, index=returns.index, columns=[f"mode_{k}" for k in range(a.shape[1])])

    def phi(self, model: Model) -> tuple[FloatArray, FloatArray]:
        if model == "wave":
            p1, p2 = self.wave_phi()
            return p1, np.full_like(p1, p2)
        if model == "free":
            return self.free_phi1, self.free_phi2
        raise ValueError(f"unknown model {model!r}")

    def forecast(self, returns: pd.DataFrame, model: Model = "wave") -> pd.DataFrame:
        """Prediction for bar tau+1, indexed at tau, from bars tau and tau-1 only. Row 0 is NaN."""
        a = self.standardise(returns) @ self.eigenvectors
        p1, p2 = self.phi(model)
        out = np.full_like(a, np.nan)
        out[1:] = (a[1:] * p1 + a[:-1] * p2) @ self.eigenvectors.T
        return pd.DataFrame(out, index=returns.index, columns=list(self.symbols))


def fit_waves(returns_train: pd.DataFrame, *, source: GraphSource = "denoised", remove: int = 1,
              floor: float = 0.0) -> WaveFit:
    """Fit graph, ``(c, r)`` and the free AR(2)s on TRAINING returns only (rows = bars, columns = assets)."""
    if source not in ("raw", "denoised"):
        raise ValueError(f"unknown graph source {source!r}")
    returns_train = returns_train.rename(columns=str)
    rm = fit_rmt(returns_train)
    corr = rm.clean_corr if source == "denoised" else rm.raw_corr
    w = adjacency_from_corr(remove_top_modes(corr, remove), floor=floor)
    lap = normalized_laplacian(w)
    vals, vecs = np.linalg.eigh(lap)
    vals = np.clip(vals, 0.0, None)
    pick = np.argmax(np.abs(vecs), axis=0)
    vecs = vecs * np.where(vecs[pick, np.arange(vecs.shape[1])] < 0, -1.0, 1.0)
    x = returns_train.loc[:, list(rm.symbols)].to_numpy(dtype=np.float64)
    prev, cur, nxt = _triples((x - rm.mean) / rm.std, vecs)
    if len(cur) < 3:
        raise ValueError("need at least three consecutive complete training bars")
    m = _Moments.of(prev, cur, nxt)
    c, r = _fit_wave(vals, m)
    f1, f2 = _fit_free(m)
    bound = 2.0 / np.sqrt(len(cur))
    noise = (np.abs(m.s01 / m.s11) < bound) & (np.abs(f2) < bound)
    return WaveFit(
        symbols=rm.symbols, n_obs=rm.n_obs, mean=rm.mean, std=rm.std, source=source, removed=remove,
        floor=floor, weights=w, laplacian=lap, eigenvalues=vals, eigenvectors=vecs,
        check=check_laplacian(lap), c=c, r=r, free_phi1=f1, free_phi2=f2, noise=noise, n_triples=len(cur),
    )


def mode_energy(fit: WaveFit, returns: pd.DataFrame, *, band: int | None = None) -> pd.DataFrame:
    """Per bar: the energy in each mode, the total, and the share in the lowest and highest ``band`` modes.

    ``band`` defaults to a quarter of the modes, rounded up. Descriptive: no pass bar reads it."""
    a = fit.standardise(returns) @ fit.eigenvectors
    e = a * a
    n = e.shape[1]
    k = band if band is not None else int(np.ceil(n / 4))
    if not 1 <= k <= n // 2:
        raise ValueError(f"band must be between 1 and {n // 2}")
    total = e.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        low, high = e[:, :k].sum(axis=1) / total, e[:, -k:].sum(axis=1) / total
    out = pd.DataFrame(e, index=returns.index, columns=[f"e_{j}" for j in range(n)])
    out["total"], out["low_share"], out["high_share"] = total, low, high
    return out


def fit_coupling(fit: WaveFit, returns_train: pd.DataFrame) -> FloatArray:
    """Lag-1 cross-mode coupling ``J`` in the wave model's training residuals: ``resid(tau+1) ~ J a(tau)``."""
    prev, cur, nxt = _triples(fit.standardise(returns_train), fit.eigenvectors)
    p1, p2 = fit.wave_phi()
    resid = nxt - cur * p1 - prev * p2
    return np.asarray(np.linalg.lstsq(cur, resid, rcond=None)[0].T, dtype=np.float64)


def accept_coupling(j: FloatArray) -> FloatArray:
    """Return ``j`` only if it is contractive, ``||J||_2 < 1``; otherwise refuse it."""
    norm = float(np.linalg.norm(j, 2))
    if not norm < 1.0:
        raise ValueError(f"coupling is not contractive: ||J||_2 = {norm:.4f} >= 1")
    return j


def _components(w: FloatArray) -> FloatArray:
    """Connected-component label per node (breadth-first over edges with positive weight)."""
    n = w.shape[0]
    label = np.full(n, -1)
    nxt = 0
    for s in range(n):
        if label[s] >= 0:
            continue
        label[s], stack = nxt, [s]
        while stack:
            v = stack.pop()
            for u in np.flatnonzero(w[v] > 0):
                if label[u] < 0:
                    label[u] = nxt
                    stack.append(int(u))
        nxt += 1
    return np.asarray(label, dtype=np.float64)


def sectors(fit: WaveFit) -> FloatArray | None:
    """Two groups (0/1): the sign of the first non-zero mode on a connected graph, else the largest
    component against the rest. None if either group would be empty."""
    comp = _components(fit.weights)
    if int(comp.max()) == 0:
        first = int(np.searchsorted(fit.eigenvalues, ZERO_EIG))
        if first >= len(fit.eigenvalues):
            return None
        side = (fit.eigenvectors[:, first] > 0).astype(np.float64)
    else:
        sizes = np.bincount(comp.astype(int))
        side = (comp == float(np.argmax(sizes))).astype(np.float64)
    return side if 0 < side.sum() < len(side) else None


def _block_indices(n: int, block: int, n_boot: int, seed: int) -> npt.NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return np.asarray((starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n],
                      dtype=np.int64)


@dataclass(frozen=True)
class Estimate:
    name: str
    value: float
    lo: float
    hi: float
    n: int


def dispersion(fit: WaveFit, returns: pd.DataFrame, *, block: int, n_boot: int = 2000, seed: int = 0,
               level: float = 0.95) -> tuple[Estimate, FloatArray]:
    """Do the modes' realised lag-1 autocorrelations on ``returns`` rank as the fitted waves predict?

    Spearman across modes between the wave model's predicted lag-1 autocorrelation and the realised one
    (``sum a(tau) a(tau+1) / sum a(tau)^2`` over pairs inside ``returns``), with a moving-block
    bootstrap over those pairs. Also returns the realised values, one per mode."""
    a = fit.standardise(returns) @ fit.eigenvectors
    cur, nxt = a[:-1], a[1:]
    ok = ~(np.isnan(cur).any(axis=1) | np.isnan(nxt).any(axis=1))
    cur, nxt = cur[ok], nxt[ok]
    p1, p2 = fit.wave_phi()
    pred = ar2_lag1(p1, p2)

    def realised(rows: npt.NDArray[np.int64] | slice) -> FloatArray:
        c, x = cur[rows], nxt[rows]
        return np.asarray((c * x).sum(axis=0) / (c * c).sum(axis=0), dtype=np.float64)

    real = realised(slice(None))
    rho = spearman(pred, real)
    n = len(cur)
    if n < 2 * block or np.isnan(rho):
        return Estimate("dispersion spearman", rho, float("nan"), float("nan"), n), real
    boots = np.array([spearman(pred, realised(ix)) for ix in _block_indices(n, block, n_boot, seed)])
    boots = boots[~np.isnan(boots)]
    q = (1.0 - level) / 2.0
    return Estimate("dispersion spearman", rho, float(np.quantile(boots, q)),
                    float(np.quantile(boots, 1.0 - q)), n), real


def interference(fit: WaveFit, returns_train: pd.DataFrame, returns: pd.DataFrame, *, block: int,
                 n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[Estimate, ...]:
    """Product coefficient of each side's next-bar mean on ``[1, m_A, m_B, m_A * m_B]`` over ``returns``.

    Side means are scaled by their TRAINING std. Empty if the graph cannot be split in two."""
    side = sectors(fit)
    if side is None:
        return ()
    groups = (side == 0, side == 1)

    def means(frame: pd.DataFrame) -> FloatArray:
        z = fit.standardise(frame)
        return np.stack([z[:, g].mean(axis=1) for g in groups], axis=1)

    scale = np.nanstd(means(returns_train), axis=0)
    m = means(returns) / scale
    cur, nxt = m[:-1], m[1:]
    ok = ~(np.isnan(cur).any(axis=1) | np.isnan(nxt).any(axis=1))
    cur, nxt = cur[ok], nxt[ok]
    x = np.column_stack([np.ones(len(cur)), cur, cur[:, 0] * cur[:, 1]])

    def gamma(rows: npt.NDArray[np.int64] | slice) -> FloatArray:
        return np.asarray(np.linalg.lstsq(x[rows], nxt[rows], rcond=None)[0][3], dtype=np.float64)

    point = gamma(slice(None))
    n = len(cur)
    q = (1.0 - level) / 2.0
    if n < 2 * block:
        return tuple(Estimate(f"interference on side {s}", float(point[s]), float("nan"), float("nan"), n)
                     for s in range(2))
    boots = np.array([gamma(ix) for ix in _block_indices(n, block, n_boot, seed)])
    return tuple(Estimate(f"interference on side {s}", float(point[s]), float(np.quantile(boots[:, s], q)),
                          float(np.quantile(boots[:, s], 1.0 - q)), n) for s in range(2))


@dataclass(frozen=True)
class WaveReport:
    fit: WaveFit
    rows: tuple[EvalRow, ...]          # wave, free AR(2), own-lag, then context: diffusion t=1, lag-1 operator
    paired: tuple[EvalRow, ...]        # wave minus each of the others
    dispersion: Estimate
    realised_lag1: FloatArray          # per mode, on the test bars
    coupling_norm: float               # ||J||_2 of the training-residual cross-mode coupling
    coupling_contractive: bool
    interference: tuple[Estimate, ...]
    noise_modes: int                   # modes indistinguishable from white noise on the training bars
    n_train: int
    n_test: int


def evaluate_waves(returns: pd.DataFrame, split: int, *, source: GraphSource = "denoised", remove: int = 1,
                   floor: float = 0.0, block: int = 10, n_boot: int = 2000, seed: int = 0) -> WaveReport:
    """Fit on ``returns.iloc[:split]``, score on ``returns.iloc[split:]``. Nothing after ``split`` is fitted.

    Every model is scored on the same (tau, tau+1) pairs: those whose tau-1, tau and tau+1 all lie in the
    test rows."""
    train, test = returns.iloc[:split], returns.iloc[split:]
    fit = fit_waves(train, source=source, remove=remove, floor=floor)
    u = fit.eigenvectors
    z = fit.standardise(test)
    prev, cur, nxt = z[:-2], z[1:-1], z[2:]
    ok = ~(np.isnan(prev).any(axis=1) | np.isnan(cur).any(axis=1) | np.isnan(nxt).any(axis=1))
    prev, cur, nxt = prev[ok], cur[ok], nxt[ok]

    def modal(model: Model) -> FloatArray:
        p1, p2 = fit.phi(model)
        return np.asarray(((cur @ u) * p1 + (prev @ u) * p2) @ u.T, dtype=np.float64)

    zt = fit.standardise(train)
    a_tr, b_tr = zt[:-1], zt[1:]
    keep = ~(np.isnan(a_tr).any(axis=1) | np.isnan(b_tr).any(axis=1))
    a_tr, b_tr = a_tr[keep], b_tr[keep]
    kernel = (u * np.exp(-fit.eigenvalues)) @ u.T
    xk = a_tr @ kernel
    den = float((xk * xk).sum())
    gain = float((xk * b_tr).sum() / den) if den > 0 else 0.0
    lag1 = (a_tr.T @ b_tr) / len(a_tr)
    ics: dict[str, FloatArray] = {
        "wave": cross_section_ic(modal("wave"), nxt),
        "free_ar2": cross_section_ic(modal("free"), nxt),
        "own_lag": cross_section_ic(cur, nxt),
        "diffusion t=1 (same graph)": cross_section_ic(gain * (cur @ kernel), nxt),
        "lag1_operator": cross_section_ic(cur @ lag1, nxt),
    }
    rows, paired = [], []
    for name, ic in ics.items():
        mm, lo, hi = block_bootstrap_mean_ci(ic, block=block, n_boot=n_boot, seed=seed)
        rows.append(EvalRow(name, mm, lo, hi, int((~np.isnan(ic)).sum())))
        if name != "wave":
            d = ics["wave"] - ic
            mm, lo, hi = block_bootstrap_mean_ci(d, block=block, n_boot=n_boot, seed=seed)
            paired.append(EvalRow(f"wave minus {name}", mm, lo, hi, int((~np.isnan(d)).sum())))
    disp, real = dispersion(fit, test, block=block, n_boot=n_boot, seed=seed)
    norm = float(np.linalg.norm(fit_coupling(fit, train), 2))
    return WaveReport(
        fit=fit, rows=tuple(rows), paired=tuple(paired), dispersion=disp, realised_lag1=real,
        coupling_norm=norm, coupling_contractive=norm < 1.0,
        interference=interference(fit, train, test, block=block, n_boot=n_boot, seed=seed),
        noise_modes=int(fit.noise.sum()), n_train=len(train), n_test=len(test),
    )
