"""Heat-kernel diffusion of a shock over the asset correlation graph (field models, Step 1).

RESEARCH ONLY. Nothing here places, sizes or gates an order, and the Router, gates and runners never
import it. Wiring it into any order path needs a pre-registered test it has passed plus the user's
go-ahead (NEXT_SESSION.md, "Field models"; pre-registration in docs/FIELD_STEP1_DIFFUSION_PREREG.md).

The model. The assets are the nodes of a weighted graph. The weight between two assets is their
(optionally Marchenko-Pastur denoised) correlation, kept where it is positive and above ``floor``.
With the degree matrix ``D`` and weights ``W`` the symmetric normalised Laplacian is

    L = I - D^(-1/2) W D^(-1/2)                      (an isolated node gets a zero row, so it never decays)

which is symmetric, positive semi-definite, has its spectrum in [0, 2], and has one zero eigenvalue per
connected component. A shock ``u0`` (one number per asset) diffuses as the heat equation

    du/dt = -L u        =>        u(t) = exp(-t L) u0 = V exp(-t Lambda) V' u0

so ``K(t) = exp(-tL)`` says how much of a shock at asset A reaches asset B at horizon ``t``. ``t`` is a
diffusion time on the graph, not a calendar time: it has no unit until the pre-registration fixes it.

Out-of-sample read. ``forecast`` turns standardised returns at bar tau into a prediction for bar tau+1,
``z_tau K(t) * gain``, with the graph, the standardisation and the gain all frozen on a training window.
It is scored by the per-bar cross-sectional correlation (an IC) against the realised next bar, and
compared with two baselines: the raw lag-1 cross-correlation operator (``N*N`` free numbers against the
diffusion's two) and plain own-lag persistence (``t = 0``, where nothing diffuses).

Lookahead. The graph, the mean and std, and the gain are fitted on the training rows only. The forecast
row indexed ``tau`` reads returns up to ``tau`` and is scored against ``tau + 1``: ``forecast`` never
sees a later bar, and ``tests/test_graph_diffusion.py`` fails if it does.

Pure numpy and pandas, no I/O. Unknown is NaN or None, never 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from trading_live_claude.analysis.rmt import fit_rmt

FloatArray = npt.NDArray[np.float64]
GraphSource = Literal["raw", "denoised"]

ZERO_EIG = 1e-9  # an eigenvalue below this is a zero mode (one per connected component)


def adjacency_from_corr(corr: FloatArray, *, floor: float = 0.0) -> FloatArray:
    """Weights ``W``: the positive part of ``corr`` above ``floor``, zero diagonal, symmetric."""
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError(f"corr must be square, got {corr.shape}")
    w = np.where(corr > floor, corr, 0.0).astype(np.float64)
    w = (w + w.T) / 2.0
    np.fill_diagonal(w, 0.0)
    return w


def normalized_laplacian(w: FloatArray) -> FloatArray:
    """``L = I - D^(-1/2) W D^(-1/2)``; an isolated node (degree 0) has a zero row and column."""
    deg = w.sum(axis=1)
    inv = np.zeros_like(deg)
    live = deg > 0
    inv[live] = 1.0 / np.sqrt(deg[live])
    lap = -(inv[:, None] * w * inv[None, :])
    lap[np.diag_indices_from(lap)] = np.where(live, 1.0, 0.0)
    return (lap + lap.T) / 2.0


@dataclass(frozen=True)
class LaplacianCheck:
    symmetric: bool
    psd: bool
    min_eigenvalue: float
    max_eigenvalue: float
    components: int  # zero modes: the number of connected components


def check_laplacian(lap: FloatArray, *, tol: float = 1e-8) -> LaplacianCheck:
    """The properties the model relies on, measured, so a bad graph is refused rather than diffused."""
    vals = np.linalg.eigvalsh((lap + lap.T) / 2.0)
    return LaplacianCheck(
        symmetric=bool(np.allclose(lap, lap.T, atol=tol)),
        psd=bool(vals.min() >= -tol),
        min_eigenvalue=float(vals.min()),
        max_eigenvalue=float(vals.max()),
        components=int((vals < ZERO_EIG).sum()),
    )


@dataclass(frozen=True)
class DiffusionFit:
    symbols: tuple[str, ...]
    n_obs: int
    mean: FloatArray
    std: FloatArray
    source: GraphSource
    floor: float
    weights: FloatArray
    laplacian: FloatArray
    eigenvalues: FloatArray   # ascending, of the Laplacian
    eigenvectors: FloatArray  # columns, aligned with eigenvalues
    check: LaplacianCheck

    def kernel(self, t: float) -> FloatArray:
        """``K(t) = exp(-tL)``: entry ``[a, b]`` is how much of a unit shock at ``a`` reaches ``b``."""
        if t < 0:
            raise ValueError("diffusion time must be >= 0")
        decay = np.exp(-t * self.eigenvalues)
        return np.asarray((self.eigenvectors * decay) @ self.eigenvectors.T, dtype=np.float64)

    def diffuse(self, u0: FloatArray, t: float) -> FloatArray:
        """``exp(-tL) u0`` for one shock vector (one number per asset)."""
        return np.asarray(self.kernel(t) @ np.asarray(u0, dtype=np.float64), dtype=np.float64)

    def standardise(self, returns: pd.DataFrame) -> FloatArray:
        """Standardise with the TRAINING mean and std, never the frame's own."""
        x = returns.loc[:, list(self.symbols)].to_numpy(dtype=np.float64)
        return np.asarray((x - self.mean) / self.std, dtype=np.float64)

    def spread_half_life(self, symbol: str, *, t_max: float = 1e6) -> float | None:
        """Diffusion time at which a shock at ``symbol`` keeps half its size there (``K_ss(t) = 0.5``).

        ``None`` if it never gets there: a node whose component is so small that the zero mode alone
        holds at least half of the shock (an isolated node keeps all of it)."""
        s = self.symbols.index(symbol)
        v2 = self.eigenvectors[s] ** 2
        if float(v2[self.eigenvalues < ZERO_EIG].sum()) >= 0.5 - 1e-12:
            return None

        def retained(t: float) -> float:
            return float((v2 * np.exp(-t * self.eigenvalues)).sum())

        hi = 1.0
        while retained(hi) > 0.5:
            hi *= 2.0
            if hi > t_max:
                return None
        lo = 0.0
        for _ in range(80):
            mid = (lo + hi) / 2.0
            lo, hi = (mid, hi) if retained(mid) > 0.5 else (lo, mid)
        return float((lo + hi) / 2.0)

    def forecast(self, returns: pd.DataFrame, t: float, gain: float) -> pd.DataFrame:
        """Prediction for bar tau+1, indexed at tau: ``gain * z_tau K(t)``.

        Row tau uses only returns up to tau. The last row predicts a bar not yet seen."""
        z = self.standardise(returns)
        return pd.DataFrame(gain * (z @ self.kernel(t)), index=returns.index, columns=list(self.symbols))


def fit_diffusion(returns_train: pd.DataFrame, *, source: GraphSource = "denoised",
                  floor: float = 0.0) -> DiffusionFit:
    """Fit the graph on TRAINING returns only (rows = bars, columns = assets; rows with NaN dropped)."""
    if source not in ("raw", "denoised"):
        raise ValueError(f"unknown graph source {source!r}")
    r = fit_rmt(returns_train)
    corr = r.clean_corr if source == "denoised" else r.raw_corr
    w = adjacency_from_corr(corr, floor=floor)
    lap = normalized_laplacian(w)
    vals, vecs = np.linalg.eigh(lap)
    vals = np.clip(vals, 0.0, None)
    return DiffusionFit(
        symbols=r.symbols, n_obs=r.n_obs, mean=r.mean, std=r.std, source=source, floor=floor,
        weights=w, laplacian=lap, eigenvalues=vals, eigenvectors=vecs, check=check_laplacian(lap),
    )


def _aligned(fit: DiffusionFit, returns: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
    """Standardised returns ``z`` at tau (rows 0..n-2) and at tau+1 (rows 1..n-1); NaN rows dropped."""
    z = fit.standardise(returns)
    a, b = z[:-1], z[1:]
    ok = ~(np.isnan(a).any(axis=1) | np.isnan(b).any(axis=1))
    return a[ok], b[ok]


def fit_gain(fit: DiffusionFit, returns_train: pd.DataFrame, t: float) -> float:
    """Least-squares scalar gain of ``z_tau K(t)`` against the realised next bar, on training rows."""
    a, b = _aligned(fit, returns_train)
    x = a @ fit.kernel(t)
    den = float((x * x).sum())
    return float((x * b).sum() / den) if den > 0 else 0.0


def lag1_operator(fit: DiffusionFit, returns_train: pd.DataFrame) -> FloatArray:
    """Baseline: the raw lag-1 cross-correlation matrix ``A1`` (``N*N`` numbers), so next ~ ``z_tau A1``."""
    a, b = _aligned(fit, returns_train)
    return np.asarray((a.T @ b) / len(a), dtype=np.float64)


def cross_section_ic(forecast: FloatArray, realised: FloatArray) -> FloatArray:
    """Per-bar Pearson correlation across assets of forecast against realised; NaN where undefined."""
    f = forecast - forecast.mean(axis=1, keepdims=True)
    y = realised - realised.mean(axis=1, keepdims=True)
    den = np.sqrt((f * f).sum(axis=1) * (y * y).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (f * y).sum(axis=1) / den
    return np.asarray(np.where(den > 0, ic, np.nan), dtype=np.float64)


def block_bootstrap_mean_ci(x: FloatArray, *, block: int, n_boot: int = 2000, seed: int = 0,
                            level: float = 0.95) -> tuple[float, float, float]:
    """Mean and a moving-block bootstrap interval, because per-bar ICs are not independent."""
    v = x[~np.isnan(x)]
    n = len(v)
    if n < 2 * block:
        return float(v.mean()) if n else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = v[idx].mean(axis=1)
    q = (1.0 - level) / 2.0
    return float(v.mean()), float(np.quantile(means, q)), float(np.quantile(means, 1.0 - q))


@dataclass(frozen=True)
class EvalRow:
    name: str
    mean_ic: float
    ic_lo: float
    ic_hi: float
    n_bars: int


@dataclass(frozen=True)
class DiffusionReport:
    t_grid: tuple[float, ...]
    rows: tuple[EvalRow, ...]               # diffusion at each t, then the baselines
    paired: tuple[EvalRow, ...]             # diffusion minus each baseline, per t
    check: LaplacianCheck
    n_train: int
    n_test: int
    n_trials: int                           # how many t were looked at: read the others with this in mind


def evaluate_diffusion(returns: pd.DataFrame, split: int, t_grid: tuple[float, ...], *,
                       source: GraphSource = "denoised", floor: float = 0.0, block: int = 20,
                       n_boot: int = 2000, seed: int = 0) -> DiffusionReport:
    """Fit on ``returns.iloc[:split]``, score on ``returns.iloc[split:]``. Nothing after ``split`` is fitted."""
    train, test = returns.iloc[:split], returns.iloc[split:]
    fit = fit_diffusion(train, source=source, floor=floor)
    a, b = _aligned(fit, test)
    a1 = lag1_operator(fit, train)
    base: dict[str, FloatArray] = {
        "lag1_operator": cross_section_ic(a @ a1, b),
        "own_lag (t=0)": cross_section_ic(a, b),
    }
    rows: list[EvalRow] = []
    paired: list[EvalRow] = []
    diff_ic: dict[float, FloatArray] = {}
    for t in t_grid:
        g = fit_gain(fit, train, t)
        ic = cross_section_ic(g * (a @ fit.kernel(t)), b)
        diff_ic[t] = ic
        m, lo, hi = block_bootstrap_mean_ci(ic, block=block, n_boot=n_boot, seed=seed)
        rows.append(EvalRow(f"diffusion t={t:g}", m, lo, hi, int((~np.isnan(ic)).sum())))
    for name, ic in base.items():
        m, lo, hi = block_bootstrap_mean_ci(ic, block=block, n_boot=n_boot, seed=seed)
        rows.append(EvalRow(name, m, lo, hi, int((~np.isnan(ic)).sum())))
    for t in t_grid:
        for name, ic in base.items():
            d = diff_ic[t] - ic
            m, lo, hi = block_bootstrap_mean_ci(d, block=block, n_boot=n_boot, seed=seed)
            paired.append(EvalRow(f"t={t:g} minus {name}", m, lo, hi, int((~np.isnan(d)).sum())))
    return DiffusionReport(t_grid, tuple(rows), tuple(paired), fit.check, len(train), len(test), len(t_grid))
