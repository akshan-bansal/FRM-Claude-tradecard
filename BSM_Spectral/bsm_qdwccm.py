#!/usr/bin/env python3
"""bsm_qdwccm.py -- QDWCCM: quantile distributional weighted conditional coverage.

Research only: nothing on the order path imports this. It adds to what ``bsm_event`` already tests
(``kupiec``, ``christoffersen``, ``berkowitz``, ``pinball``) and leaves that file untouched, since the
live spectral gate versions itself by its hash.

Forecasts are anything with pdf / cdf / qf (quantile function) / qdf (quantile density, dQ/du).
Families: Normal, a location-scale Hansen skew-t (with moment-existence guards: skewness needs
eta > 3, kurtosis eta > 4), Student-t, finite mixtures, and a K-state hidden Markov model with
Student-t emissions whose one-step predictive is a mixture (``bsm_hmm`` is the Gaussian, 4-variable
regime model; this one is univariate with fat-tailed states). ``gjr_forecasts`` wraps the engine's own
walk-forward GJR (``bsm_event.walk_forward_gjr``) with a normal or fitted skew-t law.

Diagnostics:
  * PIT uniformity (KS, Anderson-Darling, Berkowitz) and dependence (Ljung-Box on z, z^2, u);
  * Christoffersen LR-UC / LR-IND / LR-CC and HAC-Wald conditional calibration;
  * Wasserstein and energy distances of the PIT from uniform;
  * VaR tick loss, FZ0 joint VaR/ES loss and Acerbi-Szekely Z2;
  * the QDWCCM statistic: coverage and hit independence at 11 quantile levels at once, left-tail
    weighted, with a Wald test on the exact null covariance;
  * a composite min-p over the whole battery, calibrated for multiplicity;
  * null-imposed Monte Carlo p-values, a re-estimating parametric bootstrap that carries parameter
    uncertainty, and repeated-sample empirical size and power.

Findings that motivated it (FRM-Claude research/qdwccm and research/hois, S&P 500, one day): the
engine's GJR + skew-t is the best of the families tried on FZ0 and fixes breach clustering, but its 5%
VaR is breached 6.4% of days and the composite rejects; on synthetic data the QDWCCM statistic is the
most powerful test against a missing skew (79%) and a normal law (99.5%).

Run:  python bsm_qdwccm.py --demo | --size-power
"""
from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import stats
from scipy.special import gammaln

ArrayLike = np.ndarray | float


# =========================================================================== #
# 1. Forecast families: PDF, CDF, QF, QDF
# =========================================================================== #
class Forecast(Protocol):
    def pdf(self, x: ArrayLike) -> np.ndarray: ...
    def cdf(self, x: ArrayLike) -> np.ndarray: ...
    def qf(self, u: ArrayLike) -> np.ndarray: ...
    def qdf(self, u: ArrayLike) -> np.ndarray: ...


@dataclass(frozen=True)
class Normal:
    loc: float = 0.0
    scale: float = 1.0

    def pdf(self, x): return stats.norm.pdf(x, self.loc, self.scale)
    def cdf(self, x): return stats.norm.cdf(x, self.loc, self.scale)
    def qf(self, u): return stats.norm.ppf(u, self.loc, self.scale)
    def qdf(self, u): return self.scale / stats.norm.pdf(stats.norm.ppf(u))


@dataclass(frozen=True)
class HansenSkewT:
    """Location-scale forecast form of ``bsm_event.HansenSkewT``. Hansen (1994) skewed Student-t, standardised to mean 0 / variance 1, then
    shifted by ``loc`` and scaled by ``scale``. eta > 2 (tails), -1 < lam < 1
    (lam < 0: left skew)."""
    eta: float = 6.0
    lam: float = 0.0
    loc: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not (self.eta > 2 and -1 < self.lam < 1 and self.scale > 0):
            raise ValueError("need eta > 2, -1 < lam < 1, scale > 0")

    @property
    def _abc(self) -> tuple[float, float, float]:
        e, lm = self.eta, self.lam
        c = math.exp(gammaln((e + 1) / 2) - gammaln(e / 2)) / math.sqrt(math.pi * (e - 2))
        a = 4 * lm * c * (e - 2) / (e - 1)
        b = math.sqrt(1 + 3 * lm * lm - a * a)
        return a, b, c

    def _z(self, x):
        return (np.asarray(x, float) - self.loc) / self.scale

    def pdf(self, x):
        a, b, c = self._abc
        e, lm = self.eta, self.lam
        z = self._z(x)
        s = np.where(z < -a / b, 1 - lm, 1 + lm)
        core = b * c * (1 + ((b * z + a) / s) ** 2 / (e - 2)) ** (-(e + 1) / 2)
        return core / self.scale

    def cdf(self, x):
        a, b, _ = self._abc
        e, lm = self.eta, self.lam
        z = self._z(x)
        k = math.sqrt(e / (e - 2))
        lo = (1 - lm) * stats.t.cdf((b * z + a) / (1 - lm) * k, e)
        hi = (1 - lm) / 2 + (1 + lm) * (stats.t.cdf((b * z + a) / (1 + lm) * k, e) - 0.5)
        return np.where(z < -a / b, lo, hi)

    def qf(self, u):
        a, b, _ = self._abc
        e, lm = self.eta, self.lam
        u = np.asarray(u, float)
        k = math.sqrt((e - 2) / e)
        lo = ((1 - lm) * k * stats.t.ppf(u / (1 - lm), e) - a) / b
        hi = ((1 + lm) * k * stats.t.ppf(0.5 + (u - (1 - lm) / 2) / (1 + lm), e) - a) / b
        z = np.where(u < (1 - lm) / 2, lo, hi)
        return self.loc + self.scale * z

    def qdf(self, u):
        return 1.0 / self.pdf(self.qf(u))

    def moments(self) -> dict:
        """Mean, variance, skewness, excess kurtosis by quadrature. A moment is NaN
        where it does not exist: skewness needs eta > 3, kurtosis eta > 4."""
        from scipy import integrate

        def m(k):
            return integrate.quad(lambda x: (x - self.loc) ** k * float(self.pdf(x)), -np.inf, np.inf,
                                  limit=200)[0]
        var = self.scale ** 2
        sk = m(3) / var ** 1.5 if self.eta > 3 else float("nan")
        ku = m(4) / var ** 2 - 3 if self.eta > 4 else float("nan")
        return {"mean": self.loc, "var": var, "skew": sk, "excess_kurt": ku}

    @classmethod
    def fit(cls, x: np.ndarray) -> HansenSkewT:
        """Maximum likelihood on a sample (loc, scale, eta, lam)."""
        from scipy.optimize import minimize
        m, s = float(np.mean(x)), float(np.std(x))

        def nll(th):
            loc, ls, le, al = th
            try:
                d = cls(eta=2.05 + math.exp(le), lam=math.tanh(al), loc=loc, scale=math.exp(ls))
            except ValueError:
                return 1e12
            p = d.pdf(x)
            return 1e12 if np.any(p <= 0) else -float(np.sum(np.log(p)))
        th0 = np.array([m, math.log(s), math.log(4.0), 0.0])
        r = minimize(nll, th0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-8})
        loc, ls, le, al = r.x
        return cls(eta=2.05 + math.exp(le), lam=math.tanh(al), loc=loc, scale=math.exp(ls))


@dataclass(frozen=True)
class Mixture:
    """Finite mixture sum_k w_k F_k. QF by vectorised bisection between the
    smallest and largest component quantile (the mixture quantile lies between)."""
    weights: tuple[float, ...]
    comps: tuple

    def pdf(self, x): return sum(w * c.pdf(x) for w, c in zip(self.weights, self.comps, strict=True))
    def cdf(self, x): return sum(w * c.cdf(x) for w, c in zip(self.weights, self.comps, strict=True))

    def qf(self, u):
        u = np.asarray(u, float)
        qs = np.stack([np.asarray(c.qf(u), float) for c in self.comps])
        lo, hi = qs.min(0), qs.max(0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid) < u
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def qdf(self, u): return 1.0 / self.pdf(self.qf(u))


@dataclass(frozen=True)
class StudentT:
    nu: float
    loc: float = 0.0
    scale: float = 1.0

    def pdf(self, x): return stats.t.pdf(x, self.nu, self.loc, self.scale)
    def cdf(self, x): return stats.t.cdf(x, self.nu, self.loc, self.scale)
    def qf(self, u): return stats.t.ppf(u, self.nu, self.loc, self.scale)
    def qdf(self, u): return 1.0 / self.pdf(self.qf(u))


@dataclass(frozen=True)
class StudentTHMM:
    """K-state hidden Markov model with Student-t emissions. States are ordered by
    scale (state 0 = calm). One-step predictive = Mixture(filtered @ P, emissions)."""
    P: np.ndarray
    comps: tuple[StudentT, ...]

    @property
    def K(self) -> int: return len(self.comps)

    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.P.T)
        pi = np.real(v[:, np.argmin(np.abs(w - 1))])
        return pi / pi.sum()

    def update(self, prior: np.ndarray, x: float) -> np.ndarray:
        """Bayes update of the state probabilities given x, then one Markov step."""
        post = prior * np.array([float(c.pdf(x)) for c in self.comps]) + 1e-300
        return (post / post.sum()) @ self.P

    def predictive(self, prior: np.ndarray) -> Mixture:
        return Mixture(tuple(float(w) for w in prior), self.comps)

    def loglik(self, x: np.ndarray) -> float:
        dens = np.column_stack([c.pdf(x) for c in self.comps]) + 1e-300
        p, ll = self.stationary(), 0.0
        for d in dens:
            f = p * d
            s_ = f.sum()
            ll += math.log(s_)
            p = (f / s_) @ self.P
        return ll

    @classmethod
    def _unpack(cls, th: np.ndarray, K: int) -> StudentTHMM:
        loc, ls, ln, lp = th[:K], th[K:2 * K], th[2 * K:3 * K], th[3 * K:]
        stay = 1 / (1 + np.exp(-lp))
        P = np.empty((K, K))
        for i in range(K):
            P[i] = (1 - stay[i]) / (K - 1)
            P[i, i] = stay[i]
        comps = tuple(StudentT(2.05 + math.exp(n), float(m), math.exp(s))
                      for m, s, n in zip(loc, ls, ln, strict=True))
        order = np.argsort([c.scale for c in comps])
        return cls(P[np.ix_(order, order)], tuple(comps[i] for i in order))

    @classmethod
    def fit(cls, x: np.ndarray, K: int = 2) -> StudentTHMM:
        from scipy.optimize import minimize
        x = np.asarray(x, float)
        m, s = float(x.mean()), float(x.std())
        th0 = np.concatenate([np.full(K, m), np.log(s * np.linspace(0.6, 1.6, K)),
                              np.full(K, math.log(4.0)), np.full(K, 3.0)])

        def nll(th):
            v = -cls._unpack(th, K).loglik(x)
            return v if np.isfinite(v) else 1e12
        r = minimize(nll, th0, method="L-BFGS-B")
        return cls._unpack(r.x, K)


def expected_shortfall(f: Forecast, alpha: float, n: int = 400) -> float:
    """ES_alpha = (1/alpha) * integral_0^alpha QF(u) du (lower tail, a return)."""
    u = (np.arange(n) + 0.5) / n * alpha
    return float(np.mean(f.qf(u)))


# =========================================================================== #
# 2. Diagnostics
# =========================================================================== #
def newey_west_cov(G: np.ndarray, lags: int | None = None) -> np.ndarray:
    """HAC (Bartlett) long-run covariance of the rows of G (T x k), demeaned."""
    G = G - G.mean(0)
    T = len(G)
    L = lags if lags is not None else math.floor(4 * (T / 100) ** (2 / 9))
    S = G.T @ G / T
    for lag in range(1, L + 1):
        w = 1 - lag / (L + 1)
        C = G[lag:].T @ G[:-lag] / T
        S += w * (C + C.T)
    return S


def pit_uniformity(u: np.ndarray) -> dict:
    n = len(u)
    ks = stats.kstest(u, "uniform")
    us = np.sort(u)
    i = np.arange(1, n + 1)
    us = np.clip(us, 1e-12, 1 - 1e-12)
    ad = -n - np.mean((2 * i - 1) * (np.log(us) + np.log(1 - us[::-1])))
    z = stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
    # Berkowitz (2001): z_t = mu + rho z_{t-1} + e, H0: mu=0, rho=0, var=1. LR ~ chi2(3)
    y, x = z[1:], z[:-1]
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = float(np.mean((y - X @ beta) ** 2))
    ll1 = -0.5 * len(y) * (math.log(2 * math.pi * s2) + 1)
    ll0 = -0.5 * np.sum(y ** 2) - 0.5 * len(y) * math.log(2 * math.pi)
    lr_b = 2 * (ll1 - ll0)
    return {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "ad_stat": float(ad),
            "berkowitz_lr": float(lr_b), "berkowitz_p": float(stats.chi2.sf(lr_b, 3)),
            "pit_mean": float(np.mean(u)), "pit_var": float(np.var(u))}


def ljung_box(x: np.ndarray, lags: int = 5) -> tuple[float, float]:
    x = x - x.mean()
    n = len(x)
    d = np.sum(x * x)
    q = n * (n + 2) * sum((np.sum(x[k:] * x[:-k]) / d) ** 2 / (n - k) for k in range(1, lags + 1))
    return float(q), float(stats.chi2.sf(q, lags))


def pit_dependence(u: np.ndarray, lags: int = 5) -> dict:
    z = stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
    out = {}
    for name, s in [("z", z), ("z2", z * z), ("u", u - 0.5)]:
        q, p = ljung_box(s, lags)
        out[f"lb_{name}_stat"], out[f"lb_{name}_p"] = q, p
    return out


def christoffersen(hits: np.ndarray, alpha: float) -> dict:
    ind = hits.astype(int)
    n, x = len(ind), int(ind.sum())
    pi = x / n

    def ll(p, k, m):  # k successes in m trials
        return (k * math.log(p) if k else 0.0) + ((m - k) * math.log(1 - p) if m - k else 0.0)
    lr_uc = -2 * (ll(alpha, x, n) - ll(pi, x, n)) if 0 < pi < 1 else -2 * ll(alpha, x, n)
    a, b = ind[:-1], ind[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p1 = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    l1 = ll(p01, n01, n00 + n01) + ll(p11, n11, n10 + n11) if 0 < p1 < 1 else 0.0
    l0 = ll(p1, n01 + n11, n00 + n01 + n10 + n11) if 0 < p1 < 1 else 0.0
    lr_ind = -2 * (l0 - l1)
    lr_cc = lr_uc + lr_ind
    return {"hit_rate": pi, "n_hits": x, "lr_uc": lr_uc, "lr_uc_p": float(stats.chi2.sf(lr_uc, 1)),
            "lr_ind": lr_ind, "lr_ind_p": float(stats.chi2.sf(lr_ind, 1)),
            "lr_cc": lr_cc, "lr_cc_p": float(stats.chi2.sf(lr_cc, 2))}


def conditional_calibration(u: np.ndarray, hits: np.ndarray, alpha: float, var: np.ndarray,
                            lags: int | None = None) -> dict:
    """HAC-Wald tests of conditional calibration.
    Quantile (DQ-type): E[(hit_t - alpha) h_t] = 0, h_t = (1, hit_{t-1}, VaR_t).
    PIT moments:        E[(u_t - 1/2) h_t] = 0 and E[(u_t^2 - 1/3) h_t] = 0,
                        h_t = (1, u_{t-1} - 1/2).
    Wald = T gbar' S^-1 gbar ~ chi2(k), S the Newey-West long-run covariance."""
    def wald(G):
        T = len(G)
        g = G.mean(0)
        S = newey_west_cov(G, lags) + 1e-12 * np.eye(G.shape[1])
        w = float(T * g @ np.linalg.solve(S, g))
        return w, float(stats.chi2.sf(w, G.shape[1]))
    h = hits.astype(float)
    vz = (var - var.mean()) / (var.std() + 1e-12)
    Hq = np.column_stack([np.ones(len(h) - 1), h[:-1], vz[1:]])
    wq, pq = wald((h[1:] - alpha)[:, None] * Hq)
    Hu = np.column_stack([np.ones(len(u) - 1), u[:-1] - 0.5])
    Gu = np.column_stack([(u[1:] - 0.5)[:, None] * Hu, (u[1:] ** 2 - 1 / 3)[:, None] * Hu])
    wu, pu = wald(Gu)
    return {"dq_hac_wald": wq, "dq_hac_p": pq, "pit_hac_wald": wu, "pit_hac_p": pu}


LEVELS = (0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99)


def left_tail_weights(levels=LEVELS) -> np.ndarray:
    """Gneiting-Ranjan left-tail weight w(tau) = (1 - tau)^2, normalised."""
    w = (1 - np.asarray(levels)) ** 2
    return w / w.sum()


def weighted_coverage(u: np.ndarray, levels=LEVELS, weights=None) -> dict:
    """Quantile-distributional weighted conditional coverage (the QDWCCM core).
    Hits H_tj = 1{U_t <= tau_j}. For every level, two moments must be zero under a
    correct forecast: unconditional (H_tj - tau_j) and conditional
    (H_tj - tau_j) * (H_{t-1,j} - tau_j).
    * wcc_stat: sum_j w_j T (gbar_uc_j^2 / v_j + gbar_ind_j^2 / v_j^2), v_j = tau_j (1 - tau_j)
      - a weighted coverage statistic, larger = worse; calibrate by Monte Carlo.
    * wcc_wald: joint Wald over all 2J moments with the exact null covariance ~ chi2(2J).
      Asymptotic size is oversized at small n (about 13% at n=300, 6% at
      n=2000 for a 5% test), because the 1% levels see few hits: use the MC p.
    * qws: quantile-weighted score: mean over t and j of w_j * pinball loss on the
      PIT scale (forecast-independent units)."""
    lv = np.asarray(levels, float)
    w = left_tail_weights(lv) if weights is None else np.asarray(weights, float) / np.sum(weights)
    H = (u[:, None] <= lv[None, :]).astype(float) - lv[None, :]
    g_uc, g_ind = H[1:], H[1:] * H[:-1]
    T = len(g_uc)
    den = lv * (1 - lv)
    stat = float(np.sum(w * T * (g_uc.mean(0) ** 2 / den + g_ind.mean(0) ** 2 / den ** 2)))
    g = np.concatenate([g_uc.mean(0), g_ind.mean(0)])
    # Under H0 (U iid uniform) the moment covariance is known exactly:
    # Cov(h_j, h_k) = C_jk = min(tau_j, tau_k) - tau_j tau_k for the coverage block,
    # C_jk^2 for the independence block, zero across blocks and lags. This is a
    # score test, so no HAC estimate is needed (and HAC is badly sized for the
    # rare-hit tail levels).
    C = np.minimum.outer(lv, lv) - np.outer(lv, lv)
    Om = np.block([[C, np.zeros_like(C)], [np.zeros_like(C), C * C]])
    wald = float(T * g @ np.linalg.solve(Om, g))
    df = len(g)
    pin = (lv[None, :] - (u[:, None] <= lv[None, :])) * (u[:, None] - lv[None, :])
    return {"wcc_stat": stat, "wcc_wald": wald, "wcc_p": float(stats.chi2.sf(wald, df)), "wcc_df": df,
            "qws": float(np.mean(pin @ w))}


def distribution_distances(u: np.ndarray) -> dict:
    grid = (np.arange(len(u)) + 0.5) / len(u)
    z = stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
    zg = stats.norm.ppf(grid)
    return {"wasserstein_pit": float(stats.wasserstein_distance(u, grid)),
            "energy_pit": float(stats.energy_distance(u, grid)),
            "wasserstein_z": float(stats.wasserstein_distance(z, zg)),
            "energy_z": float(stats.energy_distance(z, zg))}


def tail_scores(y: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> dict:
    """VaR quantile (tick) loss; FZ0 joint (VaR, ES) loss (Patton, Ziegel & Chen 2019,
    requires ES < 0); Acerbi-Szekely Z2 (0 under correct ES, negative = ES too mild)."""
    hit = (y <= var).astype(float)
    tick = float(np.mean((hit - alpha) * (var - y)))
    es_ = np.minimum(es, -1e-12)
    fz0 = float(np.mean(-hit * (var - y) / (alpha * es_) + var / es_ + np.log(-es_) - 1))
    z2 = float(np.sum(y * hit / (len(y) * alpha * -es_)) + 1.0)
    return {"tick_loss": tick, "fz0_loss": fz0, "acerbi_z2": z2}


# =========================================================================== #
# 3. Evaluation + null-imposed Monte Carlo calibration
# =========================================================================== #
TEST_KEYS = {  # statistic -> direction (larger = worse)
    "ks_stat": 1, "ad_stat": 1, "berkowitz_lr": 1, "lb_z_stat": 1, "lb_z2_stat": 1,
    "lr_uc": 1, "lr_ind": 1, "lr_cc": 1, "dq_hac_wald": 1, "pit_hac_wald": 1,
    "wasserstein_pit": 1, "energy_pit": 1, "acerbi_z2_abs": 1, "wcc_stat": 1, "wcc_wald": 1,
}
ASYMPTOTIC_P = {  # statistic -> its asymptotic p-value key (used by size_power)
    "ks_stat": "ks_p", "berkowitz_lr": "berkowitz_p", "lb_z_stat": "lb_z_p", "lb_z2_stat": "lb_z2_p",
    "lr_uc": "lr_uc_p", "lr_ind": "lr_ind_p", "lr_cc": "lr_cc_p", "dq_hac_wald": "dq_hac_p",
    "pit_hac_wald": "pit_hac_p", "wcc_wald": "wcc_p",
}


def evaluate(y: np.ndarray, forecasts: list[Forecast], alpha: float = 0.05,
             var: np.ndarray | None = None, es: np.ndarray | None = None) -> dict:
    y = np.asarray(y, float)
    u = np.clip(np.array([float(f.cdf(yy)) for f, yy in zip(forecasts, y, strict=True)]), 1e-10, 1 - 1e-10)
    if var is None:
        var = np.array([float(f.qf(alpha)) for f in forecasts])
    if es is None:
        es = np.array([expected_shortfall(f, alpha) for f in forecasts])
    hits = y <= var
    out = {"n": len(y), "alpha": alpha}
    out |= pit_uniformity(u)
    out |= pit_dependence(u)
    out |= christoffersen(hits, alpha)
    out |= conditional_calibration(u, hits, alpha, var)
    out |= distribution_distances(u)
    out |= weighted_coverage(u)
    out |= tail_scores(y, var, es, alpha)
    out["acerbi_z2_abs"] = abs(out["acerbi_z2"])
    return out


def null_calibrated(y: np.ndarray, forecasts: list[Forecast], alpha: float = 0.05,
                    n_sims: int = 300, seed: int = 0) -> dict:
    """Finite-sample p-values: simulate y*_t = QF_t(U_t), U iid uniform (the null
    that the forecasts are correct), recompute every statistic, and report
    p = (1 + #{null >= observed}) / (1 + n_sims). VaR/ES are fixed per forecast."""
    var = np.array([float(f.qf(alpha)) for f in forecasts])
    es = np.array([expected_shortfall(f, alpha) for f in forecasts])
    obs = evaluate(y, forecasts, alpha, var, es)
    rng = np.random.default_rng(seed)
    U = rng.uniform(1e-6, 1 - 1e-6, (n_sims, len(y)))
    Y = np.column_stack([np.asarray(f.qf(U[:, t]), float) for t, f in enumerate(forecasts)])
    null = {k: [] for k in TEST_KEYS}
    for i in range(n_sims):
        r = evaluate(Y[i], forecasts, alpha, var, es)
        for k in TEST_KEYS:
            null[k].append(r[k])
    return _mc_pvalues(obs, null, n_sims)


def _mc_pvalues(obs: dict, null: dict, n_sims: int) -> dict:
    """Per-test MC p-values plus a composite: the minimum p over the battery,
    itself calibrated against the null distribution of the minimum p (so the
    multiplicity of the battery is accounted for)."""
    N = np.column_stack([np.asarray(null[k]) for k in TEST_KEYS])       # sims x K
    o = np.array([obs[k] for k in TEST_KEYS])
    p_obs = (1 + (o <= N).sum(0)) / (1 + n_sims)
    for k, p in zip(TEST_KEYS, p_obs, strict=True):
        obs[f"{k}_mc_p"] = float(p)
    # null p-values of each simulated draw against the others (rank based)
    ranks = (N[:, None, :] >= N[None, :, :]).sum(0)                     # sims x K
    p_null = ranks / n_sims
    min_null = p_null.min(1)
    obs["composite_min_p"] = float(p_obs.min())
    obs["composite_mc_p"] = float((1 + np.sum(min_null <= p_obs.min())) / (1 + n_sims))
    return obs


def refit_null(y: np.ndarray, history: np.ndarray, forecaster: Callable, alpha: float = 0.05,
               n_sims: int = 50, seed: int = 0) -> dict:
    """Parameter-uncertainty-aware calibration (parametric bootstrap with re-estimation).
    ``forecaster(past) -> Forecast`` is the full procedure, including estimation.
    Each null series is built recursively: y*_t = QF_t*(U_t) where F_t* is the
    forecaster applied to the simulated past, so estimation error is reproduced
    inside the null instead of being ignored. ``history`` seeds the first window."""
    hist = np.asarray(history, float)
    fc = []
    for t in range(len(y)):
        fc.append(forecaster(np.concatenate([hist, y[:t]])))
    var = np.array([float(f.qf(alpha)) for f in fc])
    es = np.array([expected_shortfall(f, alpha) for f in fc])
    obs = evaluate(y, fc, alpha, var, es)
    rng = np.random.default_rng(seed)
    null = {k: [] for k in TEST_KEYS}
    for _ in range(n_sims):
        ys, fs = np.empty(len(y)), []
        for t in range(len(y)):
            f = forecaster(np.concatenate([hist, ys[:t]]))
            ys[t] = float(f.qf(rng.uniform(1e-6, 1 - 1e-6)))
            fs.append(f)
        r = evaluate(ys, fs, alpha)
        for k in TEST_KEYS:
            null[k].append(r[k])
    return _mc_pvalues(obs, null, n_sims)


def size_power(dgp: Callable, candidates: dict[str, Callable], n: int = 500, n_rep: int = 200,
               level: float = 0.05, alpha: float = 0.05, seed: int = 0) -> dict[str, dict[str, float]]:
    """Empirical rejection rates over repeated samples, using each test's asymptotic
    p-value. ``dgp(n, rng) -> (y, truth_forecasts)``; ``candidates[name](truth) ->
    forecasts``. For the correct candidate the rate is the empirical size (should be
    near ``level``); for the others it is power."""
    rng = np.random.default_rng(seed)
    hits = {c: {k: 0 for k in ASYMPTOTIC_P} for c in candidates}
    for _ in range(n_rep):
        y, truth = dgp(n, rng)
        for c, make in candidates.items():
            r = evaluate(y, make(truth), alpha)
            for k, pk in ASYMPTOTIC_P.items():
                hits[c][k] += r[pk] < level
    return {c: {k: v / n_rep for k, v in h.items()} for c, h in hits.items()}


def gjr_forecasts(r, law: str = "skewt", block: int = 63, min_train: int = 504):
    """One-day forecasts from the engine's walk-forward GJR, for r[t0:] with t0 the first fit.
    ``law``: 'normal', or 'skewt' (Hansen skew-t fitted to each block's in-sample residuals)."""
    import bsm_event as be
    r = np.asarray(r, float)
    wf = be.walk_forward_gjr(r, block=block, min_train=min_train)
    laws = [be.HansenSkewT(z=z) for z in wf.z_insample] if law == "skewt" else None
    t0, out = wf.starts[0], []
    for t in range(t0, len(r)):
        b = int(wf.block_of[t])
        p, s = wf.params[b], math.sqrt(wf.sigma2[t])
        out.append(Normal(p.mu, s) if laws is None
                   else HansenSkewT(eta=laws[b].eta, lam=laws[b].lam, loc=p.mu, scale=s))
    return r[t0:], out


# =========================================================================== #
# 4. Synthetic demonstration
# =========================================================================== #
def _garch_vol(n: int, rng, omega=0.02, a=0.08, b=0.9) -> np.ndarray:
    h = np.empty(n)
    h[0] = omega / (1 - a - b)
    e = rng.standard_normal(n)
    for t in range(1, n):
        h[t] = omega + a * h[t - 1] * e[t - 1] ** 2 + b * h[t - 1]
    return np.sqrt(h)


def demo(n: int = 750, n_sims: int = 200, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    vol = _garch_vol(n, rng)
    truth = [HansenSkewT(eta=5.0, lam=-0.3, scale=s) for s in vol]
    y = np.array([float(f.qf(rng.uniform())) for f in truth])
    cands = {
        "correct (skew-t, true vol)": truth,
        "no skew (Student-t, lam=0)": [HansenSkewT(eta=5.0, lam=0.0, scale=s) for s in vol],
        "Normal, true vol": [Normal(0.0, s) for s in vol],
        "skew-t, constant vol": [HansenSkewT(eta=5.0, lam=-0.3, scale=float(vol.mean()))] * n,
    }
    show = ["hit_rate", "lr_uc_mc_p", "lr_ind_mc_p", "lr_cc_mc_p", "dq_hac_wald_mc_p",
            "pit_hac_wald_mc_p", "berkowitz_lr_mc_p", "lb_z2_stat_mc_p", "wasserstein_pit_mc_p",
            "acerbi_z2", "acerbi_z2_abs_mc_p", "fz0_loss"]
    print(f"Synthetic: n={n}, truth = Hansen skew-t (eta=5, lam=-0.3) with GARCH(1,1) vol, alpha=5%\n")
    print(f"{'statistic':<22}" + "".join(f"{k[:26]:>28}" for k in cands))
    res = {k: null_calibrated(y, v, 0.05, n_sims, seed) for k, v in cands.items()}
    for s in show:
        print(f"{s:<22}" + "".join(f"{res[k][s]:>28.4f}" for k in cands))


def size_power_report(n: int = 500, n_rep: int = 200, seed: int = 5) -> None:
    def dgp(n_, rng):
        vol = _garch_vol(n_, rng)
        truth = [HansenSkewT(eta=5.0, lam=-0.3, scale=s) for s in vol]
        return np.array([float(f.qf(rng.uniform())) for f in truth]), truth
    cands = {
        "correct (size)": lambda tr: tr,
        "no skew": lambda tr: [HansenSkewT(5.0, 0.0, 0.0, f.scale) for f in tr],
        "Normal": lambda tr: [Normal(0.0, f.scale) for f in tr],
        "constant vol": lambda tr: [HansenSkewT(5.0, -0.3, 0.0, float(np.mean([g.scale for g in tr])))] * len(tr),
    }
    res = size_power(dgp, cands, n, n_rep, seed=seed)
    print(f"Rejection rates at 5%, n={n}, {n_rep} replications (asymptotic p-values)\n")
    print(f"{'test':<16}" + "".join(f"{c:>18}" for c in res))
    for k in ASYMPTOTIC_P:
        print(f"{k:<16}" + "".join(f"{res[c][k]:>18.3f}" for c in res))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--size-power", action="store_true", help="repeated-sample size/power table")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args(argv)
    if a.demo:
        demo(n_sims=a.sims)
    if a.size_power:
        size_power_report(n_rep=a.reps)
    if not (a.demo or a.size_power):
        ap.print_help()


if __name__ == "__main__":
    main()
