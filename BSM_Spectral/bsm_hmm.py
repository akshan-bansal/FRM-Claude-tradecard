#!/usr/bin/env python3
"""bsm_hmm.py -- a four-variable hidden Markov (regime) simulator, fed by and feeding the BSM spectral engine.

Post-GBM queue (NEXT_SESSION.md section 4): the engine draws its state shocks (dS, dv) from a Gaussian circle
(GBM-like) or from one GJR law. Here the shocks come from a regime-switching model instead, so the h-day state
change is a mixture over regimes: calm and stressed days cluster, and the tails are fatter where the regimes
say they should be.

Observed, per day t (point in time; all four come out of bsm_event):
  r      log return of the index                                   S[t] -> S[t+1]
  dlogV  log change of its vol index (or the engine's GJR stand-in)  V[t] -> V[t+1]
  z      the return standardised by the engine's walk-forward GJR forecast for it: above 1 in size when
         the day moved more than GARCH expected
  vrp    log implied vol minus log GJR forecast vol (annualised) at the day's open, log V[t]/100 -
         log sqrt(days * sigma2[t]): what options price beyond the GARCH state
Everything GJR-derived is the forecast made before the day's return. A forecast made after it (sigma2[t+1])
is a kinked function of that return through GJR's leverage term, and Gaussian atoms then split up days from
down days instead of finding regimes.

Hidden: K regimes ("atoms"), a Markov chain with transition matrix A; regime k emits N(mu_k, Sigma_k) in 4-D.
K is chosen up to 10 by held-out log-likelihood on a chronological split. Atoms are added one at a time,
and an addition is kept only if the held-out per-day predictive density beats the last kept K by
`min_gain` nats and two block-bootstrap standard errors, and every atom of it contributes: removing it
(its transitions renormalised) costs the held-out sample at least `min_gain` nats per day, and it holds
at least `min_share` of the days. The first addition that does not pay ends the search. Larger K is not
kept for its in-sample fit.

Simulation: the regime of the first simulated day is drawn from the filtered regime probabilities at the
origin times A; then the chain runs. Within a regime the 4-D shock is Gaussian, or ('fhs') bootstrapped from
that regime's whitened in-sample residuals. (r, dlogV) propagate the engine's state (S, v); z and vrp are
emitted with them and identify the regime at the origin.

Spectral feed: the simulator's h-day state changes (dS, dv) are whitened by their own covariance and handed
to bsm_event.spectral_var, so the series-trust gate, the Taylor-4 P&L and the exact repricing all see the
regime mixture instead of a Gaussian circle with the same covariance.

Validation: walk-forward h-day VaR of a long unit position against the engine's GJR 'scaled' and 'path'
VaRs (bsm_event.run_horizon_backtest) on the same non-overlapping windows, with Kupiec, Christoffersen,
pinball loss and paired_power. Point in time: features use the engine's walk-forward GJR, the HMM is refit
only on rows before each origin, and the number of atoms is chosen once, on the first training window.

This module does not change bsm_event.py (whose source hash is part of the live spectral VaR gate's
risk_check_version), and no gate reads it. It is research: synthetic data exercises the code paths and says
nothing about real markets.

Install: python -m pip install numpy scipy
Run:     python bsm_hmm.py --selftest
         python bsm_hmm.py --demo                          (a GJR world and a regime world, both synthetic)
         python bsm_hmm.py --data data --underlying SPX [--horizon 5] [--shocks fhs] [--export hmm.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field

import bsm_event as be
import numpy as np
from scipy.linalg import solve_triangular

VARIABLES = ('r', 'dlogV', 'z', 'vrp')
K_MAX = 10
LOG2PI = math.log(2.0 * math.pi)
_A_FLOOR = 1e-6


# ---------------------------------------------------------------------------
# 1. Features from the engine
# ---------------------------------------------------------------------------

@dataclass
class Features:
    X: np.ndarray           # (m, 4): one row per usable return, columns VARIABLES
    t: np.ndarray           # row i describes r[t[i]] (S[t] -> S[t+1]); it is known at the close of t + 1
    wf: be.WalkForward      # the engine's walk-forward GJR the z and vrp columns come from


def features(S, V, days_per_year=252, block=63, min_train=504, wf=None):
    """The four observed variables, point in time.

    Row t uses the GJR forecast for r[t] (sigma2[t], fitted on r[:t] only) and V at the closes of t and
    t + 1, so every value in it is known at the close of day t + 1. Rows start once the walk-forward GJR
    has its first fit."""
    S = np.asarray(S, dtype=float)
    V = np.asarray(V, dtype=float)
    if S.shape != V.shape or np.any(S <= 0) or np.any(V <= 0):
        raise ValueError('S and V must be positive and the same length')
    r = np.diff(np.log(S))
    wf = wf or be.walk_forward_gjr(r, block, min_train)
    s2 = wf.sigma2
    ok = np.isfinite(s2[:-1]) & (s2[:-1] > 0)
    t = np.arange(len(r))[ok]
    mu = np.array([wf.params[b].mu for b in wf.block_of[t]])
    z = (r[t] - mu) / np.sqrt(s2[t])
    with np.errstate(invalid='ignore'):
        vrp = np.log(V / 100.0) - 0.5 * np.log(days_per_year * np.where(s2 > 0, s2, np.nan))   # at each close
    X = np.column_stack([r[t], np.diff(np.log(V))[t], z, vrp[t]])
    return Features(X, t, wf)


# ---------------------------------------------------------------------------
# 2. Gaussian HMM: emissions, forward-backward, EM
# ---------------------------------------------------------------------------

@dataclass
class GaussianHMM:
    pi: np.ndarray          # (K,) initial regime probabilities
    A: np.ndarray           # (K, K) transitions, rows sum to 1
    mu: np.ndarray          # (K, d)
    cov: np.ndarray         # (K, d, d)
    loglik: float = float('nan')
    n_iter: int = 0
    resid: list = field(default_factory=list, repr=False)   # per regime whitened residuals ('fhs')

    @property
    def K(self):
        return len(self.pi)

    def chol(self):
        return np.array([be.cov_factor(c) for c in self.cov])

    def log_emission(self, X):
        """(T, K) log N(x_t; mu_k, Sigma_k)."""
        X = np.atleast_2d(X)
        out = np.empty((len(X), self.K))
        for k in range(self.K):
            L = np.linalg.cholesky(self.cov[k])
            sol = solve_triangular(L, (X - self.mu[k]).T, lower=True)
            out[:, k] = -0.5 * (X.shape[1] * LOG2PI + 2.0 * np.log(np.diag(L)).sum() + (sol * sol).sum(0))
        return out

    def stationary(self):
        w, v = np.linalg.eig(self.A.T)
        p = np.real(v[:, np.argmin(np.abs(w - 1.0))])
        p = np.abs(p)
        return p / p.sum()

    def durations(self):
        """Expected days in a regime once entered, 1 / (1 - A_kk)."""
        return 1.0 / np.maximum(1.0 - np.diag(self.A), 1e-12)

    def to_dict(self):
        return {'K': self.K, 'pi': self.pi.tolist(), 'A': self.A.tolist(), 'mu': self.mu.tolist(),
                'cov': self.cov.tolist(), 'loglik': self.loglik, 'n_iter': self.n_iter}


def predictive(h, X, start=None):
    """Per-day log p(x_t | x_1..t-1) under `h`, from `start` (default: stationary). Sums to the loglik."""
    pi = h.stationary() if start is None else np.asarray(start, dtype=float)
    logB = h.log_emission(X)
    m = logB.max(axis=1, keepdims=True)
    B = np.exp(logB - m)
    out = np.empty(len(X))
    a = pi
    for t in range(len(X)):
        a = (a if t == 0 else a @ h.A) * B[t]
        c = a.sum()
        out[t] = math.log(c) + m[t, 0]
        a = a / c
    return out


def forward_backward(logB, pi, A, backward=True):
    """Scaled forward-backward. Returns (loglik, alpha, gamma, xi_sum); alpha[t] is P(s_t | x_1..t)."""
    T, K = logB.shape
    m = logB.max(axis=1, keepdims=True)
    B = np.exp(logB - m)
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    loglik = float(np.log(c).sum() + m.sum())
    if not backward:
        return loglik, alpha, None, None
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi_sum = (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None])) * A
    return loglik, alpha, gamma, xi_sum


def _reg(X):
    return 1e-3 * np.diag(np.var(X, axis=0) + 1e-12)


def _mstep(X, gamma, xi_sum, reg):
    Nk = gamma.sum(axis=0) + 1e-10
    mu = (gamma.T @ X) / Nk[:, None]
    cov = np.empty((len(Nk), X.shape[1], X.shape[1]))
    for k in range(len(Nk)):
        D = X - mu[k]
        cov[k] = (gamma[:, k, None] * D).T @ D / Nk[k] + reg
    A = xi_sum + _A_FLOOR
    A /= A.sum(axis=1, keepdims=True)
    pi = gamma[0] + _A_FLOOR
    return pi / pi.sum(), A, mu, cov


def _kmeanspp(Z, K, rng):
    centres = [Z[rng.integers(len(Z))]]
    for _ in range(1, K):
        d2 = np.min([((Z - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(Z[rng.choice(len(Z), p=d2 / d2.sum())])
    C = np.array(centres)
    for _ in range(20):
        lab = np.argmin(((Z[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        C = np.array([Z[lab == k].mean(0) if np.any(lab == k) else C[k] for k in range(K)])
    return lab


def _init(X, K, rng):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    lab = _kmeanspp(Z, K, rng)
    gamma = np.eye(K)[lab] * 0.9 + 0.1 / K
    stay = 0.95 if K > 1 else 1.0
    A = np.full((K, K), (1 - stay) / max(K - 1, 1)) + np.eye(K) * (stay - (1 - stay) / max(K - 1, 1))
    pi, _, mu, cov = _mstep(X, gamma, A * len(X), _reg(X))
    return GaussianHMM(pi, A, mu, cov)


def _canonical(h):
    """Order regimes by the volatility of their first variable (r): regime 0 is the calmest."""
    order = np.argsort(np.sqrt(h.cov[:, 0, 0]))
    return GaussianHMM(h.pi[order], h.A[np.ix_(order, order)], h.mu[order], h.cov[order], h.loglik, h.n_iter)


def em(X, h, max_iter=200, tol=1e-6):
    """Baum-Welch from `h`; stops when the log-likelihood gains less than `tol` nats per observation."""
    reg = _reg(X)
    prev = -np.inf
    for it in range(1, max_iter + 1):
        ll, _, gamma, xi = forward_backward(h.log_emission(X), h.pi, h.A)
        pi, A, mu, cov = _mstep(X, gamma, xi, reg)
        h = GaussianHMM(pi, A, mu, cov, ll, it)
        if ll - prev < tol * len(X):
            break
        prev = ll
    h.loglik = forward_backward(h.log_emission(X), h.pi, h.A, backward=False)[0]
    return h


def fit_hmm(X, K, n_init=4, seed=0, max_iter=200, tol=1e-6, init=None):
    """Best of `n_init` k-means++ starts (or one warm start from `init`), in canonical regime order."""
    X = np.asarray(X, dtype=float)
    if K < 1 or len(X) < 5 * K * (X.shape[1] + 1):
        raise ValueError(f'{len(X)} rows are too few for {K} regimes')
    starts = [init] if init is not None else [_init(X, K, np.random.default_rng([seed, K, i])) for i in range(n_init)]
    best = None
    for h0 in starts:
        h = em(X, h0, max_iter, tol)
        if best is None or h.loglik > best.loglik:
            best = h
    best = _canonical(best)
    attach_residuals(best, X)
    return best


def attach_residuals(h, X):
    """Whitened residuals of the rows each regime most probably emitted (for 'fhs' shocks)."""
    _, _, gamma, _ = forward_backward(h.log_emission(X), h.pi, h.A)
    lab = gamma.argmax(1)
    L = h.chol()
    h.resid = [solve_triangular(L[k], (X[lab == k] - h.mu[k]).T, lower=True).T for k in range(h.K)]
    return h


def filtered(h, X, start=None):
    """(loglik, alpha): P(regime at row t | rows up to t), from `start` (default: stationary)."""
    pi = h.stationary() if start is None else np.asarray(start, dtype=float)
    ll, alpha, _, _ = forward_backward(h.log_emission(X), pi, h.A, backward=False)
    return ll, alpha


def drop_atom(h, k):
    """The model without regime k: its transitions renormalised over the regimes left."""
    keep = [j for j in range(h.K) if j != k]
    A = h.A[np.ix_(keep, keep)]
    A = A / A.sum(axis=1, keepdims=True)
    pi = h.pi[keep] / h.pi[keep].sum()
    return GaussianHMM(pi, A, h.mu[keep], h.cov[keep])


def atom_contributions(h, X, start=None):
    """Held-out nats per observation each regime earns: loglik(model) - loglik(model without it)."""
    base = filtered(h, X, start)[0]
    if h.K == 1:
        return np.array([np.inf])
    out = []
    for k in range(h.K):
        hk = drop_atom(h, k)
        s = None if start is None else np.delete(start, k) / max(np.delete(start, k).sum(), 1e-300)
        out.append((base - filtered(hk, X, s)[0]) / len(X))
    return np.array(out)


# ---------------------------------------------------------------------------
# 3. Choosing the atoms: up to 10, each kept only for its held-out contribution
# ---------------------------------------------------------------------------

@dataclass
class Selection:
    K: int
    model: GaussianHMM
    table: list             # one dict per K tried


def select_atoms(X, k_max=K_MAX, val_frac=0.3, min_gain=0.005, min_share=0.02, n_init=4, seed=0, log=print):
    """Add atoms one at a time, K = 1, 2, ... k_max, fitted on the first (1 - val_frac) of X, while each
    addition pays on the held-out rest: its per-day predictive log density beats the last kept K by at least
    `min_gain` nats and by two block-bootstrap standard errors, and every atom of it earns at least
    `min_gain` held out and holds `min_share` of the training days. The first K that does not pay ends the
    run (the table still shows every K). The kept K is refit on all of X."""
    X = np.asarray(X, dtype=float)
    n_tr = int(len(X) * (1 - val_frac))
    tr, va = X[:n_tr], X[n_tr:]
    table, best_K, best_lp, stopped = [], 1, None, False
    for K in range(1, k_max + 1):
        try:
            h = fit_hmm(tr, K, n_init=n_init, seed=seed)
        except ValueError as exc:
            log(f'  K={K}: {exc}')
            break
        _, alpha = filtered(h, tr, h.pi)
        start = alpha[-1] @ h.A
        lp = predictive(h, va, start)
        contrib = atom_contributions(h, va, start)
        _, _, gamma, _ = forward_backward(h.log_emission(tr), h.pi, h.A)
        share = gamma.mean(0)
        n_par = (K - 1) + K * (K - 1) + K * (X.shape[1] + X.shape[1] * (X.shape[1] + 1) // 2)
        bic = -2 * h.loglik + n_par * math.log(len(tr))
        if best_lp is None:
            gain = {'mean': float('nan'), 'se': float('nan')}
            pays = True
        else:
            gain = be.paired_power(lp - best_lp, block=5)
            pays = bool(gain['mean'] >= max(min_gain, 2 * gain['se']) and np.all(contrib >= min_gain)
                        and np.all(share >= min_share))
        kept = pays and not stopped
        if kept:
            best_K, best_lp = K, lp
        stopped = stopped or not pays
        table.append({'K': K, 'train_ll': h.loglik / len(tr), 'heldout_ll': float(lp.mean()), 'bic': bic,
                      'gain': gain['mean'], 'gain_se': gain['se'], 'min_contribution': float(contrib.min()),
                      'min_share': float(share.min()), 'kept': kept})
    log('  K  train ll/day  held-out ll/day  gain vs kept (se)      BIC   weakest atom: nats/day  share  kept')
    for row in table:
        g = '' if math.isnan(row['gain']) else f"{row['gain']:+.4f} ({row['gain_se']:.4f})"
        log(f"{row['K']:3d}  {row['train_ll']:12.4f}  {row['heldout_ll']:15.4f}  {g:>18s}  {row['bic']:8.0f}"
            f"   {row['min_contribution']:20.4f}  {100 * row['min_share']:4.1f}%  {'yes' if row['kept'] else '-'}")
    model = fit_hmm(X, best_K, n_init=n_init, seed=seed)
    log(f'  -> {best_K} atom{"s" if best_K > 1 else ""} (refit on all {len(X)} rows)')
    return Selection(best_K, model, table)


def describe(h, days_per_year=252, log=print):
    """One line per atom in readable units."""
    share = h.stationary()
    dur = h.durations()
    log('  atom  share  days  r ann.mean  r ann.vol  dlogV sd  corr(r,dV)  z sd  vrp mean')
    for k in range(h.K):
        sd = np.sqrt(np.diag(h.cov[k]))
        corr = h.cov[k][0, 1] / (sd[0] * sd[1])
        log(f'  {k:4d}  {100 * share[k]:4.1f}%  {dur[k]:4.0f}  {100 * days_per_year * h.mu[k, 0]:+9.1f}%'
            f'  {100 * math.sqrt(days_per_year) * sd[0]:8.1f}%  {sd[1]:8.3f}  {corr:+10.2f}'
            f'  {sd[2]:4.2f}  {h.mu[k, 3]:+8.3f}')


# ---------------------------------------------------------------------------
# 4. Simulation
# ---------------------------------------------------------------------------

def simulate(h, post, H, n, seed=0, shocks='gauss'):
    """(X, states): n paths of H days. `post` is P(regime | the origin's last observed day)."""
    rng = np.random.default_rng(seed)
    d = h.mu.shape[1]
    L = h.chol()
    cumA = np.cumsum(h.A, axis=1)
    p0 = np.asarray(post, dtype=float) @ h.A
    s = np.minimum(np.searchsorted(np.cumsum(p0), rng.random(n)), h.K - 1)
    X = np.empty((n, H, d))
    states = np.empty((n, H), dtype=int)
    for t in range(H):
        if t:
            s = np.minimum((rng.random(n)[:, None] > cumA[s]).sum(1), h.K - 1)
        states[:, t] = s
        for k in np.unique(s):
            idx = np.where(s == k)[0]
            res = h.resid[k] if shocks == 'fhs' and len(h.resid) == h.K else None
            if res is not None and len(res) >= 30:
                z = res[rng.integers(0, len(res), len(idx))]
            else:
                z = rng.standard_normal((len(idx), d))
            X[idx, t] = h.mu[k] + z @ L[k].T
    return X, states


def state_paths(X, S0, V0):
    """Index and vol-index levels along simulated paths, shape (n, H + 1)."""
    r, dv = X[:, :, 0], X[:, :, 1]
    lead = np.zeros((len(X), 1))
    return (S0 * np.exp(np.hstack([lead, np.cumsum(r, axis=1)])),
            V0 * np.exp(np.hstack([lead, np.cumsum(dv, axis=1)])))


# ---------------------------------------------------------------------------
# 5. Walk-forward VaR against the engine's GJR paths
# ---------------------------------------------------------------------------

def run_hmm_backtest(dates, S, V, H=5, levels=(0.95, 0.975, 0.99), block=63, min_train=504, refit=252,
                     hmm_min=756, k_max=K_MAX, n_paths=4000, shocks='gauss', tail_k=None, days_per_year=252,
                     seed=0, log=print):
    """h-day VaR of a long unit position: HMM paths vs the engine's 'scaled' and 'path' GJR VaRs, same windows."""
    r = np.diff(np.log(np.asarray(S, dtype=float)))
    F = features(S, V, days_per_year, block, min_train)
    eng = be.run_horizon_backtest(dates, S, H, levels, block, min_train, tail_k=tail_k, seed=seed,
                                  log=lambda *a: None)
    ts_all = np.arange(min_train, len(r) - H + 1, H)
    usable = np.searchsorted(F.t, ts_all)          # rows with t < origin: known at the origin's close
    keep = usable >= hmm_min
    if not keep.any():
        raise ValueError('not enough history for the HMM: lower hmm_min or add data')
    ts, idx, rows = ts_all[keep], np.where(keep)[0], usable[keep]
    lv = np.asarray(levels, dtype=float)
    real = eng['real'][idx]
    log(f'choosing atoms on the first {rows[0]} feature rows (before {dates[ts[0]]}):')
    sel = select_atoms(F.X[:rows[0]], k_max=k_max, seed=seed, log=log)
    h, fitted_at = sel.model, rows[0]
    _, alpha = filtered(h, F.X, h.pi)
    var = np.zeros((len(ts), len(lv)))
    for i, (t0, m) in enumerate(zip(ts, rows, strict=True)):
        if m - fitted_at >= refit:
            h = fit_hmm(F.X[:m], sel.K, init=h, seed=seed)
            fitted_at = m
            _, alpha = filtered(h, F.X, h.pi)        # alpha[j] uses rows <= j only
        X, _ = simulate(h, alpha[m - 1], H, n_paths, seed=[seed, int(t0)], shocks=shocks)
        var[i] = 1.0 - np.exp(np.quantile(X[:, :, 0].sum(1), 1.0 - lv))
    out = {'n': len(ts), 'K': sel.K, 'selection': sel, 'model': h, 'real': real,
           'var': {'scaled': eng['var']['scaled'][idx], 'path': eng['var']['path'][idx], 'hmm': var}}
    log(f'\n{H}-day VaR, long unit position, {len(ts)} non-overlapping windows {dates[ts[0] + 1]} .. '
        f'{dates[ts[-1] + H]}; HMM with {sel.K} atoms, {shocks} shocks, refit every {refit} rows')
    log('model    level  breach%  nominal  Kupiec p  Chr. cc p  pinball     d(hmm - path)      power')
    for li, a in enumerate(lv):
        pb = {k: be.pinball(real, v[:, li], a) for k, v in out['var'].items()}
        pw = be.paired_power(pb['hmm'] - pb['path'], block=4)
        for k in ('scaled', 'path', 'hmm'):
            hits = real > out['var'][k][:, li]
            extra = f'  {pw["mean"]:+.2e} +- {pw["se"]:.1e}  {pw["power"]:.2f}' if k == 'hmm' else ''
            log(f'{k:8s} {a:5.3f}  {100 * hits.mean():6.2f}  {100 * (1 - a):6.2f}   {be.kupiec(hits, 1 - a)[1]:7.3f}'
                f'   {be.christoffersen(hits, 1 - a)["p_cc"]:7.3f}   {pb[k].mean():.3e}{extra}')
        out.setdefault('hits', {})[float(a)] = {k: real > v[:, li] for k, v in out['var'].items()}
    return out


# ---------------------------------------------------------------------------
# 6. Feeding the spectral engine
# ---------------------------------------------------------------------------

def spectral_feed(h, post, S0, V0, model, H, levels=(0.95, 0.99), position=1.0, n=20000, seed=0,
                  shocks='gauss', days_per_year=252):
    """Spectral VaR of `model` over H days with state shocks from the HMM, beside Gaussian shocks of the
    same covariance (the engine's circle). The state is (S, v), v = V / 100 as in bsm_event."""
    X, _ = simulate(h, post, H, n, seed=seed, shocks=shocks)
    Sp, Vp = state_paths(X, S0, V0)
    state0 = np.array([S0, V0 / 100.0])
    D = np.column_stack([Sp[:, -1] - S0, (Vp[:, -1] - V0) / 100.0])
    Sigma = np.cov(D.T)
    L = be.cov_factor(Sigma)
    z_hmm = solve_triangular(L, D.T, lower=True).T
    z_gauss = np.random.default_rng([seed, 1]).standard_normal(z_hmm.shape)
    horizon = H / days_per_year
    out = {'Sigma': Sigma, 'z_hmm': z_hmm}
    for name, z in (('hmm', z_hmm), ('gaussian', z_gauss)):
        var, rv = be.spectral_var(model, state0, Sigma, z, levels, horizon, position)
        exact = be.exact_pnl(model, state0, rv.L, z, horizon, position)
        out[name] = {'var': var, 'exact': dict(zip(levels, np.quantile(-exact, levels), strict=True)),
                     'action': rv.action, 'rv': rv}
    return out


def export_json(h, post, days_per_year, source, path):
    """The fitted regimes in the units a page needs: daily (r, dlogV) moments per atom, A, and today's mix."""
    atoms = []
    for k in range(h.K):
        sd = np.sqrt(np.diag(h.cov[k]))
        atoms.append({'mean_r': h.mu[k, 0], 'sd_r': sd[0], 'mean_dlogv': h.mu[k, 1], 'sd_dlogv': sd[1],
                      'corr_r_dlogv': h.cov[k][0, 1] / (sd[0] * sd[1]), 'sd_z': sd[2],
                      'mean_vrp': h.mu[k, 3], 'duration_days': float(h.durations()[k])})
    doc = {'model': 'bsm_hmm', 'variables': list(VARIABLES), 'days_per_year': days_per_year, 'source': source,
           'K': h.K, 'A': h.A.tolist(), 'stationary': h.stationary().tolist(), 'now': list(map(float, post)),
           'atoms': atoms}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=1)
    return doc


# ---------------------------------------------------------------------------
# 7. Self-test and demonstration
# ---------------------------------------------------------------------------

def _truth(seed=0):
    """A known three-regime 4-D model: calm, nervous, stressed."""
    A = np.array([[0.97, 0.025, 0.005], [0.05, 0.92, 0.03], [0.04, 0.08, 0.88]])
    mu = np.array([[6e-4, -0.004, 0.05, 0.15], [-2e-4, 0.002, -0.02, 0.08], [-2.5e-3, 0.03, -0.3, -0.05]])
    sd = np.array([[0.006, 0.04, 0.8, 0.05], [0.012, 0.06, 1.0, 0.06], [0.028, 0.12, 1.6, 0.10]])
    rho = [-0.6, -0.7, -0.8]
    cov = []
    for k in range(3):
        C = np.eye(4)
        C[0, 1] = C[1, 0] = rho[k]
        C[0, 2] = C[2, 0] = 0.8
        C[1, 2] = C[2, 1] = rho[k] * 0.8
        cov.append(np.outer(sd[k], sd[k]) * C)
    return GaussianHMM(np.array([0.6, 0.3, 0.1]), A, mu, np.array(cov))


def regime_market(n=3000, seed=7):
    """The other world: three persistent regimes (calm, normal, stressed) switch the index's drift and vol,
    and the vol index follows the regime with AR(1) noise. GJR is misspecified here (vol jumps, then holds);
    in bsm_event.synthetic_market the HMM is (vol mean-reverts smoothly, shocks are skew-t)."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.985, 0.013, 0.002], [0.025, 0.965, 0.010], [0.010, 0.060, 0.930]])
    vol = np.array([0.10, 0.18, 0.45])
    drift = np.array([0.12, 0.03, -0.35])
    s = np.empty(n, dtype=int)
    s[0] = 0
    for t in range(1, n):
        s[t] = rng.choice(3, p=A[s[t - 1]])
    r = drift[s] / 252 + vol[s] / math.sqrt(252) * rng.standard_t(6, n) / math.sqrt(1.5)
    S = 3000.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    a = np.zeros(n + 1)
    eps = rng.standard_normal(n + 1)
    for t in range(1, n + 1):
        a[t] = 0.9 * a[t - 1] + math.sqrt(1 - 0.81) * eps[t]
    V = 100.0 * 1.12 * vol[np.concatenate([[s[0]], s])] * np.exp(0.06 * a)
    dates = np.busday_offset(np.datetime64('2012-01-03'), np.arange(n + 1), roll='forward')
    return dates, S, V


def sample_truth(h, T, seed):
    rng = np.random.default_rng(seed)
    L = h.chol()
    s = np.empty(T, dtype=int)
    s[0] = rng.choice(h.K, p=h.pi)
    for t in range(1, T):
        s[t] = rng.choice(h.K, p=h.A[s[t - 1]])
    X = h.mu[s] + np.einsum('tij,tj->ti', L[s], rng.standard_normal((T, h.mu.shape[1])))
    return X, s


def selftest():
    ok = True

    def check(cond, what):
        nonlocal ok
        print(('  ok   ' if cond else '  FAIL ') + what)
        ok &= bool(cond)

    print('forward-backward against brute force (K=2, T=5):')
    rng = np.random.default_rng(1)
    h = GaussianHMM(np.array([0.7, 0.3]), np.array([[0.9, 0.1], [0.2, 0.8]]), rng.standard_normal((2, 4)) * 0.5,
                    np.array([np.eye(4), 2 * np.eye(4)]))
    X = rng.standard_normal((5, 4))
    logB = h.log_emission(X)
    brute = []
    for path in np.ndindex(*(2,) * 5):
        lp = math.log(h.pi[path[0]]) + logB[0, path[0]]
        for t in range(1, 5):
            lp += math.log(h.A[path[t - 1], path[t]]) + logB[t, path[t]]
        brute.append(lp)
    ll, _, gamma, _ = forward_backward(logB, h.pi, h.A)
    check(abs(ll - np.logaddexp.reduce(brute)) < 1e-9, f'log-likelihood {ll:.9f} matches enumeration')
    check(abs(predictive(h, X, h.pi).sum() - ll) < 1e-9, 'per-day predictive densities sum to it')
    check(np.allclose(gamma.sum(1), 1.0), 'posteriors sum to one')

    print('recovering a known three-regime 4-D model (T=3000):')
    truth = _truth()
    X, s = sample_truth(truth, 3000, seed=3)
    sel = select_atoms(X, k_max=6, n_init=3, seed=0, log=lambda *a: None)
    check(sel.K == 3, f'held-out selection keeps {sel.K} atoms (truth 3)')
    hf = sel.model
    if hf.K == 3:
        check(np.allclose(np.sqrt(hf.cov[:, 0, 0]), np.sqrt(truth.cov[:, 0, 0]), rtol=0.15),
              'per-regime return vols within 15%')
        stay = np.array([np.mean(s[1:][s[:-1] == k] == k) for k in range(3)])   # this sample's own path
        check(np.allclose(np.diag(hf.A), stay, atol=0.04),
              f'regime persistence {np.round(np.diag(hf.A), 3)} within 0.04 of the sample path\'s {np.round(stay, 3)}')
        _, _, g, _ = forward_backward(hf.log_emission(X), hf.pi, hf.A)
        check((g.argmax(1) == s).mean() > 0.85, f'decoded regimes agree on {(g.argmax(1) == s).mean():.0%} of days')

    print('simulation reproduces the model:')
    Xs, st = simulate(truth, truth.stationary(), 1, 200000, seed=5)
    occ = np.bincount(st[:, 0], minlength=3) / len(st)
    check(np.allclose(occ, truth.stationary(), atol=0.01), 'first-day regimes follow post @ A')
    mix_mean = truth.stationary() @ truth.mu
    check(np.allclose(Xs[:, 0].mean(0), mix_mean, atol=3e-3 * np.abs(mix_mean).max() + 2e-4),
          'one-day mean is the regime mixture')
    Xl, _ = simulate(truth, np.eye(3)[2], 40, 4000, seed=6)
    late = Xl[:, -1, 0].std()
    early = Xl[:, 0, 0].std()
    check(early > late, f'a stressed origin decays: day-1 sd {early:.4f} > day-40 sd {late:.4f}')

    print('point in time:')
    _, S, V = be.synthetic_market(n=900, seed=3)
    F1 = features(S, V, min_train=504)
    S2, V2 = S.copy(), V.copy()
    S2[700:] *= 1.3
    V2[700:] *= 2.0
    F2 = features(S2, V2, min_train=504)
    early_rows = F1.t < 690
    check(np.allclose(F1.X[early_rows], F2.X[F2.t < 690]), 'changing days after 700 leaves earlier rows alone')

    print('spectral feed:')
    hf3 = fit_hmm(F1.X, 2, n_init=2)
    _, alpha = filtered(hf3, F1.X, hf3.pi)
    model = be.BSMDigital(strike=float(S[-1]), expiry=21 / be.TRADING_DAYS, skew=-0.3)
    fd = spectral_feed(hf3, alpha[-1], float(S[-1]), float(V[-1]), model, 5, n=8000)
    zc = np.cov(fd['z_hmm'].T)
    check(np.allclose(zc, np.eye(2), atol=1e-8), 'HMM state shocks are whitened by their own covariance')
    check(all(np.isfinite(v) for v in fd['hmm']['var'].values()), f"spectral VaR finite ({fd['hmm']['action']})")
    print('selftest', 'passed' if ok else 'FAILED')
    return ok


def demo(dates, S, V, H=5, shocks='gauss', days_per_year=252, source='synthetic', export=None, skew=-0.3,
         k_max=K_MAX):
    out = run_hmm_backtest(dates, S, V, H=H, shocks=shocks, days_per_year=days_per_year, k_max=k_max)
    h = out['model']
    F = features(S, V, days_per_year)
    _, alpha = filtered(h, F.X, h.pi)
    print(f'\natoms of the last fit ({h.K}):')
    describe(h, days_per_year)
    now = alpha[-1]
    print('regime now: ' + '  '.join(f'{k}:{p:.2f}' for k, p in enumerate(now)))
    S0, V0 = float(S[-1]), float(V[-1])
    model = be.BSMDigital(strike=S0, expiry=21 / days_per_year, skew=skew)
    fd = spectral_feed(h, now, S0, V0, model, H, shocks=shocks, days_per_year=days_per_year)
    print(f'\nspectral VaR of a 21-day ATM digital, {H}-day horizon, state shocks with the HMM covariance:')
    print('shocks     level  spectral VaR  exact repricing  action')
    for name in ('gaussian', 'hmm'):
        for a, v in fd[name]['var'].items():
            print(f'{name:9s}  {a:5.3f}  {v:12.5f}  {fd[name]["exact"][a]:15.5f}  {fd[name]["action"]}')
    if export:
        export_json(h, now, days_per_year, source, export)
        print(f'\nwrote {export}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--demo', action='store_true', help='fit and backtest on two synthetic worlds')
    ap.add_argument('--data', help='directory of FRED-style CSVs (as bsm_event --data)')
    ap.add_argument('--underlying', default='SPX', choices=sorted(be.UNDERLYINGS))
    ap.add_argument('--horizon', type=int, default=5)
    ap.add_argument('--shocks', choices=('gauss', 'fhs'), default='gauss')
    ap.add_argument('--k-max', type=int, default=K_MAX)
    ap.add_argument('--export', help='write the fitted regimes as JSON')
    args = ap.parse_args(argv)
    if args.k_max < 1 or args.k_max > K_MAX:
        ap.error(f'--k-max must be 1..{K_MAX}')
    if args.selftest:
        return 0 if selftest() else 1
    if args.data:
        u = be.UNDERLYINGS[args.underlying]
        dates, S, V = be.load_underlying(args.data, args.underlying)
        demo(dates, S, V, args.horizon, args.shocks, u['days_per_year'], f'{args.underlying} {dates[0]}..{dates[-1]}',
             args.export, u['skew'], args.k_max)
        return 0
    if args.demo:
        print('=== world 1: bsm_event.synthetic_market (GJR, skew-t shocks; no regimes)')
        dates, S, V = be.synthetic_market()
        demo(dates, S, V, args.horizon, args.shocks, 252, 'bsm_event.synthetic_market (seed 7)', None,
             k_max=args.k_max)
        print('\n=== world 2: regime_market (three persistent regimes; GJR misspecified)')
        dates, S, V = regime_market()
        demo(dates, S, V, args.horizon, args.shocks, 252, 'bsm_hmm.regime_market (seed 7)', args.export,
             k_max=args.k_max)
        return 0
    ap.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())
