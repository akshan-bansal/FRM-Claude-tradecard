#!/usr/bin/env python3
"""bsm_kramers_moyal.py -- Kramers-Moyal D1..D4 on bars, where probability mass flows, and where jumps
break the diffusion picture (STARK_5.3).

Research only: nothing on the order path imports this, and it leaves ``bsm_microstructure.py`` and
``bsm_event.py`` untouched. ``bsm_microstructure.kramers_moyal`` gives the same D1..D4 on one tick
series; this module takes them to bars of any size and on to the two questions they answer.

State. A price level is not stationary, so the coefficients are taken over the deviation from trend:

    x_t = (log P_t - mean(log P_{t-w+1..t})) / (sd(r_{t-w+1..t}) sqrt(w)),

the distance of today's log price from its w-bar moving average, in units of the window's own vol.
It uses bars up to t only. D1(x) < 0 above the trend and > 0 below it is mean reversion; the other
way round is momentum.

Coefficients. On quantile bins of x, with increments over k bars (dt = k, non-overlapping),

    M_n(x) = E[(x_{t+k} - x_t)^n | x_t = x],   D_n(x) = M_n(x) / (n! dt),   n = 1..6,

each with its standard error. D1 is the drift and D2 the diffusion of the Fokker-Planck equation

    dp/dt = -d/dx J,   J(x, t) = D1 p - d/dx (D2 p),

and J is the probability current: where mass is flowing. ``flow`` evolves p from today's state
under smooth fits of D1 and D2 and returns p and J over (time, x); ``fixed_points`` reads the trend
levels the drift pulls toward (stable) or pushes away from (unstable).

A random walk drifts back toward x = 0 in this state too, because the moving average catches up with
the price. ``attach_null`` measures that pull on surrogates (the symbol's own returns shuffled in
time), and the flow and fixed points use the excess drift D1 - D1_null: the market's reversion or
momentum, net of the state's own mechanics.

Jumps. Pawula's theorem: if any D_n with n > 2 is nonzero, so are infinitely many, and the expansion
cannot stop at D2. For a diffusion sampled at dt, M4 = 3 M2^2 to leading order, so

    K(x) = mu4 / (3 mu2^2)       (central moments of the increment in bin x)

is 1 where a diffusion describes the data and grows above 1 where jumps contribute (Anvari et al.,
2016, Sci. Rep. 6:35435). ``jump_flag`` marks the bins whose bootstrap lower bound on K exceeds 1,
the bound Bonferroni-corrected across the bins so a pure diffusion is not flagged by chance. Jump
size and rate come from the increment's cumulants: a Gaussian diffusion has none past the second,
and compound-Poisson jumps of variance s^2 at rate lambda add kappa4 = 3 lambda dt s^4 and
kappa6 = 15 lambda dt s^6, so s^2 = kappa6 / (5 kappa4) and lambda = kappa4 / (3 s^4 dt), exactly.

    python BSM_Spectral/bsm_kramers_moyal.py synthetic             # intraday, known answer
    python BSM_Spectral/bsm_kramers_moyal.py daily --symbol MSFT    # a column of a local panel
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PANELS = (os.path.join(ROOT, 'reports', 'rmt_lstm_equities_2026-09-21', 'panel.parquet'),
          os.path.join(ROOT, 'reports', 'rmt_lstm_crypto_2026-09-21', 'panel.parquet'))


# ---------------------------------------------------------------------------
# 1. The state
# ---------------------------------------------------------------------------

def trend_state(close, window=63):
    """Deviation of log price from its trailing w-bar mean, in units of the window's vol times sqrt(w).

    x[t] reads closes up to t only; the first `window` entries are NaN."""
    import pandas as pd
    lp = pd.Series(np.log(np.asarray(close, dtype=float)))
    sd = lp.diff().rolling(window).std()
    x = (lp - lp.rolling(window).mean()) / (sd.where(sd > 0) * math.sqrt(window))
    return x.to_numpy()


def surrogate_close(close, rng):
    """The same returns in a random order: the same distribution of moves, none of their dependence."""
    lp = np.log(np.asarray(close, dtype=float))
    r = rng.permutation(np.diff(lp))
    return np.exp(lp[0] + np.concatenate([[0.0], np.cumsum(r)]))


# ---------------------------------------------------------------------------
# 2. Conditional moments
# ---------------------------------------------------------------------------

@dataclass
class KM:
    """Kramers-Moyal coefficients on bins of the state, increments over `dt` bars."""
    dt: int
    x: np.ndarray        # bin means of the state
    count: np.ndarray    # increments per bin
    M: np.ndarray        # M[b, n-1] = E[dx^n | bin b], n = 1..6
    se: np.ndarray       # standard error of each M
    kappa: np.ndarray    # kappa[b] = (mu2, kappa4, kappa6): central variance and two cumulants
    K: np.ndarray        # mu4 / (3 mu2^2), 1 for a diffusion
    K_lo: np.ndarray     # bootstrap lower bound on K, Bonferroni over bins (one-sided 5% overall)
    K_hi: np.ndarray     # the matching upper bound
    edges: np.ndarray    # bin edges of the state
    kept: np.ndarray     # which bins had enough increments (index into the edges' bins)
    null: np.ndarray | None = None      # D1 of the shuffled-return surrogates, per bin
    null_se: np.ndarray | None = None   # its standard error over surrogates

    def D(self, n):
        return self.M[:, n - 1] / (math.factorial(n) * self.dt)

    def D_se(self, n):
        return self.se[:, n - 1] / (math.factorial(n) * self.dt)

    def excess(self):
        """D1 net of the drift a random walk shows in this state: genuine reversion or momentum."""
        return self.D(1) - self.null

    def excess_se(self):
        return np.hypot(self.D_se(1), self.null_se)

    def significant(self, z=2.0):
        return np.abs(self.excess()) > z * self.excess_se()


def increments(x, dt=1):
    """(state, increment over dt bars) at non-overlapping origins, dropping any pair with a NaN."""
    x = np.asarray(x, dtype=float)
    lv, nx = x[:-dt:dt], x[dt::dt]
    ok = np.isfinite(lv) & np.isfinite(nx)
    return lv[ok], (nx - lv)[ok]


def _cumulants(d):
    c = d - d.mean()
    m2, m3, m4, m6 = (float(np.mean(c ** k)) for k in (2, 3, 4, 6))
    return m2, m4 - 3 * m2 * m2, m6 - 15 * m4 * m2 - 10 * m3 * m3 + 30 * m2 ** 3


def _bin(lv, edges):
    return np.clip(np.searchsorted(edges, lv, side='right') - 1, 0, len(edges) - 2)


def coefficients(x, dt=1, bins=8, min_count=40, n_boot=2000, alpha=0.05, seed=0):
    """D1..D6 with standard errors and the Pawula ratio K, on quantile bins of the state."""
    lv, dx = increments(x, dt)
    edges = np.unique(np.quantile(lv, np.linspace(0, 1, bins + 1)))
    idx = _bin(lv, edges)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        d = dx[m]
        if len(d) < min_count:
            continue
        P = np.vstack([d ** k for k in range(1, 7)])                 # (6, m)
        M = P.mean(1)
        se = P.std(1, ddof=1) / math.sqrt(len(d))
        c = d - d.mean()
        mu2, mu4 = float(np.mean(c ** 2)), float(np.mean(c ** 4))
        db = d[rng.integers(0, len(d), size=(n_boot, len(d)))]
        cb = db - db.mean(1, keepdims=True)
        kb = (cb ** 4).mean(1) / (3 * (cb ** 2).mean(1) ** 2)
        q = alpha / bins                                       # Bonferroni across the bins
        rows.append((b, float(lv[m].mean()), len(d), M, se, _cumulants(d), mu4 / (3 * mu2 * mu2),
                     float(np.quantile(kb, q)), float(np.quantile(kb, 1 - q))))
    if not rows:
        raise ValueError(f'no bin has {min_count} increments at dt = {dt}')
    kept, xs, cnt, M, se, kap, K, lo, hi = zip(*rows, strict=True)
    return KM(dt, np.array(xs), np.array(cnt), np.vstack(M), np.vstack(se), np.array(kap), np.array(K),
              np.array(lo), np.array(hi), edges, np.array(kept))


def attach_null(km, close, window, n=40, seed=1):
    """Give `km` the drift a random walk shows in the trend state: D1 on the same bins, averaged over
    `n` surrogates built from the same returns shuffled in time. The moving average catches up with
    the price, so even a random walk drifts back toward x = 0; only D1 beyond this is the market's."""
    rng = np.random.default_rng(seed)
    draws = np.full((n, len(km.kept)), np.nan)
    for i in range(n):
        lv, dx = increments(trend_state(surrogate_close(close, rng), window), km.dt)
        idx = _bin(lv, km.edges)
        for j, b in enumerate(km.kept):
            m = idx == b
            if m.any():
                draws[i, j] = dx[m].mean() / km.dt
    km.null = np.nanmean(draws, 0)
    km.null_se = np.nanstd(draws, 0, ddof=1) / np.sqrt(np.isfinite(draws).sum(0))
    return km


def across_bars(x, dts=(1, 2, 5), close=None, window=None, log=None, **kw):
    """{dt: KM} over several bar sizes, each with the surrogate drift when `close` is given. A bar
    size with too few increments for any bin is skipped (and said, when `log` is given). For a
    diffusion D2 holds steady and K stays near 1 as dt grows; jumps make K fall toward 1 only as dt
    grows (their excess kurtosis scales like 1/dt)."""
    out = {}
    for dt in dts:
        try:
            km = coefficients(x, dt=dt, **kw)
        except ValueError as e:
            if log:
                log(f'\n  increments over {dt} bar(s): skipped, {e}')
            continue
        out[dt] = attach_null(km, close, window) if close is not None else km
    return out


# ---------------------------------------------------------------------------
# 3. Jumps: where the diffusion description fails
# ---------------------------------------------------------------------------

@dataclass
class JumpFlag:
    x: np.ndarray
    flagged: np.ndarray    # K's lower bound above 1: a diffusion does not describe this bin
    K: np.ndarray
    size: np.ndarray       # jump-size sd where flagged, else NaN
    rate: np.ndarray       # jumps per bar where flagged, else NaN


def jump_flag(km):
    """Pawula check per bin, with jump size and rate from the cumulants where it fails. A bin whose
    sixth cumulant is not positive gets a flag but no size or rate: the sample cannot say."""
    flagged = km.K_lo > 1.0
    k4, k6 = km.kappa[:, 1], km.kappa[:, 2]
    ok = flagged & (k4 > 0) & (k6 > 0)
    s2 = np.where(ok, k6 / (5 * np.where(k4 > 0, k4, 1.0)), np.nan)
    rate = k4 / (3 * s2 * s2 * km.dt)
    return JumpFlag(km.x, flagged, km.K, np.sqrt(s2), rate)


# ---------------------------------------------------------------------------
# 4. Fokker-Planck: where probability mass is flowing
# ---------------------------------------------------------------------------

@dataclass
class Fit:
    d1: np.ndarray     # polynomial coefficients, highest power first (np.polyval)
    d2: np.ndarray
    floor: float       # D2 is held above this
    lo: float          # the data's range of x
    hi: float

    def D1(self, x):
        return np.polyval(self.d1, x)

    def D2(self, x):
        return np.maximum(np.polyval(self.d2, x), self.floor)


def fit(km, d1_deg=3, d2_deg=2):
    """Smooth D1 and D2 over x by least squares weighted by 1/se, as Fokker-Planck needs them smooth.
    With a surrogate null attached, the drift fitted is the excess over it."""
    deg1 = min(d1_deg, len(km.x) - 1)
    deg2 = min(d2_deg, len(km.x) - 1)
    if km.null is not None:
        d1 = np.polyfit(km.x, km.excess(), deg1, w=1.0 / np.maximum(km.excess_se(), 1e-12))
    else:
        d1 = np.polyfit(km.x, km.D(1), deg1, w=1.0 / np.maximum(km.D_se(1), 1e-12))
    d2 = np.polyfit(km.x, km.D(2), deg2, w=1.0 / np.maximum(km.D_se(2), 1e-12))
    return Fit(d1, d2, 0.2 * float(km.D(2).min()), float(km.x.min()), float(km.x.max()))


def fixed_points(f):
    """Zeros of the drift inside the data's range: [(x*, 'stable' | 'unstable')]. Stable means D1
    falls through zero there, so mass is pulled toward x*; unstable, pushed away."""
    out = []
    for r in np.roots(f.d1):
        if abs(r.imag) < 1e-9 and f.lo <= r.real <= f.hi:
            slope = np.polyval(np.polyder(f.d1), r.real)
            out.append((float(r.real), 'stable' if slope < 0 else 'unstable'))
    return sorted(out)


def stationary_density(f, grid):
    """p_s(x) proportional to exp(int D1/D2 dx) / D2: the density the fitted drift and diffusion hold
    still, with zero current everywhere."""
    g = f.D1(grid) / f.D2(grid)
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(grid))])
    p = np.exp(phi - phi.max()) / f.D2(grid)
    return p / np.trapezoid(p, grid)


def current(f, grid, p):
    """J(x) = D1 p - d/dx (D2 p): the probability current of the density p under the fit."""
    return f.D1(grid) * p - np.gradient(f.D2(grid) * p, grid)


@dataclass
class Flow:
    grid: np.ndarray
    times: np.ndarray    # bars ahead
    p: np.ndarray        # p[t, x]
    J: np.ndarray        # J[t, x], the current; positive carries mass toward larger x
    mean: np.ndarray     # E[x] at each time


def flow(f, x0, horizon=20, n=241, snapshots=41, pad=0.25):
    """Evolve the Fokker-Planck equation from today's state x0 for `horizon` bars.

    Finite volumes with zero flux at the edges, so mass is conserved. Today's density is a Gaussian
    at x0 one bar wide (variance 2 D2(x0)). The grid spans the data's range of x plus `pad` of it each
    side; the fits are not extrapolated further."""
    span = f.hi - f.lo
    grid = np.linspace(min(f.lo, x0) - pad * span, max(f.hi, x0) + pad * span, n)
    h = grid[1] - grid[0]
    faces = 0.5 * (grid[1:] + grid[:-1])
    a = f.D1(faces)
    D2c = f.D2(grid)
    peclet = float(np.max(np.abs(a)) * h / np.min(D2c))
    if peclet > 2:
        raise ValueError(f'grid too coarse for this drift (cell Peclet {peclet:.1f} > 2): raise n')
    step = 0.4 * min(h * h / float(D2c.max()), h / max(float(np.abs(a).max()), 1e-12))
    steps = math.ceil(horizon / step)
    step = horizon / steps
    p = np.exp(-0.5 * (grid - x0) ** 2 / (2 * f.D2(np.array([x0]))[0]))
    p /= p.sum() * h
    keep = set(np.round(np.linspace(0, steps, snapshots)).astype(int))
    P, Js, T = [], [], []
    for s in range(steps + 1):
        Jf = a * 0.5 * (p[1:] + p[:-1]) - (D2c[1:] * p[1:] - D2c[:-1] * p[:-1]) / h
        if s in keep:
            P.append(p.copy())
            Js.append(np.interp(grid, faces, Jf, left=0.0, right=0.0))
            T.append(s * step)
        if s == steps:
            break
        div = np.diff(np.concatenate([[0.0], Jf, [0.0]])) / h
        p = p - step * div
    P = np.array(P)
    return Flow(grid, np.array(T), P, np.array(Js), (P * grid).sum(1) * h)


# ---------------------------------------------------------------------------
# 5. Runs
# ---------------------------------------------------------------------------

def report(close, window, dts=(1, 2, 5), bins=8, horizon=20, log=print):
    """Coefficient, jump and flow tables for one close series in the trend state. Returns {dt: KM}.

    The drift columns are D1 as measured, the surrogate random walk's D1 (null), and the excess with a
    star where it is more than two standard errors from zero. Fixed points and the flow use the excess."""
    x = trend_state(close, window)
    kms = across_bars(x, dts, close=close, window=window, log=log, bins=bins)
    if not kms:
        log('  no bar size had enough increments')
        return kms
    for dt, km in kms.items():
        jf = jump_flag(km)
        sig = km.significant()
        log(f'\n  increments over {dt} bar(s)')
        log('      x      n      D1       null    excess        D2         D3         D4      K  [bounds]     jumps')
        for b in range(len(km.x)):
            j = ((f'sd {jf.size[b]:.3f}, {jf.rate[b]:.3f}/bar' if np.isfinite(jf.size[b]) else 'yes')
                 if jf.flagged[b] else '-')
            log(f'  {km.x[b]:+6.2f} {km.count[b]:5d}  {km.D(1)[b]:+.4f}  {km.null[b]:+.4f}  '
                f'{km.excess()[b]:+.4f}{"*" if sig[b] else " "}  {km.D(2)[b]:.3e}  {km.D(3)[b]:+.2e}  '
                f'{km.D(4)[b]:.2e}  {km.K[b]:5.2f} [{km.K_lo[b]:.2f}, {km.K_hi[b]:.2f}]  {j}')
        _, dx = increments(x, dt)
        _, k4, k6 = _cumulants(dx)
        if jf.flagged.any() and k4 > 0 and k6 > 0:
            s2 = k6 / (5 * k4)
            log(f'  pooled over bins: jump sd {math.sqrt(s2):.3f}, {k4 / (3 * s2 * s2 * dt):.3f}/bar '
                f'(per-bin sizes and rates rest on few jumps each; read them as noisy)')
    km = kms[min(kms)]
    f = fit(km)
    x0 = float(x[np.isfinite(x)][-1])
    fl = flow(f, x0, horizon=horizon)
    J0 = float(np.interp(x0, fl.grid, fl.J[len(fl.J) // 4]))
    if km.significant().any():
        fps = ', '.join(f'{v:+.2f} {kind}' for v, kind in fixed_points(f)) or 'none in range'
        log(f'\n  excess-drift fixed points ({km.dt}-bar): {fps}')
    else:
        log(f'\n  excess drift ({km.dt}-bar) is within two standard errors of zero in every bin: '
            'no reversion or momentum beyond a random walk\'s')
    log(f'  today x = {x0:+.2f}; under the excess drift, expected x in {horizon} bars {fl.mean[-1]:+.2f}; '
        f'current at today\'s state a quarter way in {J0:+.5f} '
        f'({"toward larger x" if J0 > 0 else "toward smaller x"})')
    return kms


def synthetic_bars(kind, days=40, bar_seconds=60, seed=0):
    """Closes of 1-minute bars from ``bsm_microstructure.simulate``: 'diffusion' or 'jump' (compound
    Poisson jumps carrying as much variance as the diffusion). No overnight move."""
    import bsm_microstructure as ms
    sim = ms.simulate(kind=kind, days=days, seed=seed, book=False)
    return sim['efficient'][::bar_seconds]


def load_close(symbol, panels=PANELS):
    import pandas as pd
    for path in panels:
        if os.path.exists(path):
            d = pd.read_parquet(path)
            if ('close', symbol) in d.columns:
                return d[('close', symbol)].dropna().to_numpy(dtype=float), path
    raise SystemExit(f'{symbol}: not in the local panels ({", ".join(panels)})')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('synthetic', help='intraday 1-minute bars with and without jumps')
    s.add_argument('--days', type=int, default=40)
    s.add_argument('--window', type=int, default=60)
    d = sub.add_parser('daily', help='daily closes from the local panels')
    d.add_argument('--symbol', default='MSFT')
    d.add_argument('--window', type=int, default=63)
    args = ap.parse_args(argv)
    if args.cmd == 'synthetic':
        for kind in ('diffusion', 'jump'):
            print(f'\n== synthetic {kind}, 1-minute bars, {args.days} sessions, trend window {args.window}')
            report(synthetic_bars(kind, args.days), args.window, dts=(1, 5, 15), horizon=30)
    else:
        close, path = load_close(args.symbol)
        print(f'== {args.symbol} daily, {len(close)} closes from {os.path.relpath(path, ROOT)}, '
              f'trend window {args.window}')
        report(close, args.window, dts=(1, 2, 5), bins=6)


if __name__ == '__main__':
    main()
