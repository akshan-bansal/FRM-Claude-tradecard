#!/usr/bin/env python3
"""filtered_greek_surfaces.py -- the twelve greeks of a call priced under the spectral gate's own filter.

Research only: renders figures, imports nothing on the order path, and leaves ``bsm_event.py`` untouched.

``greek_surfaces.py`` draws the textbook greeks: Black-Scholes-Merton, one flat vol for the life of the
option. Here the same European call is priced under the underlying-risk filter the spectral VaR gate
imposes (``risk/spectral_var.py``), fitted to the engine's synthetic market:

  news    GJR-GARCH(1,1) (``bsm_event.fit_gjr``): tomorrow's variance rises with today's squared shock,
          more after a fall (gamma), and reverts to its long-run level at rate alpha + gamma/2 + beta;
  tail    the shocks are drawn from ``bsm_event.SemiParamGPD`` on that fit's residuals: empirical body,
          generalised Pareto tails beyond the 10% quantiles (Hill index), unit variance, as the gate uses;
  filter  the state is (S, sigma_t): spot and the filter's conditional vol for the next day, annualised.
          Today's sigma_t defaults to the filter's own latest value on that market (16.0%).

Price: e^{-r tau} E[(S X - K)^+], X the gross return over tau = h trading days from running the GJR
recursion through h GPD shocks (as ``bsm_event.gjr_paths``). X is rescaled so that E[X] = e^{(r-q) tau}
(an empirical martingale correction: the price is risk-neutral in its mean, the shape is the filter's).
Each path's payoff is smoothed by a lognormal kernel of Silverman width (wider for volga and ultima,
whose estimates are noisier), with the paths shrunk so the smoothed law keeps each sample's variance.
That makes the spot greeks exact derivatives of a smooth estimator: delta, gamma and speed are analytic
in S. Vol greeks are central
differences in sigma_t, on the same draws (common random numbers). Time greeks are the slope of a cubic
in sqrt(tau) fitted to the price over a window of trading days (a quarter of the horizon each side) on
those draws: a one-day difference would be dominated by the extra day's fresh shock.

Vega and its relatives are sensitivities to today's conditional vol, not to an implied vol held for the
option's life: the filter forgets today's vol at its persistence rate, so they flatten with maturity
where Black-Scholes keeps rising. Time greeks are per year (d/dt = -d/dtau, 252 trading days a year).

    python BSM_Spectral/filtered_greek_surfaces.py
    python BSM_Spectral/filtered_greek_surfaces.py --vol 0.12 --paths 100000
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import date

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsm_event as be
import bsm_spacetime as st
from greek_surfaces import GREEKS, contact_sheet, contract, post

DAYS = 252
FOOTER = 'FRM-Claude  \u00b7  BSM_Spectral / greeks under the GJR\u2013GPD filter'
DV = 0.01                                    # step in annualised conditional vol
V_STEPS = (-2, -1, 0, 1, 2)

# Where the filter changes what a greek means: the vol axis is today's conditional vol.
GLOSS = {
    'vega': 'price change per unit of today\'s filtered vol, which the filter forgets with maturity',
    'vanna': 'how delta moves when today\'s filtered vol moves',
    'volga': 'convexity in today\'s filtered vol',
    'zomma': 'how gamma changes as today\'s filtered vol changes',
    'ultima': 'third-order sensitivity to today\'s filtered vol',
    'veta': 'how vega to today\'s filtered vol drifts as time passes',
}


def fit_filter(n=3000, seed=7, tail_frac=0.10):
    """The gate's filter on the engine's synthetic market: GJR params, the GPD shock law, and the filter's
    latest conditional vol (its forecast for the day after the last close, annualised)."""
    _, S, _ = be.synthetic_market(n=n, seed=seed)
    p, s2, z = be.fit_gjr(np.diff(np.log(S)))
    return p, be.SemiParamGPD(z, tail_frac=tail_frac), math.sqrt(DAYS * float(s2[-1]))


def walk(p, sigma2_next, z):
    """Yield (day, cumulative log return per path) through the GJR recursion, as ``bsm_event.gjr_paths``."""
    s = np.full(len(z), float(sigma2_next))
    R = np.zeros(len(z))
    for t in range(z.shape[1]):
        e = np.sqrt(s) * z[:, t]
        R = R + p.mu + e
        s = p.omega + (p.alpha + p.gamma * (e < 0)) * e * e + p.beta * s
        yield t + 1, R


def kernel(logx, order=0):
    """Width of the lognormal smoothing kernel for a greek of `order` in vol: Silverman's,
    n^(-1/(2 order + 5)). A derivative of a smoothed estimate needs a wider kernel for the same noise,
    so the vol greeks of order 2 and 3 get their own."""
    sd = float(np.std(logx))
    iqr = float(np.subtract(*np.percentile(logx, [75, 25]))) / 1.349
    return 0.9 * min(sd, iqr) * len(logx) ** (-1.0 / (2 * order + 5))


def spot_greeks(R, h, spots, strike, rate, dividend, bw, speed=False):
    """(price, delta, gamma[, speed]) over `spots` from one horizon's paths, smoothed by a kernel of width
    `bw`. The log returns are first pulled toward their mean by sqrt(1 - bw^2 / variance), so paths plus
    kernel keep these paths' own variance: the kernel smooths the shape without adding vol, and since the
    pull is computed per path set, the vol greeks see the variance the filter gives at each vol."""
    tau = h / DAYS
    m = R.mean()
    shrink = math.sqrt(max(1.0 - bw * bw / float(np.var(R)), 0.25))
    X = np.exp(m + shrink * (R - m))
    X *= math.exp((rate - dividend) * tau) / X.mean()
    disc = math.exp(-rate * tau)
    S = spots[:, None]
    d1 = (np.log(S * X[None, :] / strike) + 0.5 * bw * bw) / bw
    phi = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    N1 = ndtr(d1)
    price = disc * (S * X * N1 - strike * ndtr(d1 - bw)).mean(1)
    delta = disc * (X * N1).mean(1)
    g = X * phi / (S * bw)
    out = [price, delta, disc * g.mean(1)]
    if speed:
        out.append(disc * (-g / S * (1.0 + d1 / bw)).mean(1))
    return out


def _window(h):
    return max(3, round(0.25 * h))


def _time_slope(series, h):
    """d/dtau at day h of a per-day series {day: array[spot]}: a cubic in sqrt(day) fitted over the
    days within the window, then differentiated. A one-day difference would compare paths that differ
    by a whole fresh shock; the fit averages that noise away."""
    w = _window(h)
    ds = np.arange(h - w, h + w + 1)
    x = np.sqrt(ds) - math.sqrt(h)
    A = np.vander(x, 4, increasing=True)
    Y = np.vstack([series[d] for d in ds])
    coef = np.linalg.lstsq(A, Y, rcond=None)[0]
    return coef[1] / (2.0 * math.sqrt(h)) * DAYS          # dP/dsqrt(d) * dsqrt(d)/dd * days a year


def grid(p, law, vol, spots, days, strike, rate, dividend, n_paths, seed):
    """{greek: array[day, spot]} for the call under the filter, at today's conditional vol `vol`."""
    days = [int(d) for d in days]
    lo = min(d - _window(d) for d in days)
    H = max(d + _window(d) for d in days)
    rng = np.random.default_rng(seed)
    u = rng.random((n_paths // 2, H))
    u = np.clip(np.vstack([u, 1.0 - u]), 1e-12, 1 - 1e-12)    # antithetic in the uniforms
    z = np.asarray(law.ppf(u.ravel()), dtype=float).reshape(u.shape)
    targets = set(days)
    kern = {}               # day -> {order: width}, from the central vol's paths
    hi = {2: {k: {} for k in (-1, 0, 1)}, 3: {k: {} for k in V_STEPS}}   # prices for volga, ultima
    # f[k][day] = (price, delta, gamma[, speed]) at vol step k; steps +-2 only on target days
    f = {k: {} for k in V_STEPS}
    for k in (0, -1, 1, -2, 2):
        for d, R in walk(p, (vol + k * DV) ** 2 / DAYS, z):
            if d < lo or (abs(k) == 2 and d not in targets):
                continue
            if k == 0:
                kern[d] = {o: kernel(R, o) for o in ((0, 2, 3) if d in targets else (0,))}
            f[k][d] = spot_greeks(R, d, spots, strike, rate, dividend, kern[d][0], speed=(k == 0 and d in targets))
            if d in targets:
                for o in (2, 3):
                    if k in hi[o]:
                        hi[o][k][d] = spot_greeks(R, d, spots, strike, rate, dividend, kern[d][o])[0]

    def series(k, m):
        return {d: v[m] for d, v in f[k].items()}

    def vega_series():
        return {d: (f[1][d][0] - f[-1][d][0]) / (2 * DV) for d in f[1]}

    out = {k: np.empty((len(days), len(spots))) for k in GREEKS}
    vs = vega_series()
    for i, h in enumerate(days):
        c = {k: f[k][h] for k in V_STEPS}
        out['delta'][i], out['gamma'][i], out['speed'][i] = c[0][1], c[0][2], c[0][3]
        out['vega'][i] = vs[h]
        out['vanna'][i] = (c[1][1] - c[-1][1]) / (2 * DV)
        out['zomma'][i] = (c[1][2] - c[-1][2]) / (2 * DV)
        v2 = {k: hi[2][k][h] for k in hi[2]}
        v3 = {k: hi[3][k][h] for k in hi[3]}
        out['volga'][i] = (v2[1] - 2 * v2[0] + v2[-1]) / DV ** 2
        out['ultima'][i] = (v3[2] - 2 * v3[1] + 2 * v3[-1] - v3[-2]) / (2 * DV ** 3)
        out['theta'][i] = -_time_slope(series(0, 0), h)
        out['charm'][i] = -_time_slope(series(0, 1), h)
        out['color'][i] = -_time_slope(series(0, 2), h)
        out['veta'][i] = -_time_slope(vs, h)
    return out


def render(name, Z, spots, days, *, p, law, vol, strike, rate, dividend, mark, path):
    title, gloss, formula = GREEKS[name]
    gloss = GLOSS.get(name, gloss)
    formula = formula.replace(r'\sigma', r'\sigma_t')
    months = days / DAYS * 12.0
    j = int(np.argmin(abs(spots - mark[0])))
    i = int(np.argmin(abs(days - mark[1])))
    bsm = st.greeks(contract(strike, rate, dividend), float(spots[j]), vol, days[i] / DAYS)[name]
    post(Z, spots, months, title=title, gloss=gloss, formula=formula, mark=(i, j), path=path,
         footer=FOOTER,
         axes_line=(f'Spot {spots[0]:.0f}\u2013{spots[-1]:.0f}  \u00d7  time to expiry '
                    f'{months[0]:.0f}\u2013{months[-1]:.0f} months  \u00b7  call, strike {strike:.0f}, '
                    f'today\'s vol {vol:.1%}'),
         terms_line=(f'GJR \u03b1 {p.alpha:.3f} \u03b3 {p.gamma:.3f} \u03b2 {p.beta:.3f} (long run '
                     f'{math.sqrt(DAYS * p.longrun):.1%}), GPD \u03be {law.xi_lo:.2f}/{law.xi_hi:.2f}.  '
                     f'\u25cf spot {spots[j]:.0f}, {months[i]:.0f}m: {Z[i, j]:+.4g} (BSM {bsm:+.4g})'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--strike', type=float, default=100.0)
    ap.add_argument('--vol', type=float, default=None,
                    help="today's conditional vol, annualised (default: the filter's latest)")
    ap.add_argument('--rate', type=float, default=0.04)
    ap.add_argument('--dividend', type=float, default=0.015)
    ap.add_argument('--n', type=int, default=57, help='spot grid points')
    ap.add_argument('--paths', type=int, default=60000)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)

    p, law, latest = fit_filter()
    vol = latest if args.vol is None else args.vol
    spots = np.linspace(0.6 * args.strike, 1.4 * args.strike, args.n)
    days = np.unique(np.round(np.linspace(DAYS / 12, DAYS, 48)).astype(int))   # one month to one year
    Z = grid(p, law, vol, spots, days, args.strike, args.rate, args.dividend, args.paths, args.seed)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(root, 'reports', f'greek_surfaces_{date.today().isoformat()}_filtered')
    os.makedirs(out, exist_ok=True)
    paths = []
    for k, name in enumerate(GREEKS, start=1):
        path = os.path.join(out, f'{k:02d}_{name}.png')
        render(name, Z[name], spots, days, p=p, law=law, vol=vol, strike=args.strike, rate=args.rate,
               dividend=args.dividend, mark=(args.strike, DAYS // 4), path=path)
        paths.append(path)
        print('wrote', path)
    contact_sheet(paths, os.path.join(out, 'all_twelve.png'))
    print('wrote', os.path.join(out, 'all_twelve.png'))


if __name__ == '__main__':
    main()
