#!/usr/bin/env python3
"""tail_surfaces.py -- volatility and tail surfaces of the spectral VaR engine, one portrait post each.

Research only: renders figures, imports nothing on the order path. Same post style as
``greek_surfaces.py`` (its ``post`` draws every figure). Three surfaces, each from the repo's own code:

  news_impact   GJR-GARCH(1,1) one-step variance, sigma2' = omega + (alpha + gamma 1{e<0}) e^2 + beta sigma2,
                as next-day vol over today's shock x today's vol (``bsm_event.GJRParams``, the engine's
                stylised S&P-like parameters from ``synthetic_market``). The leverage term gamma tilts it.
  gpd_tail      the loss quantile of ``bsm_event.SemiParamGPD`` (empirical body, generalised Pareto tails
                beyond the 10% quantiles, restandardised to unit variance) over confidence level x tail
                index xi = 1/k, on GJR residuals fitted to the engine's synthetic market. Restandardising
                squeezes the body as xi grows, so moderate quantiles fall while extreme ones rise: why the
                Hill estimate (the dot) breaches too often at 95% (BSM_Spectral/RECONSTRUCTION.md).
  mp_density    the Marchenko-Pastur density of noise eigenvalues (``analysis.rmt.marchenko_pastur_pdf``)
                over eigenvalue x aspect ratio q = N/T. Eigenvalues past the upper edge carry signal.

    python BSM_Spectral/tail_surfaces.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import date

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsm_event as be
from greek_surfaces import contact_sheet, post

from trading_live_claude.analysis.rmt import marchenko_pastur_bounds, marchenko_pastur_pdf

FOOTER = 'FRM-Claude  \u00b7  BSM_Spectral / volatility and tails'
DAYS = 252
GJR = be.GJRParams(omega=2e-6, alpha=0.02, gamma=0.12, beta=0.89)   # bsm_event.synthetic_market's


def news_impact(path, n=80):
    shocks = np.linspace(-0.06, 0.06, n)                 # today's return shock e
    vols = np.linspace(0.10, 0.60, n)                    # today's annualised vol
    E, V = np.meshgrid(shocks, vols)
    s2 = V ** 2 / DAYS
    nxt = GJR.omega + (GJR.alpha + GJR.gamma * (E < 0)) * E * E + GJR.beta * s2
    level = 100.0 * np.sqrt(DAYS * nxt)                  # next-day annualised vol, %
    Z = level - 100.0 * V                                # its change from today, percentage points
    i, j = int(np.argmin(abs(vols - 0.15))), int(np.argmin(abs(shocks + 0.03)))
    up = 100.0 * math.sqrt(DAYS * (GJR.omega + GJR.alpha * 9e-4 + GJR.beta * 0.15 ** 2 / DAYS))
    post(Z, 100.0 * shocks, 100.0 * vols, title='News impact',
         gloss='how today\'s shock moves tomorrow\'s vol: falls lift it far more than rises',
         formula=r'$\sigma^2_{t+1} = \omega + (\alpha + \gamma\,\mathbf{1}_{\varepsilon_t<0})\,'
                 r'\varepsilon_t^2 + \beta\,\sigma^2_t$',
         mark=(i, j), path=path, footer=FOOTER, clip=False, view=(24, -62),
         axes_line='Today\'s shock \u22126% to +6%  \u00d7  today\'s vol 10\u201360%  \u2192  change in vol, points a year',
         terms_line=(f'GJR-GARCH(1,1): \u03c9 {GJR.omega:.0e}, \u03b1 {GJR.alpha}, \u03b3 {GJR.gamma}, '
                     f'\u03b2 {GJR.beta}, persistence {GJR.persistence:.2f}.  \u25cf a \u22123% day at 15% vol '
                     f'\u2192 {level[i, j]:.1f}% (a +3% day \u2192 {up:.1f}%)'))


def gpd_tail(path, n=60):
    _, S, _ = be.synthetic_market(n=3000, seed=7)
    _, _, z = be.fit_gjr(np.diff(np.log(S)))             # standardised GJR residuals, as the gate uses
    hill = be.SemiParamGPD(z, tail_frac=0.10).xi_lo
    xis = np.linspace(0.0, 0.45, n)                      # 0.45 is the engine's xi_max
    depth = np.linspace(math.log10(20), 3.0, n)          # -log10(1 - level): 1 in 20 to 1 in 1000 days
    levels = 1.0 - 10.0 ** -depth
    Z = np.empty((n, n))
    for i, xi in enumerate(xis):
        law = be.SemiParamGPD(z, tail_frac=0.10, k=1e12 if xi == 0 else 1.0 / xi)
        Z[i] = -law.ppf(1.0 - levels)                    # loss quantile in standard deviations
    absolute = Z.copy()
    Z = 100.0 * (Z / Z[0] - 1.0)                         # % change from a thin tail (xi = 0)
    i, j = int(np.argmin(abs(xis - hill))), int(np.argmin(abs(levels - 0.99)))
    k10 = -be.SemiParamGPD(z, tail_frac=0.10, k=10).ppf(np.array([0.01]))[0]
    post(Z, depth, xis, title='Tail index',
         gloss='a fatter tail shrinks the near quantiles and stretches the far ones',
         formula=r'$L_\alpha = \dfrac{\frac{\beta}{\xi}\left[(\alpha/p)^{-\xi} - 1\right] - u + m}{s},'
                 r'\quad \xi = 1/k$',
         mark=(i, j), path=path, footer=FOOTER, clip=False, view=(24, -128),
         axes_line='Confidence 95% (1 in 20 days) to 99.9% (1 in 1000)  \u00d7  tail index \u03be 0\u20130.45  '
                   '\u2192  change in loss vs \u03be = 0, %',
         terms_line=(f'GPD beyond the 10% quantile, restandardised.  \u25cf Hill '
                     f'\u03be = {hill:.2f} at 99%: {absolute[i, j]:.2f} sd; k = 10 (\u03be = 0.10): {k10:.2f} sd'))


def mp_density(path, n=140):
    lam = np.linspace(0.0, 3.2, 3 * n)                       # eigenvalue of a correlation matrix
    qs = np.linspace(0.10, 0.6, n)                       # aspect ratio N / T
    Z = np.vstack([marchenko_pastur_pdf(lam, q) for q in qs])
    q0 = 100 / 504                                       # 100 names over two years of days
    lo, hi = marchenko_pastur_bounds(q0)
    i, j = int(np.argmin(abs(qs - q0))), int(np.argmax(np.where(lam <= hi, lam, -1)))
    post(Z, lam, qs, title='Marchenko\u2013Pastur',
         gloss='where pure-noise eigenvalues fall: anything past the edge is structure',
         formula=r'$\rho(\lambda) = \dfrac{\sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)}}{2\pi\,q\,\lambda},'
                 r'\quad \lambda_\pm = (1 \pm \sqrt{q})^2$',
         mark=(i, j), path=path, footer=FOOTER, clip=False, view=(26, -60),
         axes_line='Eigenvalue \u03bb 0\u20133.2  \u00d7  aspect ratio q = N/T 0.1\u20130.6  \u2192  density',
         terms_line=(f'Unit-variance noise (analysis/rmt.py).  \u25cf 100 names over 504 days, q = {q0:.2f}: '
                     f'noise band [{lo:.2f}, {hi:.2f}], the dot at the upper edge'))


SURFACES = {'news_impact': news_impact, 'gpd_tail': gpd_tail, 'mp_density': mp_density}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(root, 'reports', f'tail_surfaces_{date.today().isoformat()}')
    os.makedirs(out, exist_ok=True)
    paths = []
    for k, (name, draw) in enumerate(SURFACES.items(), start=1):
        path = os.path.join(out, f'{k:02d}_{name}.png')
        draw(path)
        paths.append(path)
        print('wrote', path)
    contact_sheet(paths, os.path.join(out, 'all_three.png'), cols=3)
    print('wrote', os.path.join(out, 'all_three.png'))


if __name__ == '__main__':
    main()
