#!/usr/bin/env python3
"""bansal_spectre.py -- the whole BSM_Spectral engine in one surface, as a poster.

Research only: renders a figure, imports nothing on the order path, and leaves ``bsm_event.py`` untouched.

One position, the contract the spectral VaR paper is built around: a binary digital paying 1 if the index
ends above 100 in three months (``bsm_event.BSMDigital``, skew -0.3). Over spot x VaR horizon, every point
runs the engine end to end:

  filter    GJR-GARCH(1,1) fitted to the engine's market (``fit_gjr``): today's conditional vol is the
            filter's latest, and the spot shock over h days has the filter's own h-day variance
            (``horizon_variance``: news lifts it, persistence decays it). Vol shocks: 1 point a day,
            correlation -0.7 with spot (``bsm_spectral.anisotropy_by_horizon``'s defaults).
  tail      spot shocks are drawn from the gate's semi-parametric GPD law of the GJR residuals;
            vol shocks are normal.
  jet       the P&L as a fourth-order jet in the whitened shocks (``pnl_jet``).
  spectrum  principal curvatures and directions of the whitened Hessian, and the Gaussian energy of
            each Taylor order (``risk_vector``, ``energy_by_order``).
  gate      the repriced series-trust gate: Taylor-4 where it is within 5% of exact repricing on the
            99% circle, exact repricing elsewhere.
  VaR       the 99% quantile of the loss over the tail draws (``spectral_var``).

Encodings: height is the 99% spectral VaR (per 1 of payout); colour is the share of risk energy in
orders 3 and 4, where a delta-gamma picture stops describing the position; floor fibres are the
principal risk direction in the (spot shock, vol shock) plane, length proportional to its fractional
anisotropy (the diffusion-imaging "fibre" of ``bsm_spectral``); the white line is the gate's seam, where it
stops trusting the Taylor series and reprices. The seam is a step: the gate checks Taylor-4 on the
Gaussian 99% circle, but the VaR uses the GPD draws, under which Taylor-4 can understate the exact VaR
inside the region the gate trusts. The poster states by how much.

Energy is taken under Gaussian moments, as the engine defines it: under the fitted tail (xi near 0.37)
moments above order 1/xi do not exist, and order-4 energy needs the eighth. The tail enters the height.

    python BSM_Spectral/bansal_spectre.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import date

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, PowerNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsm_event as be
import bsm_spectral as bs
from filtered_greek_surfaces import fit_filter
from greek_surfaces import BG, CMAP, INK, MUTED

DAYS = 252
SD_VOL_DAILY, CORR = 0.01, -0.7


def contract():
    return be.BSMDigital(strike=100.0, expiry=0.25)


def draws(law, n=20000, seed=0):
    """Whitened shocks: spot from the gate's GPD law, vol normal."""
    rng = np.random.default_rng(seed)
    return np.column_stack([np.asarray(law.ppf(rng.random(n)), dtype=float), rng.standard_normal(n)])


def point(model, p, v0, z, S, h):
    """One run of the engine at spot S and horizon h days: (VaR99 as the engine computes it, VaR99 by
    exact repricing, energy share of orders 3-4, principal direction in degrees, fractional
    anisotropy, Taylor trusted)."""
    hv = be.horizon_variance(v0 * v0 / DAYS, p, h)
    Sigma = bs.shock_cov(S * math.sqrt(hv), SD_VOL_DAILY * math.sqrt(h), CORR)
    rv = be.risk_vector(model, (S, v0), Sigma, h / DAYS)
    var, _ = be.spectral_var(model, (S, v0), Sigma, z, (0.99,), h / DAYS, rv=rv)
    exact = float(np.quantile(-be.exact_pnl(model, (S, v0), rv.L, z, h / DAYS), 0.99))
    e = rv.energy
    return (var[0.99], exact, float((e[2] + e[3]) / e.sum()), bs.principal_direction(rv),
            bs.fractional_anisotropy(rv.curvatures), rv.action == 'taylor4')


def grid(spots, horizons, model, p, v0, z):
    shape = (len(horizons), len(spots))
    out = {k: np.empty(shape) for k in ('var', 'exact', 'share', 'dir', 'fa', 'trusted')}
    for i, h in enumerate(horizons):
        for j, S in enumerate(spots):
            for k, val in zip(out, point(model, p, v0, z, float(S), int(h)), strict=True):
                out[k][i, j] = val
    return out


STAGES = (
    ('Filter', r'$\sigma^2_{t+1}=\omega+(\alpha+\gamma_{-})\varepsilon^2_t+\beta\sigma^2_t$'),
    ('Tail', r'$z\sim$ GPD beyond 10%,  $\xi = 1/k$'),
    ('Jet', r'$\Pi(z)=\sum_{k=1}^{4} t_k(z)$'),
    ('Spectrum', r'$L^{\top}\!HL = Q\Lambda Q^{\top}$,  $E_k=\mathbb{E}[t_k^2]$'),
    ('Gate', r'$|\Pi_4 - \Pi| \leq 5\%$ on the 99% circle'),
    ('VaR', r'$\mathrm{VaR}_{99} = q_{0.99}(-\Pi)$'),
)


def poster(F, spots, horizons, *, p, law, v0, path, dpi=150):
    X, Y = np.meshgrid(spots, horizons)
    Z = F['var']
    span = float(Z.max() - Z.min()) or 1.0
    cnorm = PowerNorm(0.4, 0.0, max(float(F['share'].max()), 1e-9))   # most of the grid is below 10%
    rgb = CMAP(cnorm(F['share']))[..., :3]

    fig = plt.figure(figsize=(14.4, 18.0), dpi=dpi, facecolor=BG)
    fig.text(0.5, 0.972, 'bansal_spectre', ha='center', va='top', color=INK, fontsize=54, fontweight='bold')
    fig.text(0.5, 0.925, 'the whole BSM_Spectral engine in one surface: filter, tail, jet, spectrum, gate, VaR',
             ha='center', va='top', color=INK, fontsize=18, alpha=0.9)
    fig.text(0.5, 0.902, 'a 3-month binary digital paying 1 above 100  \u00b7  99% spectral VaR over spot '
             '\u00d7 horizon', ha='center', va='top', color=MUTED, fontsize=14)

    ax = fig.add_axes([-0.07, 0.27, 1.02, 0.66], projection='3d', facecolor=BG)
    ax.set_axis_off()
    ax.computed_zorder = False          # draw by zorder: floor, fibres, surface, seam, marker
    ax.view_init(elev=30, azim=-62)
    ax.set_box_aspect((1.3, 1.0, 0.75), zoom=1.22)

    # The floor: a dark plane well below the surface, carrying the fibres.
    floor = Z.min() - 0.55 * span
    ax.plot_surface(X, Y, np.full(Z.shape, floor), color='#11131a', linewidth=0, antialiased=False, shade=False,
                    zorder=1)
    dx, dy = (spots[-1] - spots[0]) / 15, (horizons[-1] - horizons[0]) / 9
    for i in range(1, len(horizons), max(1, len(horizons) // 8)):
        for j in range(2, len(spots), max(1, len(spots) // 14)):
            th = math.radians(F['dir'][i, j])
            r = 0.45 * F['fa'][i, j]
            ex, ey = r * dx * math.cos(th), r * dy * math.sin(th)
            ax.plot([spots[j] - ex, spots[j] + ex], [horizons[i] - ey, horizons[i] + ey], [floor, floor],
                    color='white', lw=1.8, alpha=0.9, solid_capstyle='round', zorder=2)

    ls = LightSource(azdeg=315, altdeg=38)
    face = ls.shade_rgb(rgb, Z, blend_mode='soft', vert_exag=0.6 * len(spots) / span)
    ax.plot_surface(X, Y, Z, facecolors=face, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False,
                    zorder=3)

    # The gate's seam: first horizon, per spot, at which the Taylor series is repriced.
    bx, by, bz = [], [], []
    for j in range(len(spots)):
        untrusted = np.where(F['trusted'][:, j] < 0.5)[0]
        if len(untrusted) and untrusted[0] > 0:
            i = untrusted[0]
            bx.append(spots[j])
            by.append(0.5 * (horizons[i] + horizons[i - 1]))
            bz.append(max(Z[i, j], Z[i - 1, j]) + 0.02 * span)
    if bx:
        ax.plot(bx, by, bz, color='white', lw=2.4, alpha=0.95, zorder=4)

    j0, i0 = int(np.argmin(abs(spots - 100.0))), 0
    ax.scatter([spots[j0]], [horizons[i0]], [Z[i0, j0] + 0.03 * span], s=120, color='white',
               edgecolors='none', depthshade=False, zorder=10)
    ax.set_zlim(floor - 0.05 * span, Z.max() + 0.05 * span)

    cax = fig.add_axes([0.915, 0.48, 0.012, 0.26])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=cnorm, cmap=CMAP), cax=cax)
    cb.set_ticks([0, 0.01, 0.05, 0.2, 0.5, 1.0])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=10, length=0)
    cb.set_label('energy share, orders 3\u20134', color=MUTED, fontsize=11)

    fig.text(0.5, 0.268, (f'Spot {spots[0]:.0f}\u2013{spots[-1]:.0f}  \u00d7  VaR horizon {horizons[0]}\u2013'
                          f'{horizons[-1]} days  \u2192  height: 99% loss per 1 of payout'),
             ha='center', color=MUTED, fontsize=13)
    fig.text(0.5, 0.248, ('colour: share of risk energy beyond delta-gamma  \u00b7  floor fibres: principal '
                          'risk direction (0\u00b0 spot, 90\u00b0 vol), length \u221d anisotropy  \u00b7  '
                          'white line: the gate\'s seam, Taylor-4 to exact'), ha='center', color=MUTED, fontsize=11)

    # The pipeline strip.
    n = len(STAGES)
    w = 0.94 / n
    for k, (name, formula) in enumerate(STAGES):
        x = 0.03 + k * w + w / 2
        fig.text(x, 0.205, name, ha='center', color=INK, fontsize=17, fontweight='bold')
        fig.text(x, 0.178, formula, ha='center', color=INK, fontsize=10.5)
        if k < n - 1:
            fig.text(0.03 + (k + 1) * w, 0.21, '\u2192', ha='center', color=MUTED, fontsize=20)

    j1 = int(np.argmin(abs(spots - 100.0)))
    i5 = int(np.argmin(abs(horizons - 5)))
    gap = np.where(F['trusted'] > 0.5, Z / F['exact'] - 1.0, 0.0)
    wi, wj = np.unravel_index(int(np.argmin(gap)), gap.shape)
    worst = float(gap[wi, wj])
    lines = (
        f'Filter fitted to the engine\'s market: \u03b1 {p.alpha:.3f}, \u03b3 {p.gamma:.3f}, \u03b2 {p.beta:.3f}; '
        f'today\'s vol {v0:.1%}, long run {math.sqrt(DAYS * p.longrun):.1%}.  Tail: GPD \u03be '
        f'{law.xi_lo:.2f} (lower), {law.xi_hi:.2f} (upper).',
        f'\u25cf the gate\'s own setting, spot 100, 1 day: VaR {Z[0, j1]:.3f} on a price of '
        f'{contract().price(100.0, v0):.3f}.  At 5 days: {Z[i5, j1]:.3f}.  '
        f'Orders 3\u20134 carry {F["share"][i5, j1]:.1%} of the energy there and up to '
        f'{F["share"].max():.0%} on the grid.',
        (f'The seam: the gate checks Taylor-4 on the Gaussian 99% circle, but the VaR uses the GPD draws. Inside '
         f'its trusted region Taylor-4 understates the exact VaR by up to {-worst:.1%}'),
        (f'(spot {spots[wj]:.0f}, {horizons[wi]} days: {Z[wi, wj]:.3f} vs {F["exact"][wi, wj]:.3f}), so the '
         f'surface steps up where the gate hands over to exact repricing.'),
        'Energy uses Gaussian moments, as the engine defines it: under the fitted tail, moments above order '
        '1/\u03be do not exist. The tail enters through the height.',
    )
    for k, line in enumerate(lines):
        fig.text(0.5, 0.14 - 0.021 * k, line, ha='center', color=MUTED, fontsize=11)
    fig.text(0.5, 0.018, 'FRM-Claude  \u00b7  BSM_Spectral  \u00b7  bansal_spectre', ha='center', color=INK,
             fontsize=15, fontweight='bold', alpha=0.85)
    fig.savefig(path, facecolor=BG, dpi=dpi)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n', type=int, default=81, help='spot grid points')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    p, law, v0 = fit_filter()
    model = contract()
    spots = np.linspace(80.0, 120.0, args.n)
    horizons = np.arange(1, 22)
    F = grid(spots, horizons, model, p, v0, draws(law))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(root, 'reports', f'bansal_spectre_{date.today().isoformat()}')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'bansal_spectre.png')
    poster(F, spots, horizons, p=p, law=law, v0=v0, path=path)
    np.savez_compressed(os.path.join(out, 'bansal_spectre_grid.npz'), spots=spots, horizons=horizons, **F)
    print('wrote', path)


if __name__ == '__main__':
    main()
