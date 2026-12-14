#!/usr/bin/env python3
"""greek_surfaces.py -- the twelve space-time greeks of a vanilla call, one portrait post each.

Research only: renders figures, imports nothing on the order path. Every value comes from
``bsm_spacetime.greeks``: one fourth-order jet in (S, v, tau) per grid point, so all twelve greeks
(delta, gamma, speed, vega, vanna, volga, zomma, ultima, theta, charm, veta, color) are exact
derivatives of the same price, not finite differences.

The surface is the greek over spot x time to expiry, implied vol held fixed. Time greeks are per year
of calendar time (d/dt = -d/dtau). Each post is 1080 x 1350 (4:5): a dark field, a title and the
greek's definition, the surface shaded by height, a dimmed reflection beneath it, a marker at today's
state, and the contract's terms. A contact sheet of all twelve is written beside them.

    python BSM_Spectral/greek_surfaces.py
    python BSM_Spectral/greek_surfaces.py --vol 0.35 --out reports/greek_surfaces_vol35
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsm_event as be
import bsm_spacetime as st

BG = '#05060a'
INK = '#f4f4f6'
MUTED = '#8a8f9c'

# name -> (title, what it measures, definition in mathtext)
GREEKS = {
    'delta': ('Delta', 'price change per unit move in spot',
              r'$\Delta = \dfrac{\partial V}{\partial S}$'),
    'gamma': ('Gamma', 'how fast delta turns: the ridge at the strike sharpens into expiry',
              r'$\Gamma = \dfrac{\partial^2 V}{\partial S^2}$'),
    'speed': ('Speed', 'the rate at which gamma itself changes with spot',
              r'$\mathrm{Speed} = \dfrac{\partial^3 V}{\partial S^3}$'),
    'vega': ('Vega', 'price change per unit of implied vol, largest at the money and long-dated',
             r'$\nu = \dfrac{\partial V}{\partial \sigma}$'),
    'vanna': ('Vanna', 'how delta moves when vol moves (and vega when spot moves)',
              r'$\mathrm{Vanna} = \dfrac{\partial^2 V}{\partial S\,\partial \sigma}$'),
    'volga': ('Volga', 'convexity in vol: how vega changes as vol changes',
              r'$\mathrm{Volga} = \dfrac{\partial^2 V}{\partial \sigma^2}$'),
    'zomma': ('Zomma', 'how gamma changes as vol changes',
              r'$\mathrm{Zomma} = \dfrac{\partial^3 V}{\partial S^2\,\partial \sigma}$'),
    'ultima': ('Ultima', 'third-order sensitivity to vol: how volga changes with vol',
               r'$\mathrm{Ultima} = \dfrac{\partial^3 V}{\partial \sigma^3}$'),
    'theta': ('Theta', 'value lost to the passage of time, per year',
              r'$\Theta = -\dfrac{\partial V}{\partial \tau}$'),
    'charm': ('Charm', 'delta decay: how delta drifts as time passes',
              r'$\mathrm{Charm} = -\dfrac{\partial^2 V}{\partial S\,\partial \tau}$'),
    'veta': ('Veta', 'how vega decays as time passes',
             r'$\mathrm{Veta} = -\dfrac{\partial^2 V}{\partial \sigma\,\partial \tau}$'),
    'color': ('Color', 'gamma decay: how gamma drifts as time passes',
              r'$\mathrm{Color} = -\dfrac{\partial^3 V}{\partial S^2\,\partial \tau}$'),
}

# Height colour: the hue wheel from red to magenta, stopping short of wrapping back to red.
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    'hue', plt.get_cmap('hsv')(np.linspace(0.0, 0.83, 256)))


def contract(strike=100.0, rate=0.04, dividend=0.015):
    """A vanilla call on a flat smile (skew 0): the textbook Black-Scholes-Merton call."""
    base = be.BSMDigital(strike=strike, expiry=0.25, rate=rate, dividend=dividend, skew=0.0)
    return be.SmileOption(base=base, strike=strike, kind='call')


def grid(model, vol, spots, taus):
    """{greek: array[tau, spot]} from one space-time jet per point."""
    out = {k: np.empty((len(taus), len(spots))) for k in GREEKS}
    for i, tau in enumerate(taus):
        for j, s in enumerate(spots):
            g = st.greeks(model, float(s), vol, float(tau))
            for k in GREEKS:
                out[k][i, j] = g[k]
    return out


def _clip(z, tail=8.0):
    """Trim only a runaway tail: points more than `tail` interquartile-scaled spans past the 1st or
    99th percentile. The grid starts a month from expiry, where every greek here is finite, so this
    normally leaves the surface untouched."""
    p1, p99 = np.percentile(z, [1, 99])
    w = tail * (p99 - p1)
    return np.clip(z, p1 - w, p99 + w)


def render(name, Z, spots, taus, *, model, vol, mark, path, dpi=150):
    title, gloss, formula = GREEKS[name]
    Z = _clip(Z)
    S, T = np.meshgrid(spots, taus * 12.0)                  # months on the time axis
    span = float(Z.max() - Z.min()) or 1.0
    norm = Normalize(Z.min(), Z.max())

    fig = plt.figure(figsize=(7.2, 9.0), dpi=dpi, facecolor=BG)
    fig.text(0.5, 0.962, title, ha='center', va='top', color=INK, fontsize=26, fontweight='bold')
    fig.text(0.5, 0.905, gloss, ha='center', va='top', color=INK, fontsize=11.5, alpha=0.9)
    fig.text(0.5, 0.835, formula, ha='center', va='center', color=INK, fontsize=19)

    ax = fig.add_axes([-0.07, 0.08, 1.00, 0.74], projection='3d', facecolor=BG)
    ax.set_axis_off()
    ax.computed_zorder = False          # draw in call order, so the marker stays on top
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect((1.25, 1.0, 0.75), zoom=1.12)

    ls = LightSource(azdeg=315, altdeg=38)
    face = ls.shade(Z, cmap=CMAP, norm=norm, vert_exag=0.6 * len(spots) / span, blend_mode='soft')
    floor = Z.min() - 0.30 * span
    # The reflection: the same surface flipped below a floor, flattened and dimmed.
    refl = floor - 0.45 * (Z - Z.min())
    rface = face.copy()
    rface[..., :3] *= 0.45
    rface[..., 3] = 0.55
    ax.plot_surface(S, T, refl, facecolors=rface, rstride=1, cstride=1, linewidth=0, antialiased=False,
                    shade=False)
    ax.plot_surface(S, T, Z, facecolors=face, rstride=1, cstride=1, linewidth=0, antialiased=True,
                    shade=False)

    # Today's state: a bright marker on the surface.
    ms, mt = mark
    j = int(np.argmin(abs(spots - ms)))
    i = int(np.argmin(abs(taus - mt)))
    ax.scatter([spots[j]], [taus[i] * 12.0], [Z[i, j] + 0.03 * span], s=42, color='white',
               edgecolors='none', depthshade=False, zorder=10)
    ax.set_zlim(floor - 0.5 * span, Z.max() + 0.05 * span)

    cax = fig.add_axes([0.925, 0.32, 0.014, 0.32])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=7, length=0)

    K = model.strike
    fig.text(0.5, 0.085, f'Spot {spots[0]:.0f}\u2013{spots[-1]:.0f}  \u00d7  time to expiry '
             f'{taus[0] * 12:.0f}\u2013{taus[-1] * 12:.0f} months', ha='center', color=MUTED, fontsize=9)
    fig.text(0.5, 0.06, f'European call, strike {K:.0f}, vol {vol:.0%}, rate {model.base.rate:.1%}, '
             f'dividend {model.base.dividend:.1%}.  \u25cf spot {ms:.0f}, {mt * 12:.0f} months to expiry: '
             f'{title.lower()} {st.greeks(model, ms, vol, mt)[name]:+.4g}',
             ha='center', color=MUTED, fontsize=8)
    fig.text(0.5, 0.025, 'FRM-Claude  \u00b7  BSM_Spectral / space-time greeks', ha='center',
             color=INK, fontsize=10, alpha=0.85, fontweight='bold')
    fig.savefig(path, facecolor=BG, dpi=dpi)
    plt.close(fig)


def contact_sheet(paths, out, cols=4):
    imgs = [plt.imread(p) for p in paths]
    rows = int(np.ceil(len(imgs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 4.5), dpi=150, facecolor=BG)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, im in zip(axes.flat, imgs, strict=False):
        ax.imshow(im)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995, 0.02, 0.02)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--strike', type=float, default=100.0)
    ap.add_argument('--vol', type=float, default=0.20)
    ap.add_argument('--rate', type=float, default=0.04)
    ap.add_argument('--dividend', type=float, default=0.015)
    ap.add_argument('--n', type=int, default=80, help='grid points per axis')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)

    model = contract(args.strike, args.rate, args.dividend)
    spots = np.linspace(0.6 * args.strike, 1.4 * args.strike, args.n)
    taus = np.linspace(1 / 12, 12 / 12, args.n)               # one month to one year
    Z = grid(model, args.vol, spots, taus)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(root, 'reports', f'greek_surfaces_{date.today().isoformat()}')
    os.makedirs(out, exist_ok=True)
    paths = []
    for k, name in enumerate(GREEKS, start=1):
        path = os.path.join(out, f'{k:02d}_{name}.png')
        render(name, Z[name], spots, taus, model=model, vol=args.vol, mark=(args.strike, 0.25), path=path)
        paths.append(path)
        print('wrote', path)
    contact_sheet(paths, os.path.join(out, 'all_twelve.png'))
    print('wrote', os.path.join(out, 'all_twelve.png'))


if __name__ == '__main__':
    main()
