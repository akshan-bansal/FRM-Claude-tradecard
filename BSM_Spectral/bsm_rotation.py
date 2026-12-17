#!/usr/bin/env python3
"""bsm_rotation.py -- rotation, curl and dispersion of a geometric state, with a Schroedinger analog.

Research only: nothing on the order path imports this. It leaves ``bsm_event.py`` untouched.

The state is the log of two positive quantities, X = (log S, log v), so everything built on it is
geometric (S = exp x, v = exp y). Its law solves a linear stochastic differential equation

    dX = (A X + b) dt + dW,   Cov(dW) = Q dt,   D = Q / 2,

which covers geometric Brownian motion (A = 0), a log-Ornstein-Uhlenbeck volatility (A has a negative
entry), and a rotating drift (A has an antisymmetric part). The density is Gaussian, N(m(t), Sigma(t)),
so every quantity below has a closed form and is checked against simulation.

  * Curl. The drift field f(X) = A X + b has curl A[1,0] - A[0,1]. It is zero for a gradient drift
    (a drift that only pulls toward a point) and nonzero for a drift that circulates.
  * Angular momentum. The probability current is j = rho (f - D grad ln rho). Its angular momentum
    about the mean is L = E[(X - m) x v], with current velocity v = f + D Sigma^-1 (X - m). For a
    Gaussian that is L = M21 Sxx + (M22 - M11) Sxy - M12 Syy with M = A + D Sigma^-1.
  * Rotation. The principal axis of Sigma(t) has an angle theta(t); its rate is the rotation of the
    cloud of outcomes, in radians per year.
  * Dispersion. trace and determinant of Sigma(t), and the exponent d ln tr Sigma / d ln t: 1 for free
    diffusion (geometric Brownian motion), 0 once a mean-reverting direction has saturated. In price
    terms a lognormal's mean sits above its median by exp(Sxx / 2), which is what makes long-horizon
    averages and typical outcomes part ways.
  * Schroedinger analog. With psi = sqrt(rho) the Fokker-Planck density has a Madelung form, and the
    mean of the quantum potential Q_p = -div(D grad psi) / psi is (1/4) tr(D Sigma^-1): a localisation
    energy that falls as the cloud spreads. A circulating drift enters as a magnetic-like term (its
    curl), not as a potential.

This is an analogy for organising dispersion and rotation, not a claim that prices obey quantum
mechanics. The geometric process here has constant diffusion in log coordinates; in particular the
spot volatility is frozen at a constant, so the stochastic-volatility feedback of a real Heston-type
model is not present.

Install: python -m pip install numpy scipy
Run:     python bsm_rotation.py --selftest
         python bsm_rotation.py --demo
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

J = np.array([[0.0, -1.0], [1.0, 0.0]])


@dataclass(frozen=True)
class LogLinearProcess:
    A: np.ndarray        # (2, 2) drift matrix
    b: np.ndarray        # (2,) drift constant
    Q: np.ndarray        # (2, 2) diffusion covariance per year, symmetric positive definite
    x0: np.ndarray       # (2,) starting state, log coordinates

    def __post_init__(self):
        for name, shape in (('A', (2, 2)), ('b', (2,)), ('Q', (2, 2)), ('x0', (2,))):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'{name} must be finite with shape {shape}')
            object.__setattr__(self, name, value)
        if not np.allclose(self.Q, self.Q.T) or np.linalg.eigvalsh(self.Q).min() <= 0:
            raise ValueError('Q must be symmetric positive definite')

    @property
    def D(self):
        return self.Q / 2.0

    @property
    def curl(self):
        return float(self.A[1, 0] - self.A[0, 1])


def moments(p, t):
    """Mean and covariance of X(t): exact, from one matrix exponential each (Van Loan for Sigma)."""
    if not t > 0:
        raise ValueError('t must be positive')
    aug = np.zeros((3, 3))
    aug[:2, :2], aug[:2, 2] = p.A, p.b
    mean = (expm(aug * t) @ np.append(p.x0, 1.0))[:2]
    van = np.zeros((4, 4))
    van[:2, :2], van[:2, 2:], van[2:, 2:] = -p.A, p.Q, p.A.T
    E = expm(van * t)
    cov = E[2:, 2:].T @ E[:2, 2:]
    return mean, (cov + cov.T) / 2.0


def angular_momentum(p, cov):
    """L = E[(X - m) x v] for the probability current, closed form for the Gaussian."""
    M = p.A + p.D @ np.linalg.inv(cov)
    return float(M[1, 0] * cov[0, 0] + (M[1, 1] - M[0, 0]) * cov[0, 1] - M[0, 1] * cov[1, 1])


def principal_angle(cov):
    """Angle of the major axis of the covariance, radians in (-pi/2, pi/2]."""
    return 0.5 * math.atan2(2.0 * cov[0, 1], cov[0, 0] - cov[1, 1])


def anisotropy(cov):
    """(l1 - l2) / (l1 + l2) of the covariance: 0 for a round cloud, which has no principal axis."""
    lam = np.linalg.eigvalsh(cov)
    return float((lam[1] - lam[0]) / (lam[1] + lam[0]))


def mean_angle(p, mean):
    """Angle of the mean about the drift's fixed point x* = -A^-1 b, or None when A is singular."""
    if abs(np.linalg.det(p.A)) < 1e-12:
        return None
    star = -np.linalg.solve(p.A, p.b)
    d = mean - star
    return math.atan2(d[1], d[0])


def localisation_energy(p, cov):
    """E[Q_p] = (1/4) tr(D Sigma^-1): the Madelung quantum potential's mean, falling as the cloud spreads."""
    return 0.25 * float(np.trace(p.D @ np.linalg.inv(cov)))


def report(p, times):
    """One dict per horizon in years: dispersion, rotation, angular momentum, localisation, price terms."""
    times = [float(t) for t in times]
    rows = []
    for t in times:
        m, cov = moments(p, t)
        h = max(t * 1e-4, 1e-9)
        lo_t = max(t - h, 1e-12)
        (m_up, c_up), (m_dn, c_dn) = moments(p, t + h), moments(p, lo_t)
        span = (t + h) - lo_t
        if anisotropy(cov) > 1e-6 and anisotropy(c_up) > 1e-6 and anisotropy(c_dn) > 1e-6:
            dtheta = (principal_angle(c_up) - principal_angle(c_dn) + math.pi / 2) % math.pi - math.pi / 2   # axes repeat every pi
            axis_rate = dtheta / span
        else:
            axis_rate = float('nan')          # a round cloud has no axis to rotate
        a_up, a_dn = mean_angle(p, m_up), mean_angle(p, m_dn)
        mean_rate = float('nan') if a_up is None else ((a_up - a_dn + math.pi) % (2 * math.pi) - math.pi) / span
        e1, e2 = moments(p, t * (1 + 1e-4))[1], moments(p, t * (1 - 1e-4))[1]
        exponent = (math.log(np.trace(e1)) - math.log(np.trace(e2))) / (math.log(1 + 1e-4) - math.log(1 - 1e-4))
        median = math.exp(m[0])
        mean_price = math.exp(m[0] + 0.5 * cov[0, 0])
        rows.append({
            't': t, 'trace': float(np.trace(cov)), 'det': float(np.linalg.det(cov)), 'exponent': exponent,
            'theta': principal_angle(cov), 'rotation_rate': axis_rate, 'mean_rate': mean_rate, 'L': angular_momentum(p, cov),
            'energy': localisation_energy(p, cov), 'median': median, 'mean': mean_price,
            'p05': math.exp(m[0] - 1.6448536 * math.sqrt(cov[0, 0])),
            'p95': math.exp(m[0] + 1.6448536 * math.sqrt(cov[0, 0])),
        })
    return rows


def simulate(p, t, n=40000, steps=400, seed=0):
    """Euler-Maruyama endpoint cloud, (n, 2): the check on the closed forms."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(p.Q)
    dt = t / steps
    X = np.tile(p.x0, (n, 1))
    for _ in range(steps):
        X = X + (X @ p.A.T + p.b) * dt + math.sqrt(dt) * rng.standard_normal((n, 2)) @ L.T
    return X


def preset(name, spot=100.0, vol=0.20):
    """Three named processes. Annual units, log coordinates."""
    x0 = np.array([math.log(spot), math.log(vol)])
    rho, sig, vv = -0.7, 0.20, 0.8
    cross = rho * sig * vv
    Q = np.array([[sig ** 2, cross], [cross, vv ** 2]])
    if name == 'gbm':
        # log price is Brownian motion with drift mu - sigma^2 / 2; log vol a free random walk
        return LogLinearProcess(np.zeros((2, 2)), np.array([0.06 - 0.5 * sig ** 2, 0.0]), Q, x0)
    if name == 'log_ou':
        kappa = 3.0
        return LogLinearProcess(np.array([[0.0, 0.0], [0.0, -kappa]]),
                                np.array([0.06 - 0.5 * sig ** 2, kappa * math.log(vol)]), Q, x0)
    if name == 'rotating':
        return LogLinearProcess(np.array([[-0.5, -1.5], [1.5, -0.5]]), np.array([0.05, 0.0]),
                                0.04 * np.eye(2), np.zeros(2))
    raise ValueError(f'unknown preset {name!r}')


PRESETS = ('gbm', 'log_ou', 'rotating')


def selftest():
    failures = []

    def check(name, ok, detail):
        print(f'[{"ok" if ok else "FAIL"}] {name}: {detail}')
        if not ok:
            failures.append(name)

    for name in PRESETS:
        p, t = preset(name), 1.5
        m, cov = moments(p, t)
        X = simulate(p, t)
        em, ec = X.mean(axis=0), np.cov(X, rowvar=False)
        rel = float(np.max(np.abs(ec - cov)) / np.max(np.abs(cov)))
        check(f'{name}: moments equal simulation', rel < 0.03 and float(np.max(np.abs(em - m))) < 0.03,
              f'covariance error {rel:.3f} of scale, mean error {float(np.max(np.abs(em - m))):.4f}')
    g, t, sig = preset('gbm'), 7.0, 0.20
    m, cov = moments(g, t)
    check('geometric Brownian motion has its closed form',
          abs(cov[0, 0] - sig ** 2 * t) < 1e-10 and abs(math.exp(m[0] + 0.5 * cov[0, 0]) - 100 * math.exp(0.06 * t)) < 1e-6,
          f'var {cov[0, 0]:.6f} = sigma^2 t, mean price {math.exp(m[0] + 0.5 * cov[0, 0]):.4f} = S0 e^(mu t)')
    omega, kappa, q = 1.5, 0.5, 0.04
    r = LogLinearProcess(np.array([[-kappa, -omega], [omega, -kappa]]), np.zeros(2), q * np.eye(2), np.ones(2))
    _, cov = moments(r, 2.0)
    L = angular_momentum(r, cov)
    check('isotropic rotation: L = omega tr(Sigma), curl = 2 omega',
          abs(L - omega * np.trace(cov)) < 1e-10 and abs(r.curl - 2 * omega) < 1e-12,
          f'L {L:.6f} vs omega tr {omega * np.trace(cov):.6f}; curl {r.curl}')
    flat = LogLinearProcess(np.diag([-0.4, -2.0]), np.zeros(2), np.diag([0.04, 0.09]), np.zeros(2))
    check('no antisymmetric drift: no angular momentum, no axis rotation',
          abs(angular_momentum(flat, moments(flat, 1.0)[1])) < 1e-12 and flat.curl == 0.0,
          'L = 0 and curl = 0 for a diagonal drift with diagonal noise')
    rep_g, rep_o = report(preset('gbm'), [2.0, 30.0]), report(preset('log_ou'), [5.0, 30.0])
    var_y = moments(preset('log_ou'), 30.0)[1][1, 1]
    check('dispersion: free diffusion has exponent 1; mean reversion saturates its own direction',
          abs(rep_g[0]['exponent'] - 1.0) < 1e-3 and abs(var_y - 0.8 ** 2 / (2 * 3.0)) < 1e-6
          and rep_o[0]['exponent'] < rep_o[1]['exponent'] < 1.0,
          f"gbm exponent {rep_g[0]['exponent']:.3f}; log vol variance {var_y:.4f} = vv^2/(2 kappa); "
          f"log_ou exponent {rep_o[0]['exponent']:.3f} -> {rep_o[1]['exponent']:.3f} as log price takes over")
    rot = report(preset('rotating'), [1.0, 5.0])
    check('rotating drift: the mean circles the fixed point at omega; a round cloud has no axis rate',
          all(abs(r_['mean_rate'] - 1.5) < 1e-3 for r_ in rot) and all(math.isnan(r_['rotation_rate']) for r_ in rot),
          f"mean rate {rot[0]['mean_rate']:.4f} and {rot[1]['mean_rate']:.4f} rad/yr (omega 1.5); axis rate NaN")
    en = [r_['energy'] for r_ in report(preset('gbm'), [0.25, 1.0, 5.0, 20.0])]
    check('localisation energy falls as the cloud spreads', all(a > b for a, b in zip(en, en[1:])),
          ' > '.join(f'{e:.3f}' for e in en))
    row = report(preset('gbm'), [20.0])[0]
    check('long-horizon mean above median above typical outcome', row['mean'] > row['median'] > row['p05'],
          f"20y: p05 {row['p05']:.1f}, median {row['median']:.1f}, mean {row['mean']:.1f}")
    print(f'\n{"All checks passed." if not failures else "FAILED: " + ", ".join(failures)}')
    return not failures


def demo(horizons=(0.25, 1.0, 5.0, 10.0, 30.0)):
    print('SYNTHETIC geometric processes in (log S, log v); annual units; no market data\n')
    for name in PRESETS:
        p = preset(name)
        print(f'{name}: curl {p.curl:+.2f}')
        print('   t     trSigma    det        exponent  theta  axis/yr  mean/yr    L          energy   p05    median  mean')
        for r in report(p, horizons):
            print(f"{r['t']:6.2f} {r['trace']:9.4f} {r['det']:10.3e} {r['exponent']:8.3f} {math.degrees(r['theta']):7.1f} "
                  f"{math.degrees(r['rotation_rate']):8.2f} {math.degrees(r['mean_rate']):8.2f} {r['L']:+10.4f} {r['energy']:8.3f} "
                  f"{r['p05']:7.1f} {r['median']:7.1f} {r['mean']:7.1f}")
        print()
    print('axis/yr and mean/yr are degrees per year (NaN: a round cloud has no axis, a singular drift has no fixed point); theta is the major axis of the outcome cloud; L is the angular momentum of the probability current.')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--demo', action='store_true', help='three synthetic processes at several horizons')
    args = ap.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    if args.demo:
        demo()
        return 0
    ap.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())
