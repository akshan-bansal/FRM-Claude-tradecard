"""Sharpe-ratio inference: PSR, DSR, minimum track record length and the effective trial count.

A Sharpe ratio is an estimate. Whether it clears a bar depends on how long the record is, how
skewed and fat-tailed the returns are, and how many candidates were tried before this one was
picked. The framework's tuner ranks a strategy x symbol grid (90 combos on the default universe)
and keeps the best, so the winner's Sharpe is the maximum of many noisy draws. That maximum is
biased upward even when no candidate has any edge. This module measures that bias.

* **PSR** (Bailey & López de Prado, 2012). The probability that the true Sharpe exceeds a
  benchmark ``sr_star``, given the observed Sharpe, the record length, skew and kurtosis:

      PSR = Phi( (SR - SR*) * sqrt(n - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2) )

* **Expected maximum Sharpe of N no-skill trials** (Bailey & López de Prado, 2014):

      E[max SR] = sd(SR) * [ (1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)) ]

  with ``gamma`` the Euler-Mascheroni constant and ``sd(SR)`` the dispersion of the Sharpe
  ratios across the trials actually run.

* **DSR**. The PSR with its benchmark raised to that expected maximum. A DSR of 0.95 says the
  winner beat what luck alone would have produced from that many tries.

* **MinTRL**. The number of observations needed before PSR(``sr_star``) reaches ``prob``.

* **Effective trials**. Correlated trials are not independent tries. Bailey & López de Prado
  (2014) approximate the count as ``N_eff = rho + (1 - rho) * N`` with ``rho`` the mean pairwise
  correlation of the trials' returns. Using the nominal N for 90 near-duplicate backtests would
  over-deflate, and using 1 would not deflate at all.

Conventions, so callers do not mix units:

* Every Sharpe ratio here is **per period** (per bar), not annualised. ``annualised / sqrt(252)``
  converts a daily-bar figure.
* ``kurtosis`` is the **raw** fourth standardised moment (a normal distribution has 3), not excess.
* A result that cannot be computed (too few observations, zero variance, a non-positive variance
  term) is ``nan``, never a fabricated 0 or 1.

Contract: a ruler, like the ``analysis`` package. It reads numbers and returns numbers. It does
no I/O and decides nothing; the tuner prints its output beside the scoreboard and never ranks by it.

Cross-checked against the closed-form table published with QuantMedia's ``dsr-trials`` experiment
(MIT, https://github.com/certurk23/certurk23.github.io): SR 1.5, n 120, skew -0.8, kurtosis 6,
sd(SR) 0.5 gives E[max SR] 1.2653 and DSR 0.8736 at N = 100 (``tests/test_sharpe_inference.py``).
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt
import pandas as pd

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()

__all__ = [
    "EULER_GAMMA",
    "DeflatedSharpe",
    "SharpeMoments",
    "TrialDeflation",
    "deflate_trials",
    "dsr",
    "effective_trials",
    "expected_max_sharpe",
    "min_track_record_length",
    "psr",
    "sharpe_moments",
]


@dataclass(frozen=True)
class SharpeMoments:
    """The four numbers PSR needs, from one return stream."""

    sr: float  # per-period Sharpe (mean / sample std, ddof=1)
    n: int  # observations used
    skew: float  # sample skewness (Fisher-Pearson, biased)
    kurtosis: float  # raw fourth standardised moment; normal = 3


def sharpe_moments(returns: npt.ArrayLike | pd.Series) -> SharpeMoments:
    """Per-period Sharpe, length, skew and raw kurtosis of a return stream. NaNs are dropped."""
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return SharpeMoments(math.nan, n, math.nan, math.nan)
    sd = float(x.std(ddof=1))
    if not sd > 0:
        return SharpeMoments(math.nan, n, math.nan, math.nan)
    mu = float(x.mean())
    z = (x - mu) / float(x.std(ddof=0))
    return SharpeMoments(
        sr=mu / sd,
        n=n,
        skew=float(np.mean(z**3)),
        kurtosis=float(np.mean(z**4)),
    )


def _variance_term(sr: float, skew: float, kurtosis: float) -> float:
    return 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr * sr


def psr(sr: float, sr_star: float, n: int, skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """Probability that the true per-period Sharpe exceeds ``sr_star``. ``nan`` when undefined."""
    if n < 2 or not all(map(math.isfinite, (sr, sr_star, skew, kurtosis))):
        return math.nan
    v = _variance_term(sr, skew, kurtosis)
    if v <= 0:
        return math.nan
    return _N.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(v))


def expected_max_sharpe(sd_sr: float, n_trials: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` independent no-skill trials.

    ``n_trials`` may be fractional (an effective count). One trial or fewer means no selection,
    so the benchmark is 0.
    """
    if not math.isfinite(sd_sr) or sd_sr < 0:
        return math.nan
    if n_trials <= 1:
        return 0.0
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sd_sr * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


def dsr(sr: float, n: int, skew: float, kurtosis: float, *, sd_sr: float, n_trials: float) -> float:
    """Deflated Sharpe ratio: PSR against the expected best of ``n_trials`` lucky draws."""
    return psr(sr, expected_max_sharpe(sd_sr, n_trials), n, skew, kurtosis)


def min_track_record_length(sr: float, sr_star: float = 0.0, skew: float = 0.0,
                            kurtosis: float = 3.0, prob: float = 0.95) -> float:
    """Observations needed for PSR(``sr_star``) to reach ``prob``.

    ``inf`` when ``sr <= sr_star`` (no record length is long enough), ``nan`` when undefined.
    """
    if not 0.0 < prob < 1.0 or not all(map(math.isfinite, (sr, sr_star, skew, kurtosis))):
        return math.nan
    if sr <= sr_star:
        return math.inf
    v = _variance_term(sr, skew, kurtosis)
    if v <= 0:
        return math.nan
    z = _N.inv_cdf(prob)
    return 1.0 + v * (z / (sr - sr_star)) ** 2


def effective_trials(returns: pd.DataFrame) -> float:
    """``rho + (1 - rho) * N``: the trial count once their mutual correlation is netted out.

    ``returns`` has one column per trial on a shared index. Pairs are correlated on their common
    observations; a pair with fewer than 3, or with a constant leg, is left out of the mean. The
    mean is clipped to [0, 1] (anti-correlated trials do not add independence beyond N), so the
    result lies in [1, N].
    """
    n = int(returns.shape[1])
    if n <= 1:
        return float(n)
    corr = returns.corr(min_periods=3).to_numpy(dtype=float)
    upper = corr[np.triu_indices(n, k=1)]
    upper = upper[np.isfinite(upper)]
    if upper.size == 0:
        return float(n)
    rho = float(np.clip(upper.mean(), 0.0, 1.0))
    return float(np.clip(rho + (1.0 - rho) * n, 1.0, n))


@dataclass(frozen=True)
class DeflatedSharpe:
    """One trial's verdict. Every Sharpe here is per period."""

    moments: SharpeMoments
    psr: float  # P(true SR > 0)
    dsr: float  # P(true SR > expected best of the trials by luck)
    min_trl: float  # observations for PSR(0) to reach 0.95


@dataclass(frozen=True)
class TrialDeflation:
    """The family-wide numbers every trial was deflated against."""

    n_trials: int
    n_effective: float
    sd_sr: float
    sr_benchmark: float  # E[max SR] at n_effective
    rows: dict[Hashable, DeflatedSharpe]


def deflate_trials(trials: Mapping[Hashable, pd.Series], *, prob: float = 0.95) -> TrialDeflation:
    """Deflate every trial against the family it was selected from.

    ``trials`` maps an id (e.g. ``(strategy, symbol)``) to that trial's per-period return series,
    indexed by time so trials on different calendars correlate on matching dates.
    The dispersion of Sharpe ratios is taken across the trials themselves, which is what the
    expected-maximum formula requires, and the trial count is the effective one.
    """
    moments = {k: sharpe_moments(v) for k, v in trials.items()}
    finite = [m.sr for m in moments.values() if math.isfinite(m.sr)]
    sd_sr = float(np.std(finite, ddof=1)) if len(finite) >= 2 else math.nan
    # Aligned on each series' own index: pass time-indexed returns, or trials on different
    # calendars will be correlated bar-for-bar on the wrong dates.
    frame = pd.DataFrame({i: v for i, v in enumerate(trials.values())})
    n_eff = effective_trials(frame) if len(trials) > 1 else float(len(trials))
    bench = expected_max_sharpe(sd_sr, n_eff) if len(trials) > 1 else 0.0
    rows: dict[Hashable, DeflatedSharpe] = {}
    for k, m in moments.items():
        rows[k] = DeflatedSharpe(
            moments=m,
            psr=psr(m.sr, 0.0, m.n, m.skew, m.kurtosis),
            dsr=psr(m.sr, bench, m.n, m.skew, m.kurtosis),
            min_trl=min_track_record_length(m.sr, 0.0, m.skew, m.kurtosis, prob),
        )
    return TrialDeflation(n_trials=len(trials), n_effective=n_eff, sd_sr=sd_sr,
                          sr_benchmark=bench, rows=rows)
