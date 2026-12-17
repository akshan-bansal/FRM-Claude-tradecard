"""Spectral VaR gate: caps an entry's tail loss with the BSM_Spectral engine (``BSM_Spectral/``).

For a long position in the underlying, the BSM spectral paper's own underlying-risk filter applies:

1. daily log returns from the symbol's closes;
2. a GJR-GARCH(1,1) fit (``bsm_event.fit_gjr``) for the conditional variance, with its
   standardised residuals;
3. a semi-parametric law for those residuals: empirical body, generalised Pareto tails
   (``bsm_event.SemiParamGPD``), restandardised to mean 0 and variance 1. The tail shape is
   ``xi = 1/tail_k`` when ``tail_k`` is given, else a Hill estimate (the default, see below);
4. the h-day log-return quantile. For one day it is ``mu + q*sd`` with ``q`` the law's lower
   quantile. For h > 1 the fitted GJR recursion is run h days through draws from that law
   (``bsm_event.horizon_quantiles``): the h-day return mixes over the variance path, and the path
   rises with the path's own losses, so rescaling the 1-day law by ``sqrt(horizon_variance)``
   would understate the tail the model itself implies. The loss fraction at ``level`` is
   ``1 - exp(quantile)``.

**Tail index.** ``tail_k=None`` is the Hill estimate the gate always used. Hill overstates xi, so
restandardising by the inflated sd squeezes the body and the 99% loss comes out smaller than with
a lighter fixed tail: Hill's 1-day VaR breached about twice nominal on FRED history and on 37 TSX
names. The session picks ``k`` per venue from ``spectral_var_tail_k`` (user decision 2026-12-06:
10 on IB, Hill on Kraken; evidence in ``BSM_Spectral/RECONSTRUCTION.md``), and :meth:`thresholds`
records it, so a change moves the Router's ``risk_check_version``.

The gate then compares ``shares * entry * loss_fraction`` with ``cap_pct * equity``. When the
intended size exceeds the cap it returns the largest whole quantity that fits, and the Router trims
to it; the Router never lets this gate enlarge an order, and never runs it on an exit.

Breach feedback (opt-in, ``risk/var_feedback.py``): when attached, the loss fraction is multiplied by the
symbol's feedback factor (0.5x-2x, learned from the gate's own matured forecasts) before it is compared
with the cap. The plain forecast and the factor are both in ``observed``, so a replay reproduces the
decision. :meth:`SpectralVarGate.poll` is the monitor's once-a-poll hook that records forecasts.

It fails closed. When the gate is on and the VaR cannot be computed (too little history, a fetch
error, a fit that does not converge to a finite variance), the entry is rejected with the reason.
A gate that quietly passed whatever it could not measure would be no gate.

Every figure it reports is computed from the closes it was given; nothing is assumed. The engine's
source hash is part of :meth:`thresholds`, so a change to ``bsm_event.py`` moves the Router's
``risk_check_version``.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any

from ..logging_setup import get_logger
from .var_feedback import VarFeedback, model_key

log = get_logger(__name__)

ENGINE_DIR = Path(__file__).resolve().parents[3] / "BSM_Spectral"
_ENGINE_MODULE = "bsm_event"


def load_engine(engine_dir: Path = ENGINE_DIR) -> ModuleType:
    """Import ``bsm_event.py`` from the BSM_Spectral subtree.

    BSM_Spectral is a folder of scripts that import each other by bare name, not a package, so
    it is loaded by path and registered under its own name (its sibling imports then resolve).
    """
    if _ENGINE_MODULE in sys.modules:
        return sys.modules[_ENGINE_MODULE]
    path = engine_dir / f"{_ENGINE_MODULE}.py"
    spec = importlib.util.spec_from_file_location(_ENGINE_MODULE, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"BSM_Spectral engine not found at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_ENGINE_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_ENGINE_MODULE, None)
        raise
    return module


def engine_version(engine_dir: Path = ENGINE_DIR) -> str:
    try:
        return sha256((engine_dir / f"{_ENGINE_MODULE}.py").read_bytes()).hexdigest()[:16]
    except OSError:
        return "unknown"


@dataclass(frozen=True)
class SpectralCheck:
    """One gate evaluation. ``reason`` set = reject; else ``max_shares`` is the cap's fit."""

    reason: str | None
    max_shares: float | None
    summary: str
    observed: dict[str, Any]


@dataclass(frozen=True)
class TailEstimate:
    loss_fraction: float          # h-day loss at `level`, as a fraction of notional (positive)
    n_returns: int
    sigma_next: float             # one-step conditional sd of the daily log return
    persistence: float
    xi_lower: float               # GPD shape of the lower tail
    q_level: float                # standardised lower quantile used
    last_close: float


def estimate_tail(closes: Sequence[float], *, level: float, horizon_days: int,
                  tail_frac: float = 0.10, tail_k: float | None = None,
                  engine: ModuleType | None = None) -> TailEstimate:
    """The h-day loss fraction at ``level`` for a long unit position, from daily closes.

    ``tail_k`` fixes the GPD tail index (shape ``1/tail_k``) on both tails; None is the Hill
    estimate."""
    import numpy as np

    _check_tail_k(tail_k)

    be = engine or load_engine()
    px = np.asarray([float(c) for c in closes], dtype=float)
    if px.size < 3 or not np.all(np.isfinite(px)) or np.any(px <= 0):
        raise ValueError("closes must be finite and positive")
    r = np.diff(np.log(px))
    params, s2, z = be.fit_gjr(r)
    hvar = float(be.horizon_variance(float(s2[-1]), params, horizon_days))
    if not math.isfinite(hvar) or hvar <= 0:
        raise ValueError(f"GJR horizon variance is not finite and positive ({hvar})")
    law = be.SemiParamGPD(z, tail_frac=tail_frac, k=tail_k)
    if horizon_days == 1:
        q = float(np.asarray(law.ppf(np.array([1.0 - level])))[0])
        log_q = params.mu + q * math.sqrt(hvar)
    else:
        log_q = float(be.horizon_quantiles(params, float(s2[-1]), horizon_days, [1.0 - level],
                                           law=law)[0])
        q = (log_q - params.mu * horizon_days) / math.sqrt(hvar)   # the standardised equivalent
    loss = 1.0 - math.exp(log_q)
    if not math.isfinite(loss):
        raise ValueError("loss fraction is not finite")
    return TailEstimate(loss_fraction=max(loss, 0.0), n_returns=int(r.size),
                        sigma_next=math.sqrt(float(s2[-1])), persistence=float(params.persistence),
                        xi_lower=float(law.xi_lo), q_level=q, last_close=float(px[-1]))


def _check_tail_k(tail_k: float | None) -> None:
    if tail_k is not None and not (math.isfinite(tail_k) and tail_k > 0):
        raise ValueError(f"tail_k must be a positive tail index, or None for Hill (got {tail_k})")


DatedCloses = Callable[[str], tuple[list[str], list[float]]]


class SpectralVarGate:
    """Opt-in Router gate. ``closes_for(symbol)`` returns daily closes, oldest first.

    ``feedback`` and ``dated_closes_for`` (ISO dates and closes of completed bars) go together: with
    them the gate scales by each symbol's feedback factor and :meth:`poll` keeps the record.
    """

    def __init__(self, closes_for: Callable[[str], Sequence[float]], *, cap_pct: float,
                 level: float = 0.99, horizon_days: int = 1, min_returns: int = 500,
                 tail_frac: float = 0.10, tail_k: float | None = None, engine_dir: Path = ENGINE_DIR,
                 feedback: VarFeedback | None = None, dated_closes_for: DatedCloses | None = None,
                 poll_seconds: float = 3600.0) -> None:
        if not 0.0 < cap_pct < 1.0:
            raise ValueError("cap_pct is a fraction of equity in (0, 1)")
        if not 0.5 < level < 1.0:
            raise ValueError("level must be in (0.5, 1)")
        _check_tail_k(tail_k)
        self.closes_for = closes_for
        self.cap_pct = cap_pct
        self.level = level
        self.horizon_days = int(horizon_days)
        self.min_returns = int(min_returns)
        self.tail_frac = tail_frac
        self.tail_k = None if tail_k is None else float(tail_k)
        self.engine_dir = engine_dir
        self._engine = load_engine(engine_dir)
        self._engine_version = engine_version(engine_dir)
        # (symbol, n_closes, last_close) -> estimate. A new bar changes the key; within a bar the
        # fit is reused instead of re-running SLSQP on every poll.
        self._cache: dict[tuple[str, int, float], TailEstimate] = {}
        if (feedback is None) != (dated_closes_for is None):
            raise ValueError("feedback and dated_closes_for go together")
        if feedback is not None and feedback.model != self.model():
            raise ValueError("the feedback record belongs to another model")
        self.feedback = feedback
        self.dated_closes_for = dated_closes_for
        self.poll_seconds = float(poll_seconds)
        self._polled: dict[str, float] = {}

    def model(self) -> str:
        """Fingerprint of what produces the forecast; the feedback record is keyed by it."""
        return model_key(self._engine_version, level=self.level, horizon_days=self.horizon_days,
                         tail_frac=self.tail_frac, min_returns=self.min_returns, tail_k=self.tail_k)

    def thresholds(self) -> dict[str, Any]:
        out = {"cap_pct": self.cap_pct, "level": self.level, "horizon_days": self.horizon_days,
               "min_returns": self.min_returns, "tail_frac": self.tail_frac,
               "tail_k": self.tail_k,   # None = Hill
               "engine": f"BSM_Spectral/bsm_event.py@{self._engine_version}"}
        if self.feedback is not None:
            out["feedback"] = self.feedback.thresholds()
        return out

    def poll(self, symbol: str) -> None:
        """Feedback record for one symbol: mature its due forecasts, forecast its last completed bar.

        Runs at most once per ``poll_seconds`` per symbol, fits only when a new bar needs a forecast,
        and never raises: a failure is logged and retried on a later poll.
        """
        if self.feedback is None or self.dated_closes_for is None:
            return
        now = time.monotonic()
        if symbol in self._polled and now - self._polled[symbol] < self.poll_seconds:
            return
        self._polled[symbol] = now
        try:
            dates, closes = self.dated_closes_for(symbol)
            loss: float | None = None
            if (dates and len(closes) - 1 >= self.min_returns
                    and self.feedback.needs_forecast(symbol, dates[-1])):
                loss = estimate_tail(closes, level=self.level, horizon_days=self.horizon_days,
                                     tail_frac=self.tail_frac, engine=self._engine).loss_fraction
            self.feedback.observe(symbol, list(dates), [float(c) for c in closes], loss)
        except Exception as e:
            log.warning("spectral_var.feedback_poll_failed", symbol=symbol, error=str(e))

    def estimate(self, symbol: str) -> TailEstimate:
        closes = list(self.closes_for(symbol))
        if len(closes) - 1 < self.min_returns:
            raise _Short(len(closes) - 1)
        key = (symbol, len(closes), float(closes[-1]))
        if key not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[0] != symbol}
            self._cache[key] = estimate_tail(closes, level=self.level,
                                             horizon_days=self.horizon_days,
                                             tail_frac=self.tail_frac, tail_k=self.tail_k,
                                             engine=self._engine)
        return self._cache[key]

    def check(self, symbol: str, *, shares: float, entry: float, equity: float) -> SpectralCheck:
        try:
            est = self.estimate(symbol)
        except _Short as e:
            return SpectralCheck(reason=short_reason(e.n, symbol, self.min_returns),
                                 max_shares=None, summary="", observed={"n_returns": e.n})
        except Exception as e:                       # fetch or fit failure: fail closed
            log.warning("spectral_var.unavailable", symbol=symbol, error=str(e))
            return SpectralCheck(reason=unavailable_reason(symbol, str(e)),
                                 max_shares=None, summary="", observed={"error": str(e)})
        cap_usd = self.cap_pct * equity
        factor = self.feedback.factor(symbol) if self.feedback is not None else None
        loss = min(1.0, est.loss_fraction * factor) if factor is not None else est.loss_fraction
        per_unit = entry * loss
        var_usd = shares * per_unit
        # Unrounded: the Router floors this to what the symbol can actually trade.
        max_shares = cap_usd / per_unit if per_unit > 0 else shares
        summary = summary_text(self.level, self.horizon_days, var_usd, loss,
                               cap_usd, self.cap_pct, factor=factor)
        observed: dict[str, Any] = {"loss_fraction": loss, "var_usd": var_usd, "cap_usd": cap_usd,
                    "n_returns": est.n_returns, "sigma_next": est.sigma_next,
                    "persistence": est.persistence, "xi_lower": est.xi_lower,
                    "q_level": est.q_level, "last_close": est.last_close,
                    "max_shares": max_shares}
        if self.feedback is not None:
            observed["raw_loss_fraction"] = est.loss_fraction
            observed["feedback"] = self.feedback.snapshot(symbol)
        return SpectralCheck(reason=None, max_shares=max_shares, summary=summary,
                             observed=observed)


def summary_text(level: float, horizon_days: int, var_usd: float, loss_fraction: float,
                 cap_usd: float, cap_pct: float, factor: float | None = None) -> str:
    """The gate's one-line verdict, shared with ``trading audit replay`` so a replay reproduces it."""
    scaled = f", feedback x{factor:.2f}" if factor is not None else ""
    return (f"{level:.0%} {horizon_days}d VaR ${var_usd:,.0f} ({loss_fraction:.2%} of notional{scaled}) "
            f"vs cap ${cap_usd:,.0f} ({cap_pct:.2%} of equity)")


def short_reason(n: int, symbol: str, min_returns: int) -> str:
    return f"spectral VaR: {n} daily returns for {symbol}, need {min_returns}"


def unavailable_reason(symbol: str, error: str) -> str:
    return f"spectral VaR unavailable for {symbol}: {error}"


class _Short(Exception):
    def __init__(self, n: int) -> None:
        super().__init__(n)
        self.n = n


def closes_from_broker(broker: Any, *, days: int = 1100) -> Callable[[str], list[float]]:
    """``closes_for`` over a broker's daily candles (Kraken returns at most ~720 of them)."""
    def closes_for(symbol: str) -> list[float]:
        end = datetime.now(UTC)
        bars = broker.candles(symbol, end - timedelta(days=days), end, "OneDay")
        return [float(b.close) for b in sorted(bars, key=lambda b: b.start)]
    return closes_for


def dated_closes_from_broker(broker: Any, *, days: int = 1100,
                             today: Callable[[], date] | None = None) -> DatedCloses:
    """ISO dates and closes of *completed* daily bars: a bar dated today (UTC) may still be forming."""
    def dated(symbol: str) -> tuple[list[str], list[float]]:
        end = datetime.now(UTC)
        cutoff = today() if today is not None else end.date()
        bars = sorted(broker.candles(symbol, end - timedelta(days=days), end, "OneDay"), key=lambda b: b.start)
        done = [b for b in bars if b.start.date() < cutoff]
        return [b.start.date().isoformat() for b in done], [float(b.close) for b in done]
    return dated


def attach_spectral_gate(router: Any, broker: Any, *, cap_pct: float | None,
                         level: float = 0.99, horizon_days: int = 1,
                         min_returns: int = 500, tail_k: float | None = None,
                         feedback_ledger_dir: Path | None = None,
                         venue: str = "") -> SpectralVarGate | None:
    """Turn the gate on for ``router`` when ``cap_pct`` is given; None (the default) leaves it off.

    ``feedback_ledger_dir`` turns breach feedback on: the factors are rebuilt from, and recorded to,
    the shared ``var-feedback`` stream there, under ``venue``.
    """
    if cap_pct is None:
        return None
    gate = SpectralVarGate(closes_from_broker(broker), cap_pct=cap_pct, level=level,
                           horizon_days=horizon_days, min_returns=min_returns, tail_k=tail_k)
    if feedback_ledger_dir is not None:
        if not venue:
            raise ValueError("breach feedback is keyed by venue; pass one")
        from ..audit.ledger import Ledger
        from .var_feedback import MODE, STREAM
        led = Ledger(feedback_ledger_dir, stream=STREAM, mode=MODE, shared=True)
        gate.feedback = VarFeedback(venue=venue, model=gate.model(), level=level, horizon_days=horizon_days,
                                    engine=gate._engine, ledger=led)
        gate.dated_closes_for = dated_closes_from_broker(broker)
    router.spectral_gate = gate
    return gate
