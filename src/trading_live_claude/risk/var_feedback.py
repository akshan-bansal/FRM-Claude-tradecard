"""Breach feedback for the spectral VaR gate: each symbol's VaR scaled by its own record (opt-in).

The spectral VaR gate (``risk/spectral_var.py``) forecasts an h-day loss at ``level`` and trims an entry
to fit a cap, and nothing checked those forecasts against what happened. This does. Once per completed
daily bar, for every symbol the monitor polls, the forecast is recorded (``VAR_FORECAST``). When h more
bars have closed, the realised loss is compared with the VaR the gate would have used, the forecast times
the factor then in force, and the outcome is recorded (``VAR_MATURED``). Each symbol's outcomes drive its
own factor:

* a PID on the log of the factor (``bsm_event.PIDVaRScale``), error = breach - (1 - level), gains
  ``kp = 0.2``, ``ki = 0.5``, clamped to [0.5, 2]. At 99%: one breach raises the factor about 64%; a symbol
  breaching at twice the nominal rate reaches 2x in about 6.5 months; one that never breaches eases
  towards 0.5x over a similar span; at the nominal rate the factor holds.
* a one-sided CUSUM on the same error (k = 0, h = 3, about four breaches close together). An alarm sets
  the factor to its 2x ceiling at once, and the PID brings it back down as clean forecasts mature (about
  6.5 months with none).

The gate multiplies its loss fraction by the factor before comparing with the cap. It still only trims or
rejects: a factor below 1 trims less than the plain model would, never more than the intent asked for.
Exits never reach the gate.

Where the record lives. Forecasts come from market closes, not from the account, so the record is one
shared, locked ledger stream, ``var-feedback``, keyed by venue and symbol: paper and money on one venue
learn and use the same factors. Each process rebuilds its factors from that stream when it starts, since
``state/`` is ground truth. Every row carries ``model``, a fingerprint of the engine source, level,
horizon and tail settings. A changed model starts every factor at 1x rather than carry a correction
learned for another model. Two processes on one venue may both record the same forecast or outcome; on
rebuild the first row for a (symbol, bar) wins, so a duplicate counts once.

Ledger rows are permanent. Never edit or delete them to reset a factor: a reset is a model change.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from types import ModuleType
from typing import Any

from ..logging_setup import get_logger

log = get_logger(__name__)

STREAM = "var-feedback"
MODE = "feedback"
FORECAST, MATURED = "VAR_FORECAST", "VAR_MATURED"

# Gains (user decision 2026-12-14: "fast"). Recorded in the gate's thresholds, so they move the version.
KP, KI, LO, HI, CUSUM_H = 0.2, 0.5, 0.5, 2.0, 3.0


def model_key(engine_version: str, *, level: float, horizon_days: int, tail_frac: float, min_returns: int,
              tail_k: float | None = None) -> str:
    """Fingerprint of the forecasting model. Rows from another model never feed this one's factors.

    The GPD tail index changes the VaR a factor was learned against, so a set ``tail_k`` is part of the key.
    Hill (``None``) adds nothing, so a record kept before the index existed still feeds a Hill gate.
    """
    spec: dict[str, object] = {"engine": engine_version, "level": level, "horizon_days": int(horizon_days),
                               "tail_frac": tail_frac, "min_returns": int(min_returns)}
    if tail_k is not None:
        spec["tail_k"] = float(tail_k)
    return sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class _Symbol:
    pid: Any
    cusum: float = 0.0
    matured: int = 0
    breaches: int = 0
    alarms: int = 0
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)   # bar date -> forecast payload
    done: set[str] = field(default_factory=set)                         # bar dates already matured
    last_forecast: str = ""


class VarFeedback:
    """Per-symbol VaR scale factors learned from matured forecasts, kept in the ``var-feedback`` stream."""

    def __init__(self, *, venue: str, model: str, level: float, horizon_days: int, engine: ModuleType,
                 ledger: Any | None = None, kp: float = KP, ki: float = KI, lo: float = LO, hi: float = HI,
                 cusum_h: float = CUSUM_H) -> None:
        if ki <= 0:
            raise ValueError("ki must be positive: the alarm sets the factor through the integral")
        if not 0 < lo <= 1 <= hi:
            raise ValueError("the clamp must contain 1x")
        self.venue, self.model = venue, model
        self.level, self.horizon_days = float(level), int(horizon_days)
        self.target = 1.0 - self.level
        self.kp, self.ki, self.lo, self.hi, self.cusum_h = kp, ki, lo, hi, cusum_h
        self._engine = engine
        self._ledger = ledger
        self._symbols: dict[str, _Symbol] = {}
        if ledger is not None:
            self._rebuild(ledger.rows())

    # -- reading ------------------------------------------------------------ #

    def thresholds(self) -> dict[str, Any]:
        return {"stream": STREAM, "model": self.model, "kp": self.kp, "ki": self.ki,
                "lo": self.lo, "hi": self.hi, "cusum_h": self.cusum_h}

    def factor(self, symbol: str) -> float:
        s = self._symbols.get(symbol)
        return float(s.pid.factor) if s is not None else 1.0

    def snapshot(self, symbol: str) -> dict[str, Any]:
        s = self._symbols.get(symbol)
        return {"factor": self.factor(symbol), "model": self.model,
                "matured": s.matured if s else 0, "breaches": s.breaches if s else 0,
                "alarms": s.alarms if s else 0, "cusum": s.cusum if s else 0.0,
                "pending": len(s.pending) if s else 0}

    def needs_forecast(self, symbol: str, bar: str) -> bool:
        s = self._symbols.get(symbol)
        return s is None or (bar > s.last_forecast and bar not in s.pending and bar not in s.done)

    # -- the daily cycle ------------------------------------------------------ #

    def observe(self, symbol: str, dates: list[str], closes: list[float],
                loss_fraction: float | None) -> list[dict[str, Any]]:
        """Mature what the completed bars now allow, then record the last bar's forecast if new.

        ``dates`` are ISO dates of completed daily bars, oldest first, aligned with ``closes``.
        ``loss_fraction`` is the plain model's forecast on those bars, or None when there is none
        (too little history); maturing still runs. Returns the payloads written, oldest first.
        """
        if len(dates) != len(closes):
            raise ValueError("dates and closes must align")
        s = self._state(symbol)
        written: list[dict[str, Any]] = []
        index = {d: i for i, d in enumerate(dates)}
        for bar in sorted(s.pending):
            i = index.get(bar)
            if i is None or i + self.horizon_days >= len(dates):
                continue
            j = i + self.horizon_days
            written.append(self._mature(symbol, s, s.pending.pop(bar), dates[j], float(closes[j])))
        if loss_fraction is not None and dates and self.needs_forecast(symbol, dates[-1]):
            written.append(self._forecast(symbol, s, dates[-1], float(closes[-1]), float(loss_fraction)))
        return written

    # -- internals ------------------------------------------------------------- #

    def _state(self, symbol: str) -> _Symbol:
        s = self._symbols.get(symbol)
        if s is None:
            pid = self._engine.PIDVaRScale(alpha=self.level, kp=self.kp, ki=self.ki, kd=0.0,
                                           lo=self.lo, hi=self.hi)
            s = self._symbols[symbol] = _Symbol(pid=pid)
        return s

    def _apply(self, s: _Symbol, breach: bool) -> bool:
        """One matured outcome into the PID and the CUSUM. Returns whether the CUSUM alarmed."""
        s.pid.update(bool(breach))
        s.matured += 1
        s.breaches += int(breach)
        s.cusum = max(0.0, s.cusum + float(breach) - self.target)
        if s.cusum <= self.cusum_h:
            return False
        # Alarm: straight to the ceiling. Setting the integral (not just the output) makes the PID's own
        # next updates start from 2x and come down as clean outcomes arrive.
        s.cusum = 0.0
        s.alarms += 1
        s.pid.integral = s.pid.hi / s.pid.ki
        s.pid.log_scale = s.pid.hi
        return True

    def _forecast(self, symbol: str, s: _Symbol, bar: str, close: float, loss: float) -> dict[str, Any]:
        factor = self.factor(symbol)
        payload = {"venue": self.venue, "symbol": symbol, "model": self.model, "bar_date": bar,
                   "horizon_days": self.horizon_days, "level": self.level, "close": close,
                   "loss_fraction": loss, "factor": factor, "effective_loss": min(1.0, loss * factor)}
        s.pending[bar] = payload
        s.last_forecast = max(s.last_forecast, bar)
        self._append(FORECAST, payload)
        return payload

    def _mature(self, symbol: str, s: _Symbol, fc: dict[str, Any], end: str, end_close: float) -> dict[str, Any]:
        realised = 1.0 - end_close / float(fc["close"])
        breach = realised > float(fc["effective_loss"])
        alarm = self._apply(s, breach)
        s.done.add(str(fc["bar_date"]))
        payload = {"venue": self.venue, "symbol": symbol, "model": self.model, "bar_date": fc["bar_date"],
                   "end_date": end, "horizon_days": self.horizon_days, "level": self.level,
                   "loss_fraction": fc["loss_fraction"], "factor": fc["factor"],
                   "effective_loss": fc["effective_loss"], "realised_loss": realised, "breach": breach,
                   "raw_breach": realised > float(fc["loss_fraction"]), "alarm": alarm,
                   "factor_after": self.factor(symbol), "cusum": s.cusum}
        if alarm:
            log.warning("var_feedback.alarm", venue=self.venue, symbol=symbol, factor=self.factor(symbol))
        self._append(MATURED, payload)
        return payload

    def _append(self, event: str, payload: dict[str, Any]) -> None:
        if self._ledger is None:
            return
        try:
            self._ledger.append(event, payload)
        except Exception as e:          # the record must never break a poll; a lost row re-matures later
            log.warning("var_feedback.ledger_failed", ledger_event=event, error=str(e))

    def _rebuild(self, rows: list[dict[str, Any]]) -> None:
        """Replay this venue's and model's rows in stream order. The first row for a (symbol, bar) wins."""
        for row in rows:
            event, p = row.get("event"), row.get("payload") or {}
            if event not in (FORECAST, MATURED) or p.get("venue") != self.venue or p.get("model") != self.model:
                continue
            symbol, bar = str(p["symbol"]), str(p["bar_date"])
            s = self._state(symbol)
            if event == FORECAST:
                if bar in s.done or bar in s.pending:
                    continue
                s.pending[bar] = dict(p)
                s.last_forecast = max(s.last_forecast, bar)
            elif bar not in s.done:
                s.pending.pop(bar, None)
                s.done.add(bar)
                self._apply(s, bool(p["breach"]))


__all__ = ["CUSUM_H", "FORECAST", "HI", "KI", "KP", "LO", "MATURED", "STREAM", "VarFeedback", "model_key"]
