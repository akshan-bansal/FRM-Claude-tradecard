"""Trailing-percentile gates, and the replay that measures them against today's constants. NOT WIRED IN.

``interpret()`` fires its theses on hard constants (``strategic_risk >= 67``, ``conflict_events_active >= 4``, the
``>= 2.0`` flow gates). Those were fitted to one regime, so a regime shift moves their firing rate without anyone
choosing it: the 2026-09-18 constants fire on 81% / 70% of real reads, and the flow gates have never fired. A
trailing-percentile gate says "this read is in the top tail of the last ``window_days`` of real reads", so it fires at
a designed rate in any regime.

**This module does not change what fires.** ``interpret()`` still reads the constants. The same gates drive the
live-loop conviction trim, so a change in firing rate is a change in position size, and the user's decision was to
measure before adopting. :func:`replay` is that measurement: for each real read it asks whether the constant would
have fired and whether the trailing gate would have, using only reads from BEFORE it (no lookahead).

Rules of the gate:

* Fires when ``value > threshold`` (strictly). A flat history, or one tied at the top, therefore never fires, where
  ``>=`` would fire on every read.
* Arms only once ``min_samples`` real reads lie in the window; before that it falls back to the constant, the
  cold-start behaviour.
* It adapts with a lag. After a regime shift the trailing gate fires on most reads for about one window, then settles
  to the designed rate; a constant fires for as long as the new regime lasts. Which of the two is the better error is
  for the measurement and the user to judge.
* Reads are real reads only (:func:`~trading_live_claude.intel.history.is_real_read`); the caller passes those.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from trading_live_claude.intel.overlay import IntelSnapshot

DEFAULT_QUANTILE = 0.90
DEFAULT_WINDOW_DAYS = 90.0
DEFAULT_MIN_SAMPLES = 60


@dataclass(frozen=True)
class TrailingGate:
    name: str
    constant: float                       # today's live gate, and the cold-start fallback
    quantile: float = DEFAULT_QUANTILE
    window_days: float = DEFAULT_WINDOW_DAYS
    min_samples: int = DEFAULT_MIN_SAMPLES

    def __post_init__(self) -> None:
        if not 0.5 <= self.quantile < 1.0:
            raise ValueError(f"quantile must be in [0.5, 1), got {self.quantile}")
        if self.window_days <= 0 or self.min_samples < 2:
            raise ValueError("window_days must be positive and min_samples at least 2")

    def threshold(self, history: Sequence[tuple[datetime, float]], now: datetime) -> tuple[float, bool]:
        """``(threshold, armed)``. ``history`` is real reads as ``(time, value)``; only those before ``now`` and inside
        the window count. Not armed means the threshold is the constant."""
        lo = now - timedelta(days=self.window_days)
        vals = [v for t, v in history if lo <= t < now and np.isfinite(v)]
        if len(vals) < self.min_samples:
            return self.constant, False
        return float(np.quantile(np.asarray(vals, dtype=float), self.quantile)), True

    def fires(self, value: float, history: Sequence[tuple[datetime, float]], now: datetime) -> bool:
        thr, armed = self.threshold(history, now)
        return value > thr if armed else value >= self.constant


#: The gates ``interpret()`` uses today, with the reading each looks at. Constants are the live ones.
GATES: Mapping[str, tuple[TrailingGate, Callable[[IntelSnapshot], float]]] = {
    "strategic_risk": (TrailingGate("strategic_risk", 67.0), lambda s: float(s.strategic_risk)),
    "conflict_events_active": (TrailingGate("conflict_events_active", 4.0), lambda s: float(s.conflict_events_active)),
    "energy_accel": (TrailingGate("energy_accel", 2.0), lambda s: float((s.event_acceleration or {}).get("energy", 1.0))),
    "conflict_accel": (TrailingGate("conflict_accel", 2.0), lambda s: float((s.event_acceleration or {}).get("conflict", 1.0))),
}


@dataclass(frozen=True)
class GateRates:
    name: str
    n: int                    # real reads replayed
    n_armed: int              # of those, reads where the trailing gate had enough history to arm
    constant_rate: float      # share of all reads the constant fires on
    trailing_rate: float      # share of the ARMED reads the trailing gate fires on (designed: about 1 - quantile)
    constant_rate_armed: float  # the constant over the same armed reads, for a like-for-like comparison
    agree: float              # share of armed reads where the two make the same call


def replay(reads: Sequence[tuple[datetime, IntelSnapshot]],
           gates: Mapping[str, tuple[TrailingGate, Callable[[IntelSnapshot], float]]] = GATES) -> list[GateRates]:
    """Replay real reads in time order. Each trailing decision sees only earlier reads. Returns one row per gate."""
    ordered = sorted(reads, key=lambda r: r[0])
    out: list[GateRates] = []
    for name, (gate, pick) in gates.items():
        series = [(t, pick(s)) for t, s in ordered]
        n = len(series)
        fired_const = armed = fired_trail = fired_const_armed = agree = 0
        for i, (t, v) in enumerate(series):
            const = v >= gate.constant
            fired_const += const
            _, is_armed = gate.threshold(series[:i], t)
            if not is_armed:
                continue
            trail = gate.fires(v, series[:i], t)
            armed += 1
            fired_trail += trail
            fired_const_armed += const
            agree += trail == const
        out.append(GateRates(
            name=name, n=n, n_armed=armed,
            constant_rate=fired_const / n if n else 0.0,
            trailing_rate=fired_trail / armed if armed else 0.0,
            constant_rate_armed=fired_const_armed / armed if armed else 0.0,
            agree=agree / armed if armed else 0.0))
    return out


def report_markdown(rates: Sequence[GateRates]) -> str:
    rows = ["| gate | real reads | armed | constant fires | constant (armed reads) | trailing fires | same call |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rates:
        rows.append(f"| {r.name} | {r.n} | {r.n_armed} | {r.constant_rate:.1%} | {r.constant_rate_armed:.1%} | "
                    f"{r.trailing_rate:.1%} | {r.agree:.1%} |")
    return "\n".join(["# Thesis gates: constants vs trailing percentile", "",
                      "Replay of real reads only, each decision using earlier reads alone. Nothing here changes what "
                      "fires or any trim; it is the measurement that precedes adopting it.", "", *rows])
