"""Disaster exit alert: a dormant layer, in shadow, that can only say "review these holdings for exit".

The desk does not seek to profit on disasters (user, 2026-11-01), so ``disaster`` posts no signals and stays out
of the persistence domains. The user's call on 2026-12-06 was a layer that stays in shadow and "triggers risk
alert for exits only, no purchases". This is that layer, and it is deliberately narrow:

* It reads the intel snapshot and the held positions. It places no order, builds no ``OrderIntent`` and does not
  touch the Router, so there is nothing on the order path to gate.
* It never names something to buy. It names LONG positions the book already holds in cat-exposed insurers
  (``THEME_EXEMPLARS["insurance"]``) so a human can decide whether to exit. A short is not flagged: a disaster
  helps it.
* The bar is the dormant thesis's own (``interpret.py`` 3b: ``natural_disasters_active >= 5``, accelerating at
  2x the baseline flow), not a new calibration. The observed maximum is 2, so this is silent today by design.
* A degraded snapshot cannot fire it: a missing read is not a disaster.

An alert is one ``RISK_ALERT`` ledger row, one structured log line and one notification (see
``intel.notification.format_risk_alert``). It is rate-limited so a standing disaster does not repeat every poll.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from .interpret import THEME_EXEMPLARS
from .overlay import IntelSnapshot

DISASTER_ACTIVE_ALERT = 5         # active natural disasters; the bar of the dormant "Disaster / insurance" thesis
DISASTER_ACCEL_ALERT = 2.0        # recent event flow over its baseline, same thesis
DEFAULT_COOLDOWN = timedelta(hours=6)


@dataclass(frozen=True)
class DisasterAlert:
    as_of: datetime
    active: int
    accel: float
    severity: str                              # "elevated" (count only) or "accelerating" (count and flow)
    flagged: tuple[tuple[str, float], ...]     # (symbol, long quantity) held in cat-exposed names

    def to_payload(self) -> dict[str, object]:
        return {"kind": "disaster", "severity": self.severity, "natural_disasters_active": self.active,
                "disaster_accel": round(self.accel, 3), "flagged": [{"symbol": s, "quantity": q} for s, q in self.flagged],
                "as_of": self.as_of.isoformat(),
                "action": "review_for_exit", "orders_placed": 0}


class DisasterWatch:
    """Stateful so a standing disaster alerts once, again on escalation or a newly held name, and after the cooldown."""

    def __init__(self, *, active_at: int = DISASTER_ACTIVE_ALERT, accel_at: float = DISASTER_ACCEL_ALERT,
                 cooldown: timedelta = DEFAULT_COOLDOWN, exposed: tuple[str, ...] | None = None) -> None:
        self.active_at = active_at
        self.accel_at = accel_at
        self.cooldown = cooldown
        self.exposed = frozenset(s.upper() for s in (exposed if exposed is not None else THEME_EXEMPLARS["insurance"]))
        self._last: tuple[datetime, str, frozenset[str]] | None = None

    def armed(self, snap: IntelSnapshot | None) -> bool:
        """Whether the snapshot is over the bar. Checked first so a quiet world costs no broker call."""
        return snap is not None and not snap.degraded and snap.natural_disasters_active >= self.active_at

    def check(self, snap: IntelSnapshot | None, held: Mapping[str, float], *,
              now: datetime | None = None) -> DisasterAlert | None:
        now = now or datetime.now(UTC)
        if snap is None or snap.degraded or snap.natural_disasters_active < self.active_at:
            self._last = None                  # the episode is over (or unreadable): the next one alerts afresh
            return None
        accel = float(snap.event_acceleration.get("disaster", 1.0))
        severity = "accelerating" if accel >= self.accel_at else "elevated"
        flagged = tuple(sorted((s, float(q)) for s, q in held.items() if q > 0 and s.upper() in self.exposed))
        names = frozenset(s for s, _ in flagged)
        if self._last is not None:
            at, last_severity, last_names = self._last
            escalated = severity == "accelerating" and last_severity != "accelerating"
            if not (escalated or names - last_names or now - at >= self.cooldown):
                return None
        self._last = (now, severity, names)
        return DisasterAlert(as_of=now, active=int(snap.natural_disasters_active), accel=accel,
                             severity=severity, flagged=flagged)
