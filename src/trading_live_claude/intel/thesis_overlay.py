"""Phase 6: ``ThesisOverlay`` — what the open thesis signals say about one entry or one holding. SHADOW ONLY.

``NEXT_SESSION.md`` section 17, phase 6. It reads the shadow book (:mod:`~trading_live_claude.intel.thesis_signal`)
and answers, for one symbol and one intent: would a thesis **confirm** this entry, **veto** it, or call for an
**exit** of what is held? In this build the answer is advice that is recorded and never acted on:

* :attr:`ThesisAdvice.acting` is always ``False``. There is no switch for it here. Acting is a change to the order
  path, and it needs two things this module cannot supply: the promotion gate's verdict
  (:mod:`~trading_live_claude.intel.thesis_promotion`) and the user's approval. When both exist, :attr:`eligible`
  says so, which is as far as this module goes. Wiring it into the order path is a separate, deliberate change that
  keeps that path's own gates in charge (a veto may only reject or trim, never add risk).
* The advice takes no paper/money argument, so it cannot differ between them. A test pins that.
* Nothing on the order path imports this module, and it imports nothing from there; tests check both.

How a verdict is reached, for an entry on ``symbol``: any open adverse signal (``veto``) beats a constructive one
(``confirm``), because the safe reading of two conflicting theses is "do not add". For a holding, an open ``exit``
signal gives ``exit``. ``entry`` signals are not used here: they would originate trades, which is phase 7.

Only signals that are forward (not ``replay``), recorded under the current direction table, and still open at ``now``
count. ``watch`` signals never count.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal

from trading_live_claude.intel.thesis_promotion import GateReport
from trading_live_claude.intel.thesis_signal import DIRECTION_TABLE_VERSION, ThesisBook

Intent = Literal["entry", "holding"]
Verdict = Literal["confirm", "veto", "exit", "none"]

#: Which signal actions speak to which intent, strongest first.
_RELEVANT: Mapping[str, tuple[str, ...]] = {"entry": ("veto", "confirm"), "holding": ("exit",)}


@dataclass(frozen=True)
class ThesisAdvice:
    """One piece of advice, and why. A record, never an instruction."""

    symbol: str
    intent: Intent
    verdict: Verdict
    as_of: str
    signal_ids: tuple[str, ...] = ()
    theses: tuple[str, ...] = ()
    #: Every contributing (thesis, action) pair passed the gate AND is on the user's approved list.
    eligible: bool = False
    #: Always False in this build: nothing here acts. See the module docstring.
    acting: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        if self.acting:
            raise ValueError("thesis advice is shadow only in this build: acting must be False")

    def to_payload(self) -> dict[str, Any]:
        body = asdict(self)
        body["signal_ids"] = list(self.signal_ids)
        body["theses"] = list(self.theses)
        return body


class ThesisOverlay:
    """Advice from the open shadow signals. ``gate`` and ``approved`` only decide ``eligible``; they never switch acting on."""

    def __init__(self, book: ThesisBook, *, gate: GateReport | None = None,
                 approved: Iterable[tuple[str, str]] = ()) -> None:
        self._book = book
        self._gate = gate
        self._approved = frozenset((str(t), str(a)) for t, a in approved)

    def _gate_passed(self, pairs: Collection[tuple[str, str]]) -> bool:
        if self._gate is None or not self._gate.chain_ok or self._gate.source != "forward":
            return False
        passed = {(r.thesis, r.action) for r in self._gate.eligible}
        return bool(pairs) and all(p in passed and p in self._approved for p in pairs)

    def advise(self, symbol: str, intent: Intent, now: datetime) -> ThesisAdvice:
        """What the open signals say about ``symbol`` for ``intent`` at ``now``. Reads the book; writes nothing."""
        stamp = now.isoformat()
        live = [p for p in self._book.open_at(now)
                if p.get("symbol") == symbol and p.get("direction_table") == DIRECTION_TABLE_VERSION
                and p.get("action") in _RELEVANT[intent]]
        for action in _RELEVANT[intent]:
            hits = [p for p in live if p["action"] == action]
            if not hits:
                continue
            pairs = {(str(p["thesis"]), action) for p in hits}
            other = [p for p in live if p["action"] != action]
            note = f"{len(hits)} open {action} signal(s)"
            if other:
                note += f"; {len(other)} conflicting signal(s) lose to it (a veto beats a confirm)"
            return ThesisAdvice(symbol=symbol, intent=intent, verdict=action,  # type: ignore[arg-type]
                                as_of=stamp, signal_ids=tuple(sorted(str(p["signal_id"]) for p in hits)),
                                theses=tuple(sorted({t for t, _ in pairs})), eligible=self._gate_passed(pairs),
                                reason=note)
        return ThesisAdvice(symbol=symbol, intent=intent, verdict="none", as_of=stamp,
                            reason="no open signal speaks to this symbol and intent")


def record_advice(book: ThesisBook, advice: ThesisAdvice) -> None:
    """Write the advice to the ledger's ``thesis`` stream so it can be audited later. Phase 5 never reads it."""
    book.record_advice(advice.to_payload())
