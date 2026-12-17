"""One object for which entry/exit legs run on a strategy (signal-system plan, Phase 0.3).

Today the legs are switched by three run-wide flags and three ``*_exempt`` name lists, which are
read separately in the live loop. ``SignalPolicy`` states the same decision in one place per
strategy so it can be shown at boot and recorded with an intent, and so a calibrated table
(Phase 3) has somewhere to land.

**This resolver reproduces the current flags and nothing else.** Every ``source`` is ``"flags"``:
there is no calibrated ``SIGNAL_POLICY`` table, because the walk-forward evidence it needs (pinned
parameters, realistic and 2x costs, the family baskets) has not been run. The live loop still
reads the flag sets directly; this object is a description of them, pinned equal by a test, not a
second switch.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

#: Families the plan calls "trend". V4 (oversold pullback) is a trend-pullback leg only.
LEG_NAMES: tuple[str, ...] = ("profit_lock", "candle_exit", "overbought_exit", "oversold_entry")


@dataclass(frozen=True)
class SignalPolicy:
    strategy: str
    family: str
    profit_lock: bool
    candle_exit: bool
    overbought_exit: bool
    oversold_entry: bool
    source: str = "flags"

    @property
    def legs(self) -> tuple[str, ...]:
        """The legs that run on this strategy, in a fixed order."""
        return tuple(leg for leg in LEG_NAMES if getattr(self, leg))

    def to_payload(self) -> dict[str, object]:
        return {**asdict(self), "legs": list(self.legs)}

    def describe(self) -> str:
        return f"{self.strategy} [{self.family}]: {', '.join(self.legs) or 'strategy exit only'}"


def resolve_policy(
    strategy: str, *,
    profit_lock: bool = False, profit_lock_exempt: Iterable[str] = (),
    candle_exit: bool = False, candle_exit_exempt: Iterable[str] = (),
    overbought_exit: bool = False, overbought_exit_exempt: Iterable[str] = (),
    oversold_entry: bool = False, oversold_entry_only: Iterable[str] = (),
) -> SignalPolicy:
    """The legs the current flags give ``strategy``. Mirrors ``LiveMonitor``'s own tests exactly:
    an exit leg runs when it is on and the strategy is not exempt; V4 runs when it is on and the
    strategy is named in ``oversold_entry_only``."""
    from ..scoring.selection import (
        family_of,  # lazy: scoring imports strategies, which import signals
    )
    return SignalPolicy(
        strategy=strategy, family=family_of(strategy),
        profit_lock=profit_lock and strategy not in set(profit_lock_exempt),
        candle_exit=candle_exit and strategy not in set(candle_exit_exempt),
        overbought_exit=overbought_exit and strategy not in set(overbought_exit_exempt),
        oversold_entry=oversold_entry and strategy in set(oversold_entry_only),
    )


def resolve_policies(strategies: Iterable[str], **flags: object) -> dict[str, SignalPolicy]:
    """``resolve_policy`` for each distinct strategy name, in first-seen order."""
    return {name: resolve_policy(name, **flags) for name in dict.fromkeys(strategies)}  # type: ignore[arg-type]
