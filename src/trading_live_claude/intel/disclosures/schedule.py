"""Run a scan on an interval, in the foreground, until stopped.

Alerts only: this calls the same one-shot scan the operator can run by hand, and nothing else. A scan that
raises is logged and the loop carries on, because one bad cycle (a network drop, a changed page) must not end
a watch that is meant to run for days. Stop it with Ctrl-C. It is not a daemon: it starts no process, writes
no pidfile and survives nothing the terminal does not.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ...logging_setup import get_logger

log = get_logger(__name__)

MIN_INTERVAL_MINUTES = 5     # the SEC allows 10 requests a second, but a Form 4 feed does not move faster than this


@dataclass
class WatchSummary:
    cycles: int = 0
    failed_cycles: int = 0
    observed: int = 0
    alerted: int = 0
    errors: list[str] = field(default_factory=list)


def watch(
    cycle: Callable[[], tuple[int, int, list[str]]],
    *,
    interval_minutes: float,
    max_cycles: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    report: Callable[[int, int, int, list[str]], None] = lambda *_: None,
) -> WatchSummary:
    """Call ``cycle`` (returns observed, alerted, errors), wait, and repeat; ``max_cycles`` None means until Ctrl-C."""
    if interval_minutes < MIN_INTERVAL_MINUTES:
        raise ValueError(f"interval must be at least {MIN_INTERVAL_MINUTES} minutes")
    out = WatchSummary()
    try:
        while max_cycles is None or out.cycles < max_cycles:
            out.cycles += 1
            try:
                observed, alerted, errors = cycle()
            except Exception as e:     # one bad cycle must not end the watch
                out.failed_cycles += 1
                out.errors.append(str(e))
                log.warning("disclosures.watch.cycle_failed", cycle=out.cycles, error=str(e))
                observed, alerted, errors = 0, 0, [f"cycle failed: {e}"]
            out.observed += observed
            out.alerted += alerted
            out.errors.extend(errors)
            report(out.cycles, observed, alerted, errors)
            if max_cycles is not None and out.cycles >= max_cycles:
                break
            sleep(interval_minutes * 60)
    except KeyboardInterrupt:
        pass
    return out
