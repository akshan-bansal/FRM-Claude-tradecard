"""Prometheus exposition for the WebHUD's ``GET /metrics``.

The text format (0.0.4) written by hand: no client library to pin, a handful of gauges. What it covers
is the approval queue and the state directory the trading processes share. Host figures (CPU, memory,
disk, temperature) come from node_exporter, not from here, so no series is exported twice.

Read-only by construction: every value is read from the store, the registry or a file's existence and
mtime. Nothing here writes, and the kill-switch gauges report the sentinels, they never touch them.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ..risk.equity_watch import EquityWatch
from ..risk.kill_switch import KillSwitch

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# Journals whose freshness says whether a runner is still writing. Age, not content: the values in
# them are the desk's business (and its auth), not a scrape target's.
JOURNALS = ("paper_equity.csv", EquityWatch.FILENAME)

Sample = tuple[dict[str, str], float]


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _family(name: str, help_text: str, samples: Iterable[Sample]) -> list[str]:
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
    for labels, value in samples:
        body = ",".join(f'{k}="{_escape(v)}"' for k, v in sorted(labels.items()))
        lines.append(f"{name}{{{body}}} {_number(value)}" if body else f"{name} {_number(value)}")
    return lines


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("trading-live-claude")
    except Exception:            # running from a source tree without an installed distribution
        return "unknown"


def exposition(
    *,
    store: Any,
    registry: Any,
    state_dir: Path | None,
    spec_version: str,
    started_at: float,
    now: Callable[[], float] = time.time,
) -> str:
    out: list[str] = []
    out += _family("tradecard_build_info", "WebHUD build: package version and wire spec version.",
                   [({"version": _version(), "spec_version": spec_version}, 1)])
    out += _family("tradecard_start_time_seconds", "When this WebHUD started, unix seconds.",
                   [({}, round(started_at, 3))])
    out += _family("tradecard_prompts_pending", "Approval prompts waiting for a card decision.",
                   [({}, len(store.pending()))])
    out += _family("tradecard_cards_registered", "Cards with a registered public key.",
                   [({}, len(registry.card_ids()))])
    if state_dir is not None:
        state = Path(state_dir)
        out += _family("tradecard_state_dir_present",
                       "1 if the shared state directory exists. 0 means every gauge below is blind.",
                       [({}, 1 if state.is_dir() else 0)])
        out += _family(
            "tradecard_kill_switch_engaged",
            "1 while a kill-switch sentinel exists: book=money is HALTED, book=paper is HALTED_PAPER.",
            [({"book": "money"}, 1 if (state / KillSwitch.SENTINEL_NAME).exists() else 0),
             ({"book": "paper"}, 1 if (state / KillSwitch.PAPER_SENTINEL_NAME).exists() else 0)])
        ages: list[Sample] = []
        t = now()
        for name in JOURNALS:
            path = state / name
            if path.is_file():
                ages.append(({"journal": name}, round(max(t - path.stat().st_mtime, 0.0), 3)))
        ledgers = sorted((state / "ledger").glob("*.jsonl")) if (state / "ledger").is_dir() else []
        if ledgers:
            newest = max(p.stat().st_mtime for p in ledgers)
            ages.append(({"journal": "ledger"}, round(max(t - newest, 0.0), 3)))
        if ages:
            out += _family("tradecard_journal_age_seconds",
                           "Seconds since the journal was last written. Absent: the journal does not exist.",
                           ages)
    return "\n".join(out) + "\n"
