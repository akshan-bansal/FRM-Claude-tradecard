"""A chart and a business-intelligence function for every meter on the desk's ATLAS tab.

Each of the 120 meters in ``OS-InvestmentIntelligenceDashboard/meter_catalog.csv`` is bound to one chart
kind and one BI family, chosen from what the meter is (its kind, its scale, whether it counts events):

=========  ==========  ======================================================================
family     chart       question it answers
=========  ==========  ======================================================================
level      line        where is it now, how far has it moved, what range did it cover
bounded    band        where does it sit on its scale, how close did it come to a limit
flow       step        how many in the window, at what rate, when was the last one
state      timeline    what state is it in, how often did it change, how long has it held
=========  ==========  ======================================================================

The figures come from journal series, never from beside them: every point carries a reference to the
journal row it was read from (``ref``), and a BI figure is computed from those points alone. A meter
no journal carries yet gets its chart and its BI function all the same, and they answer NO DATA with
the catalogue's reason: no zero, no placeholder, no estimate stands in for a reading.

Read-only: nothing here writes to ``state/`` or is imported by the trading path.
"""
from __future__ import annotations

import csv
import json
import math
import sqlite3
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FAMILIES: dict[str, tuple[str, str]] = {
    "level": ("line", "Where is it now, how far has it moved over the window, and what range did it cover?"),
    "bounded": ("band", "Where does it sit on its scale, how close did it come to its limit, and did it leave the scale?"),
    "flow": ("step", "How many happened in the window, at what rate, and when was the last one?"),
    "state": ("timeline", "What state is it in, how often did it change, and how long has it held?"),
}
CHARTS = tuple(sorted({chart for chart, _ in FAMILIES.values()}))

# Event counts that only grow: charted as a cumulative step, read as a flow over the window.
FLOW_IDS = frozenset({"022", "027", "039", "040", "081", "085", "086", "088", "089", "100", "115", "116"})

# Counts that rise and fall but hold between events (a queue): a level read, drawn as a held step, so the
# chart never shows a count of 1.5 between two moments when it was 1 and then 2.
HELD_IDS = frozenset({"084", "112"})

# Meters a journal carries today, and the exact column or rows they are read from.
EQUITY_JOURNAL = "paper_equity.csv"
FILLS_JOURNAL = "paper_fills.jsonl"
APPROVAL_JOURNAL = "approval.db"
EQUITY_METERS: dict[str, str] = {
    "001": "equity",
    "002": "cash",
    "003": "realized_pnl + unrealized_pnl",
    "006": "100 * positions_value / equity",
    "009": "100 * drawdown_pct",
    "010": "100 * equity / peak_equity",
}
APPROVAL_METERS: dict[str, str] = {
    "081": "intents issued (issued_at)",
    "084": "unexpired, unresolved intents",
    "085": "verdict ACCEPT (resolved_at)",
    "086": "verdict DECLINE (resolved_at)",
    "100": "resolved verdicts (resolved_at)",
    "112": "unexpired, unresolved intents",
}
FILL_METERS: dict[str, str] = {"088": "fills (fill_time)"}
JOURNALED = {**{k: f"{EQUITY_JOURNAL}:{v}" for k, v in EQUITY_METERS.items()},
             **{k: f"{APPROVAL_JOURNAL}:intents, {v}" for k, v in APPROVAL_METERS.items()},
             **{k: f"{FILLS_JOURNAL}:{v}" for k, v in FILL_METERS.items()}}


class JournalError(ValueError):
    """A journal row contradicts itself or cannot be read as the meter needs; reported, never smoothed."""


@dataclass(frozen=True)
class Binding:
    """The chart and BI function one meter is drawn and read with."""

    meter_id: str
    label: str
    group: str
    unit: str
    chart: str
    family: str
    question: str
    bounds: tuple[float, float] | None
    limit: float | None = None          # a configured limit the BI measures headroom against
    limit_label: str = ""
    source: str = ""                    # the journal and column, when a journal carries the meter

    def to_dict(self) -> dict[str, Any]:
        return {"meter": self.meter_id, "label": self.label, "group": self.group, "unit": self.unit,
                "chart": self.chart, "family": self.family, "question": self.question,
                "bounds": list(self.bounds) if self.bounds else None, "limit": self.limit,
                "limit_label": self.limit_label, "source": self.source}


@dataclass(frozen=True)
class Point:
    """One reading of a meter, with the journal row it came from."""

    t: datetime
    v: float | str
    ref: Mapping[str, Any] = field(default_factory=dict)

    def to_list(self) -> list[Any]:
        return [self.t.isoformat(), self.v, dict(self.ref)]


def limits_from_settings(settings: Any) -> dict[str, tuple[float, str]]:
    """Configured limits a meter's headroom is read against, in the meter's own unit."""
    out: dict[str, tuple[float, str]] = {}
    dd = getattr(settings, "max_drawdown_kill_switch", None)
    if isinstance(dd, (int, float)) and math.isfinite(dd):
        out["009"] = (100.0 * float(dd), "kill-switch drawdown")
    heat = getattr(settings, "portfolio_heat_cap", None)
    if isinstance(heat, (int, float)) and math.isfinite(heat):
        out["061"] = (100.0 * float(heat), "portfolio heat cap")
    ttl = getattr(settings, "card_ttl_seconds", None)
    if isinstance(ttl, (int, float)) and math.isfinite(ttl):
        out["098"] = (float(ttl), "card prompt TTL")
    return out


def bind(row: Mapping[str, Any], limits: Mapping[str, tuple[float, str]] | None = None) -> Binding:
    """The binding for one catalogue row (the shape ``desk_feed.catalog_rows`` returns)."""
    meter_id = str(row["id"])
    raw_bounds = row.get("bounds")
    bounds = (float(raw_bounds[0]), float(raw_bounds[1])) if raw_bounds else None
    if row.get("kind") == "status":
        family = "state"
    elif meter_id in FLOW_IDS:
        family = "flow"
    elif bounds is not None:
        family = "bounded"
    else:
        family = "level"
    chart, question = FAMILIES[family]
    if meter_id in HELD_IDS and family == "level":
        chart = "step"
    limit, limit_label = (limits or {}).get(meter_id, (None, ""))
    return Binding(meter_id=meter_id, label=str(row.get("label", "")), group=str(row.get("group", "")),
                   unit=str(row.get("unit", "")), chart=chart, family=family, question=question,
                   bounds=bounds, limit=limit, limit_label=limit_label, source=JOURNALED.get(meter_id, ""))


def bindings(rows: Iterable[Mapping[str, Any]],
             limits: Mapping[str, tuple[float, str]] | None = None) -> dict[str, Binding]:
    out: dict[str, Binding] = {}
    for row in rows:
        b = bind(row, limits)
        if b.meter_id in out:
            raise ValueError(f"meter {b.meter_id} is defined twice")
        out[b.meter_id] = b
    return out


# --------------------------------------------------------------------------------------------- #
# journal series                                                                                 #
# --------------------------------------------------------------------------------------------- #

def _stamp(raw: object, what: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError as exc:
        raise JournalError(f"{what}: unreadable timestamp {raw!r}") from exc
    if parsed.tzinfo is None:
        raise JournalError(f"{what}: timestamp without a zone: {raw!r}")
    return parsed.astimezone(UTC)


def _num(raw: object, what: str) -> float:
    try:
        out = float(str(raw))
    except ValueError as exc:
        raise JournalError(f"{what}: not a number: {raw!r}") from exc
    if not math.isfinite(out):
        raise JournalError(f"{what}: not finite")
    return out


def newest_session(state_dir: Path) -> str:
    path = state_dir / EQUITY_JOURNAL
    if not path.exists():
        return ""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return (rows[-1].get("session_id") or "") if rows else ""


def _equity_series(state_dir: Path, meter_id: str, session_id: str) -> list[Point]:
    path = state_dir / EQUITY_JOURNAL
    if not path.exists() or not session_id:
        return []
    points: list[Point] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row_no, row in enumerate(csv.DictReader(fh), start=1):
            if row.get("session_id") != session_id:
                continue
            what = f"{EQUITY_JOURNAL} row {row_no}"
            t = _stamp(row["ts"], what)
            equity, cash = _num(row["equity"], what), _num(row["cash"], what)
            positions = _num(row["positions_value"], what)
            if abs(equity - cash - positions) > max(0.02, abs(equity) * 1e-6):
                raise JournalError(f"{what}: equity {equity} does not reconcile with cash + positions")
            if meter_id == "001":
                v: float | None = equity
            elif meter_id == "002":
                v = cash
            elif meter_id == "003":
                v = _num(row["realized_pnl"], what) + _num(row["unrealized_pnl"], what)
            elif meter_id == "006":
                v = 100.0 * positions / equity if equity > 0 else None
            elif meter_id == "009":
                dd = _num(row["drawdown_pct"], what)
                if not 0.0 <= dd <= 1.0:
                    raise JournalError(f"{what}: drawdown_pct outside [0, 1]: {dd}")
                v = 100.0 * dd
            else:                                            # 010
                peak = _num(row["peak_equity"], what)
                v = 100.0 * equity / peak if peak > 0 else None
            if v is None:                                    # an undefined ratio is skipped, not zeroed
                continue
            points.append(Point(t, v, {"journal": EQUITY_JOURNAL, "row": row_no, "ts": row["ts"],
                                       "column": EQUITY_METERS[meter_id]}))
    points.sort(key=lambda p: p.t)
    return points


def _fill_series(state_dir: Path, session_id: str) -> list[Point]:
    path = state_dir / FILLS_JOURNAL
    if not path.exists() or not session_id:
        return []
    events: list[tuple[datetime, int, str]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue                          # a torn line is no fill, as the snapshot treats it
        if row.get("session_id") == session_id and row.get("fill_time"):
            events.append((_stamp(row["fill_time"], f"{FILLS_JOURNAL} line {line_no}"), line_no,
                           str(row["fill_time"])))
    events.sort()
    return [Point(t, float(n), {"journal": FILLS_JOURNAL, "line": line_no, "fill_time": raw})
            for n, (t, line_no, raw) in enumerate(events, start=1)]


def _approval_rows(db: Path) -> list[tuple[str, str, str, str | None, str | None]]:
    if not db.exists():
        return []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return [tuple(r) for r in conn.execute(
            "SELECT intent_id, issued_at, expires_at, resolved_at, verdict FROM intents")]
    finally:
        conn.close()


def _approval_series(state_dir: Path, meter_id: str, now: datetime) -> list[Point]:
    rows = _approval_rows(state_dir / APPROVAL_JOURNAL)
    if not rows:
        return []
    ref_base = {"journal": APPROVAL_JOURNAL, "table": "intents"}
    if meter_id in ("081", "085", "086", "100"):
        if meter_id == "081":
            events = [(_stamp(r[1], "issued_at"), r[0], "issued_at") for r in rows]
        else:
            wanted = {"085": ("ACCEPT",), "086": ("DECLINE",)}.get(meter_id)
            events = [(_stamp(r[3], "resolved_at"), r[0], "resolved_at") for r in rows
                      if r[3] is not None and r[4] is not None and (wanted is None or r[4] in wanted)]
        events.sort()
        return [Point(t, float(n), {**ref_base, "intent_id": key, "column": col})
                for n, (t, key, col) in enumerate(events, start=1)]
    # 084, 112: prompts waiting at each moment the queue changed, up to now.
    spans = []
    for intent_id, issued, expires, resolved, verdict in rows:
        start, end = _stamp(issued, "issued_at"), _stamp(expires, "expires_at")
        if resolved is not None and verdict is not None:
            end = min(end, _stamp(resolved, "resolved_at"))
        spans.append((start, end, intent_id))
    moments = sorted({s for s, _, _ in spans} | {e for _, e, _ in spans if e <= now})
    points = []
    for t in moments:
        if t > now:
            continue
        waiting = sorted(i for s, e, i in spans if s <= t < e)
        points.append(Point(t, float(len(waiting)), {**ref_base, "waiting": waiting,
                                                      "column": "issued_at, expires_at, resolved_at"}))
    return points


def journal_series(state_dir: Path, meter_id: str, *, session_id: str | None = None,
                   now: datetime | None = None) -> list[Point] | None:
    """The meter's readings from the journals, oldest first; None when no journal carries the meter."""
    state_dir = Path(state_dir)
    now = now or datetime.now(UTC)
    if meter_id in EQUITY_METERS:
        return _equity_series(state_dir, meter_id, session_id or newest_session(state_dir))
    if meter_id in FILL_METERS:
        return _fill_series(state_dir, session_id or newest_session(state_dir))
    if meter_id in APPROVAL_METERS:
        return _approval_series(state_dir, meter_id, now)
    return None


# --------------------------------------------------------------------------------------------- #
# BI functions                                                                                   #
# --------------------------------------------------------------------------------------------- #

def _kpi(key: str, label: str, value: Any, unit: str, how: str, at: datetime | None = None) -> dict[str, Any]:
    out = {"key": key, "label": label, "value": value, "unit": unit, "how": how}
    if at is not None:
        out["at"] = at.isoformat()
    return out


def _numeric(points: Sequence[Point]) -> list[Point]:
    return [p for p in points if isinstance(p.v, (int, float)) and not isinstance(p.v, bool)]


def _level(b: Binding, pts: Sequence[Point]) -> list[dict[str, Any]]:
    pts = _numeric(pts)
    if not pts:
        return []
    vals = [float(p.v) for p in pts]
    last = pts[-1]
    out = [_kpi("latest", "Latest", vals[-1], b.unit, "the newest reading in the window", last.t)]
    if len(pts) >= 2:
        change = vals[-1] - vals[0]
        out.append(_kpi("change", "Change", change, b.unit if b.unit != "%" else "pp",
                        f"latest minus first of {len(pts)} readings"))
        if b.unit != "%" and vals[0] != 0:
            out.append(_kpi("change_pct", "Relative change", 100.0 * change / abs(vals[0]), "%",
                            "change over the first reading's size"))
        hi_i = max(range(len(vals)), key=vals.__getitem__)
        lo_i = min(range(len(vals)), key=vals.__getitem__)
        out.append(_kpi("high", "High", vals[hi_i], b.unit, "largest reading in the window", pts[hi_i].t))
        out.append(_kpi("low", "Low", vals[lo_i], b.unit, "smallest reading in the window", pts[lo_i].t))
        out.append(_kpi("mean", "Mean", statistics.fmean(vals), b.unit, f"mean of {len(vals)} readings"))
        peak, fall, fall_at = vals[0], 0.0, None
        for p, v in zip(pts, vals, strict=True):
            peak = max(peak, v)
            if peak - v > fall:
                fall, fall_at = peak - v, p.t
        out.append(_kpi("largest_fall", "Largest fall from a high", fall, b.unit if b.unit != "%" else "pp",
                        "deepest drop below the running high", fall_at))
    return out


def _bounded(b: Binding, pts: Sequence[Point]) -> list[dict[str, Any]]:
    out = _level(b, pts)
    nums = _numeric(pts)
    if not nums or b.bounds is None:
        return out
    lo, hi = b.bounds
    latest = float(nums[-1].v)
    out.insert(1, _kpi("position", "Position on scale", 100.0 * (latest - lo) / (hi - lo), "%",
                       f"latest reading's place between {lo:g} and {hi:g}"))
    out.append(_kpi("outside", "Readings off scale", sum(1 for p in nums if not lo <= float(p.v) <= hi),
                    "readings", f"readings below {lo:g} or above {hi:g}"))
    if b.limit is not None:
        out.append(_kpi("headroom", f"Headroom to {b.limit_label}", b.limit - latest, b.unit if b.unit != "%" else "pp",
                        f"{b.limit:g} minus the latest reading"))
    return out


def _flow(b: Binding, pts: Sequence[Point], before: float, span_s: float | None) -> list[dict[str, Any]]:
    nums = _numeric(pts)
    if not nums:
        return []
    total = float(nums[-1].v)
    added = total - before
    out = [_kpi("total", "Total to date", total, b.unit or "count", "cumulative count at the newest event", nums[-1].t),
           _kpi("added", "In the window", added, b.unit or "count", "newest cumulative count minus the count before the window")]
    if span_s and span_s > 0:
        out.append(_kpi("per_hour", "Per hour", added / (span_s / 3600.0), f"{b.unit or 'count'}/h",
                        "events in the window over the window's length"))
    out.append(_kpi("last_at", "Last event", nums[-1].t.isoformat(), "time", "time of the newest event", nums[-1].t))
    return out


def _state(b: Binding, pts: Sequence[Point], until: datetime) -> list[dict[str, Any]]:
    if not pts:
        return []
    states = [str(p.v) for p in pts]
    changes = [i for i in range(1, len(states)) if states[i] != states[i - 1]]
    since = pts[changes[-1]].t if changes else pts[0].t
    seen: dict[str, int] = {}
    for s in states:
        seen[s] = seen.get(s, 0) + 1
    return [_kpi("latest", "State", states[-1], "state", "the newest reading", pts[-1].t),
            _kpi("changes", "Changes", len(changes), "changes", "transitions between consecutive readings"),
            _kpi("states", "States seen", seen, "readings", "readings per state"),
            _kpi("held_s", "Held for", (until - since).total_seconds(), "s", "time since the last change", since)]


def analyse(b: Binding, points: Sequence[Point] | None, *, since: datetime | None = None,
            until: datetime | None = None, reason: str = "", max_points: int = 600) -> dict[str, Any]:
    """The meter's chart and BI figures over [since, until]. No points, no figures."""
    until = until or datetime.now(UTC)
    window = {"since": since.isoformat() if since else None, "until": until.isoformat()}
    base: dict[str, Any] = {**b.to_dict(), "window": window}
    if points is None:
        return {**base, "status": "NO DATA", "n": 0, "kpis": [], "points": [], "shown": 0,
                "reason": reason or "No journal carries this meter yet."}
    inside = [p for p in points if (since is None or p.t >= since) and p.t <= until]
    if not inside:
        return {**base, "status": "NO DATA", "n": 0, "kpis": [], "points": [], "shown": 0,
                "reason": "The journal has no reading of this meter in the window."}
    if b.family == "flow":
        before_pts = [p for p in points if since is not None and p.t < since]
        before = float(before_pts[-1].v) if before_pts else 0.0
        span = (until - (since or inside[0].t)).total_seconds()     # the window, or first reading to now
        kpis = _flow(b, inside, before, span)
    elif b.family == "state":
        kpis = _state(b, inside, until)
    elif b.family == "bounded":
        kpis = _bounded(b, inside)
    else:
        kpis = _level(b, inside)
    shown = inside
    if len(inside) > max_points:          # the figures above use every reading; the chart a thinned set
        step = math.ceil(len(inside) / max_points)
        shown = inside[::step]
        if shown[-1] is not inside[-1]:
            shown = [*shown, inside[-1]]
    return {**base, "status": "OBSERVED", "n": len(inside), "kpis": kpis,
            "points": [p.to_list() for p in shown], "shown": len(shown), "reason": ""}


def meter_report(b: Binding, state_dir: Path | None, *, session_id: str | None = None,
                 since: datetime | None = None, until: datetime | None = None,
                 support: str = "", now: datetime | None = None, max_points: int = 600) -> dict[str, Any]:
    """One meter's chart and BI over the journals in ``state_dir`` (None: no journals to read)."""
    now = now or datetime.now(UTC)
    if state_dir is None:
        return analyse(b, None, since=since, until=until or now, max_points=max_points,
                       reason="No state directory, so no journals to read.")
    pts = journal_series(state_dir, b.meter_id, session_id=session_id, now=now)
    reason = "" if pts is not None else (f"No journal carries this meter yet ({support})." if support
                                         else "No journal carries this meter yet.")
    return analyse(b, pts, since=since, until=until or now, reason=reason, max_points=max_points)
