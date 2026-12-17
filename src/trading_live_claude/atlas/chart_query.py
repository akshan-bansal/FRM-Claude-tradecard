"""Plain words to a chart: "drawdown over the last 6 hours", "accepted vs declined today", "meter 88".

``parse`` reads a request into a ``ChartQuery`` (which meters, which window, which figure) and refuses
what it cannot read: an unknown meter, or a word that names several, comes back as ``QueryRefused``
with the candidates, never as a guessed chart. ``run`` draws the query from the journals through each
meter's own BI function (``meter_bi``), so a chart asked for in words and the meter's own panel agree.

Deterministic and local: no model, no network. Read-only.
"""
from __future__ import annotations

import difflib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from trading_live_claude.atlas.meter_bi import Binding, meter_report

MAX_METERS = 10
OVERLAY_MAX = 4          # past four series, or across units, the answer is small multiples, never a 2nd axis

# Words people use for a meter that are not its catalogue label.
SYNONYMS: dict[str, str] = {
    "net asset value": "001", "equity": "001", "nav": "001", "book value": "001",
    "cash balance": "002", "pnl": "003", "p and l": "003", "profit and loss": "003", "profit": "003",
    "net exposure": "006", "exposure": "006", "dd": "009", "draw down": "009",
    "recovery from peak": "010", "equity to peak": "010",
    "intents": "081", "intents issued": "081", "prompts issued": "081",
    "prompts waiting": "084", "pending prompts": "084", "pending": "084", "awaiting review": "084",
    "accepted": "085", "accepts": "085", "approvals": "085", "approved": "085",
    "declined": "086", "declines": "086", "refused by the card": "086",
    "fills": "088", "filled orders": "088", "executions": "088",
    "rejects": "089", "rejections": "089", "gate rejections": "089",
    "kill switch": "070", "killswitch": "070", "halt": "070",
    "verdicts": "100", "passbook records": "100", "approval queue": "112",
}

VERBS = re.compile(r"^\s*(please\s+)?(show|plot|chart|graph|draw|display|give|get|list|render|compare|"
                   r"what(?:'s| is| was| were)?|how(?:'s| is| has| did)?(?! many| much))\b(\s+me)?(\s+the)?"
                   r"(?!\s*(?:and\b|vs\b|versus\b|,|$))", re.I)      # "display and cpu" names two meters
FILLER = {"the", "a", "an", "of", "for", "me", "my", "our", "chart", "graph", "plot", "show", "please",
          "over", "in", "during", "on", "at", "to", "is", "was", "were", "has", "have", "been", "it",
          "this", "that", "and", "vs", "versus", "with", "against", "by", "from", "per", "as", "meter",
          "meters", "value", "values", "reading", "readings", "series", "time", "trend", "what", "how",
          "much", "many", "did", "do", "does", "go", "went", "gone", "doing", "number", "count", "total",
          "average", "avg", "mean", "max", "maximum", "min", "minimum", "highest", "lowest", "peak",
          "latest", "current", "now", "change", "changed", "move", "moved", "delta", "sum", "since",
          "last", "past", "previous", "hours", "hour", "minutes", "minute", "days", "day", "weeks", "week",
          "today", "yesterday", "all", "whole", "session", "entire", "line", "bar", "bars", "step", "table",
          "timeline", "chart.", "please.", "rate", "hourly", "tell", "see", "view", "look", "between", "up",
          "down", "far", "high", "low", "where", "stand", "standing", "same", "so", "far.", "kpi", "kpis",
          "figure", "figures", "dashboard", "us", "i", "want", "need", "would", "like", "can", "you", "get",
          "give", "display", "draw", "list", "render", "compare", "h", "hr", "hrs", "m", "mins",
          "d", "wk", "wks", "w", "and/or", "&", "+"}

AGGS: list[tuple[str, re.Pattern[str]]] = [
    ("mean", re.compile(r"\b(average|avg|mean)\b", re.I)),
    ("max", re.compile(r"\b(max|maximum|highest|peak|high)\b", re.I)),
    ("min", re.compile(r"\b(min|minimum|lowest|low)\b", re.I)),
    ("added", re.compile(r"\b(how many|number of|count of|total|sum)\b", re.I)),
    ("per_hour", re.compile(r"\b(per hour|hourly|rate)\b", re.I)),
    ("change", re.compile(r"\b(change|changed|delta|move|moved|how far)\b", re.I)),
    ("latest", re.compile(r"\b(latest|current|right now|now)\b", re.I)),
]
RESERVED = {"rate", "change", "total", "count", "high", "low", "peak", "mean", "move", "delta", "sum"}
CHART_WORDS = {"line": "line", "step": "step", "timeline": "timeline", "table": "table", "band": "band"}
UNITS_S = {"minute": 60, "min": 60, "mins": 60, "m": 60, "hour": 3600, "hr": 3600, "hrs": 3600, "h": 3600,
           "day": 86400, "d": 86400, "week": 604800, "wk": 604800, "wks": 604800, "w": 604800}


class QueryRefused(ValueError):
    """The request could not be read as a chart. ``candidates`` lists meters it might have meant."""

    def __init__(self, reason: str, candidates: Sequence[Mapping[str, str]] = ()):
        super().__init__(reason)
        self.reason = reason
        self.candidates = list(candidates)

    def to_dict(self) -> dict[str, Any]:
        return {"refused": self.reason, "candidates": self.candidates}


@dataclass(frozen=True)
class ChartQuery:
    text: str
    meters: tuple[str, ...]
    since: datetime | None
    until: datetime
    window: str                       # how the window was read, in words
    window_s: float | None
    agg: str | None
    chart: str | None
    matched: tuple[str, ...] = field(default=())     # the words each meter was read from

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "meters": list(self.meters), "since": self.since.isoformat() if self.since else None,
                "until": self.until.isoformat(), "window": self.window, "window_s": self.window_s,
                "agg": self.agg, "chart": self.chart, "matched": list(self.matched)}


def _norm(text: str) -> str:
    text = text.lower().replace("&", " and ").replace("p&l", "pnl")
    text = re.sub(r"[“”\"'`]", "", text)
    text = re.sub(r"[^\w%#./:+-]+", " ", text)
    return " ".join(text.split())


def _window(text: str, now: datetime) -> tuple[datetime | None, str, float | None, str]:
    """(since, words, seconds, the text with the window phrase removed)."""
    t = text
    m = re.search(r"\b(?:last|past|previous|over the last|in the last|within the last)\s+(\d+(?:\.\d+)?)?\s*"
                  r"(minutes?|mins?|m|hours?|hrs?|h|days?|d|weeks?|wks?|w)\b", t)
    if not m:
        m = re.search(r"\b(\d+(?:\.\d+)?)\s*(minutes?|mins?|m|hours?|hrs?|h|days?|d|weeks?|wks?|w)\b", t)
    if m:
        n = float(m.group(1)) if m.group(1) else 1.0
        unit = m.group(2).rstrip("s") if m.group(2) not in ("hrs", "mins", "wks") else m.group(2)
        secs = n * UNITS_S.get(unit, UNITS_S.get(unit.rstrip("s"), 0))
        if secs <= 0:
            raise QueryRefused(f"cannot read the window {m.group(0)!r}")
        word = {60: "minute", 3600: "hour", 86400: "day", 604800: "week"}[UNITS_S.get(unit, UNITS_S.get(unit.rstrip("s"), 0))]
        label = f"last {n:g} {word}{'' if n == 1 else 's'}"
        return now - timedelta(seconds=secs), label, secs, t[:m.start()] + " " + t[m.end():]
    m = re.search(r"\btoday\b", t)
    if m:
        start = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        return start, "today (UTC)", (now - start).total_seconds(), t[:m.start()] + " " + t[m.end():]
    m = re.search(r"\byesterday\b", t)
    if m:
        start = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
        return start, "since the start of yesterday (UTC)", (now - start).total_seconds(), t[:m.start()] + " " + t[m.end():]
    m = re.search(r"\bsince\s+(\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2}(?::\d{2})?)?)", t)
    if m:
        raw = m.group(1).replace(" ", "t").upper()
        try:
            start = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise QueryRefused(f"cannot read the date {m.group(1)!r}") from exc
        start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
        if start > now:
            raise QueryRefused(f"{m.group(1)} is in the future")
        return start, f"since {m.group(1)} (UTC)", (now - start).total_seconds(), t[:m.start()] + " " + t[m.end():]
    m = re.search(r"\b(all time|whole session|entire session|all readings|everything)\b", t)
    if m:
        return None, "every reading", None, t[:m.start()] + " " + t[m.end():]
    return None, "every reading", None, t


def _meter_phrases(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    """phrase -> meter ids it names. Labels, labels without a trailing s, and the synonyms."""
    phrases: dict[str, set[str]] = {}
    for r in rows:
        label = _norm(str(r["label"]))
        singular = label[:-1] if len(label) > 3 and label.endswith("s") else label
        for p in {label, singular}:
            if p == label or p not in RESERVED:      # "rate" asks for a rate; it does not name "Rates"
                phrases.setdefault(p, set()).add(str(r["id"]))
    ids = {str(r["id"]) for r in rows}
    for phrase, meter in SYNONYMS.items():
        if meter in ids:
            phrases.setdefault(_norm(phrase), set()).add(meter)
    return phrases


def _groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in rows:
        out.setdefault(_norm(str(r["group"])), []).append(str(r["id"]))
    return out


def _candidates(word: str, rows: Sequence[Mapping[str, Any]], limit: int = 5) -> list[dict[str, str]]:
    labels = {_norm(str(r["label"])): r for r in rows}
    near = difflib.get_close_matches(word, list(labels) + list(SYNONYMS), n=limit, cutoff=0.6)
    out, seen = [], set()
    for n in near:
        r = labels.get(n)
        mid = str(r["id"]) if r else SYNONYMS.get(n, "")
        if mid and mid not in seen:
            seen.add(mid)
            row = next((x for x in rows if str(x["id"]) == mid), None)
            if row:
                out.append({"meter": mid, "label": str(row["label"]), "group": str(row["group"])})
    return out


def parse(text: str, rows: Sequence[Mapping[str, Any]], *, now: datetime | None = None) -> ChartQuery:
    """Read a request. Raises ``QueryRefused`` rather than guess."""
    now = now or datetime.now(UTC)
    if not isinstance(text, str) or not text.strip():
        raise QueryRefused("say which meter to chart, e.g. 'drawdown over the last 6 hours'")
    if len(text) > 300:
        raise QueryRefused("the request is longer than 300 characters")
    if not rows:                   # no catalogue on this host: nothing can be named, so refuse plainly
        raise QueryRefused("this host has no meter catalogue, so no meter can be charted")
    stripped = VERBS.sub(" ", text, count=1)
    try:
        return _parse(text, stripped, rows, now)
    except QueryRefused:
        if stripped == text:
            raise
        try:                       # the verb was a meter's name: "display" is meter 108 as well as a verb
            return _parse(text, text, rows, now)
        except QueryRefused:
            pass
        raise


def _parse(text: str, body: str, rows: Sequence[Mapping[str, Any]], now: datetime) -> ChartQuery:
    ids = {str(r["id"]) for r in rows}
    t = _norm(body)
    since, window_words, window_s, t = _window(t, now)

    found: dict[str, tuple[int, str]] = {}            # meter -> (where it was first named, the words)

    def add(mid: str, at: int, words: str) -> None:
        if mid not in found or at < found[mid][0]:
            found[mid] = (at, words)

    def blank(m: re.Match[str]) -> str:               # same length, so later positions stay put
        return " " * len(m.group(0))

    # 1. explicit ids: "meter 9", "#009", "m088", "088"
    def take_id(m: re.Match[str]) -> str:
        mid = f"{int(m.group(1)):03d}"
        if mid not in ids:
            raise QueryRefused(f"there is no meter {mid}; the atlas numbers them 001 to {max(ids)}")
        add(mid, m.start() * 1000, m.group(0).strip())
        return blank(m)
    t = re.sub(r"(?:\bmeters?\s+|#|\bm)(\d{1,3})\b", take_id, t)
    t = re.sub(r"(?<![\w.])(\d{3})(?![\w.%])", take_id, t)

    # 2. groups named in full: "risk controls", "execution"
    for group, members in sorted(_groups(rows).items(), key=lambda kv: -len(kv[0])):
        rx = re.compile(rf"(?<!\w){re.escape(group)}(?!\w)")
        hit = rx.search(t)
        if hit and len(group) > 3:
            for k, mid in enumerate(members):
                add(mid, hit.start() * 1000 + k, group)     # a group's meters in catalogue order
            t = rx.sub(blank, t)

    # 3. labels and synonyms, longest phrase first so "trade risk" is not read as "trades"
    phrases = _meter_phrases(rows)
    for phrase in sorted(phrases, key=len, reverse=True):
        if not phrase:
            continue
        rx = re.compile(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])")
        hit = rx.search(t)
        if not hit:
            continue
        named = sorted(phrases[phrase])
        if len(named) > 1:
            cands = [{"meter": mid, "label": str(r["label"]), "group": str(r["group"])}
                     for r in rows for mid in named if str(r["id"]) == mid]
            raise QueryRefused(f"{phrase!r} names {len(named)} meters; say which", cands)
        add(named[0], hit.start() * 1000, phrase)
        t = rx.sub(blank, t)

    order = sorted(found.items(), key=lambda kv: kv[1][0])     # in the order the request named them
    meters = [mid for mid, _ in order]
    matched = [words for _, (_, words) in order]

    # What is left once the meters are taken out says which figure and chart: "win rate" names a meter,
    # it does not ask for a rate.
    agg = next((name for name, rx in AGGS if rx.search(t)), None)
    chart = next((CHART_WORDS[w] for w in re.findall(r"\b(line|step|timeline|table|band)\b", t)), None)
    leftover = [w for w in re.findall(r"[a-z][a-z0-9%-]*", t) if w not in FILLER and len(w) > 1]
    if not meters:
        word = " ".join(leftover) or text.strip()
        raise QueryRefused(f"no meter is called {word!r}", _candidates(word, rows))
    if leftover:
        raise QueryRefused(f"read {', '.join(matched)} but not {' '.join(leftover)!r}; "
                           "name every meter, or drop the words that are not one",
                           _candidates(" ".join(leftover), rows))
    if len(meters) > MAX_METERS:
        raise QueryRefused(f"{len(meters)} meters in one chart is more than {MAX_METERS}; name fewer")
    return ChartQuery(text=text, meters=tuple(meters), since=since, until=now, window=window_words,
                      window_s=window_s, agg=agg, chart=chart, matched=tuple(matched))


def _figure(report: Mapping[str, Any], agg: str | None) -> dict[str, Any] | None:
    """The one figure the request asked for, picked from the meter's own BI figures."""
    if agg is None or report.get("status") != "OBSERVED":
        return None
    kpis = {k["key"]: k for k in report["kpis"]}
    key = {"mean": "mean", "max": "high", "min": "low", "added": "added", "per_hour": "per_hour",
           "change": "change", "latest": "latest"}[agg]
    if report["family"] == "flow" and agg in ("mean", "max", "min", "change"):
        key = {"change": "added"}.get(agg, key)
    if report["family"] in ("level", "bounded") and agg == "added":
        key = "change"
    return kpis.get(key)


def run(q: ChartQuery, rows: Sequence[Mapping[str, Any]], bindings: Mapping[str, Binding],
        state_dir: Path | None, *, session_id: str | None = None) -> dict[str, Any]:
    """Draw a parsed query from the journals: one series per meter, through that meter's BI function."""
    support = {str(r["id"]): str(r.get("support", "")) for r in rows}
    series = [meter_report(bindings[mid], state_dir, session_id=session_id, since=q.since, until=q.until,
                           support=support.get(mid, ""), now=q.until)
              for mid in q.meters]
    for s in series:
        s["figure"] = _figure(s, q.agg)
    units = {s["unit"] for s in series}
    charts = {s["chart"] for s in series}
    layout = "overlay" if len(series) <= OVERLAY_MAX and len(units) == 1 and len(charts) == 1 else "multiples"
    if q.chart == "table":
        layout = "table"
    notes = []
    if q.agg and any(s["figure"] is None and s["status"] == "OBSERVED" for s in series):
        notes.append(f"'{q.agg}' is not a figure every meter here has; those show their own figures only.")
    missing = [s["meter"] for s in series if s["status"] != "OBSERVED"]
    if missing:
        notes.append(f"No readings for {', '.join(missing)} in this window: drawn empty, not as zero.")
    return {"query": q.to_dict(), "layout": layout, "series": series, "notes": notes}
