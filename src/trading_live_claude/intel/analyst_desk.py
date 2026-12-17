"""The AI analyst paper desk: research theses that analysts file, and what became of them.

An analyst is a Claude session (or a person) using the equity-research skills. It files a *thesis*: a position,
a one-or-two sentence statement, three to five pillars with what each is expected to show, three to five risks that
would invalidate it, catalysts, a target, a stop trigger, and its sources. Later it logs *updates*: a dated data
point, what it does to the thesis, the action it implies and the conviction it leaves. Both are rows in the
hash-chained ledger, stream ``thesis``, so a filing cannot be quietly rewritten after the outcome is known.

**Nothing here acts.** This module reads and writes only that stream. No order, gate, router or runner reads it,
and an ``action`` on an update is a statement of the analyst's view, never an instruction: any order the desk
wants still goes through the Router, the risk gates and the card, on paper. ``intent_ids`` only *link* a thesis
to intents that already exist, so a reader can see what the card decided about them.

Everything a reader sees besides the rows themselves (the scorecard, status, flags, the roster, the catalyst
calendar) is derived from the rows by :func:`build_view`, never stored, so it cannot drift from them. A pillar
that no update has touched reads ``pending``; a desk with no filings is shown empty, not with specimens.
The framing is research, not advice: the text describes an analyst's observed reading of a company.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..audit.ledger import Ledger, canonical_json, read_stream, verify_chain
from ..config.settings import get_settings

LEDGER_STREAM = "thesis"            # shared with the shadow book; rows are told apart by event
MODE = "research"
FILED = "THESIS_FILED"
UPDATED = "THESIS_UPDATED"
DESK_EVENTS = (FILED, UPDATED)
VIEW_VERSION = "analysts.v1"
FRAMING = ("Research by the analyst named on each row, describing an observed reading of a company. "
           "Not advice, and nothing here places, approves or sizes an order.")

Position = Literal["long", "short", "watch"]
Conviction = Literal["high", "medium", "low"]
Action = Literal["no_change", "increase", "trim", "exit"]
Impact = Literal["strengthens", "weakens", "neutral"]
PillarStatus = Literal["pending", "on_track", "behind", "broken"]
Trend = Literal["watch", "improving", "stable", "concerning"]
Outcome = Literal["confirmed", "falsified", "inconclusive"]
CatalystImpact = Literal["positive", "negative", "uncertain"]

Day = date                          # a field named ``date`` would shadow the type inside its own class
_HANDLE = r"^[a-z0-9][a-z0-9._-]{1,39}$"
_SYMBOL = r"^[A-Z0-9][A-Z0-9.\-]{0,11}$"
_THESIS_ID = r"^th_[0-9a-f]{12}$"
_CONVICTION_RANK = {"low": 0, "medium": 1, "high": 2}


class DeskError(ValueError):
    """A filing or update the desk refuses, in words the analyst can act on."""


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Pillar(_M):
    name: str = Field(min_length=3, max_length=80)
    expectation: str = Field(min_length=3, max_length=200, description="What this pillar should show if the thesis holds")


class Catalyst(_M):
    date: Day
    event: str = Field(min_length=3, max_length=160)
    expected_impact: CatalystImpact = "uncertain"
    notes: str = Field(default="", max_length=200)


def _unique(values: Sequence[str], what: str) -> None:
    seen = {v.casefold() for v in values}
    if len(seen) != len(values):
        raise ValueError(f"{what} must each be different")


class ThesisFiling(_M):
    """A new thesis, in the structure the equity-research thesis tracker keeps."""

    analyst: str = Field(pattern=_HANDLE)
    symbol: str = Field(pattern=_SYMBOL)
    company: str = Field(min_length=1, max_length=80)
    position: Position
    statement: str = Field(min_length=10, max_length=280, description="The core thesis in one or two sentences")
    pillars: list[Pillar] = Field(min_length=3, max_length=5)
    risks: list[str] = Field(min_length=3, max_length=5, description="What would invalidate the thesis")
    catalysts: list[Catalyst] = Field(default_factory=list, max_length=12)
    target: str = Field(min_length=3, max_length=200, description="What it is worth if the thesis plays out, and how that was reached")
    stop_trigger: str = Field(min_length=3, max_length=200, description="What would make the analyst exit; a thesis with none cannot be falsified")
    conviction: Conviction
    sources: list[str] = Field(min_length=1, max_length=12, description="Where the facts came from: filing, date, document")
    review_by: Day | None = None
    intent_ids: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("symbol", mode="before")
    @classmethod
    def _upper(cls, v: Any) -> Any:
        return v.strip().upper() if isinstance(v, str) else v

    @field_validator("risks", "sources")
    @classmethod
    def _lines(cls, v: list[str]) -> list[str]:
        v = [x.strip() for x in v]
        if any(not x or len(x) > 240 for x in v):
            raise ValueError("each entry needs 1 to 240 characters")
        _unique(v, "entries")
        return v

    @model_validator(mode="after")
    def _pillars_differ(self) -> ThesisFiling:
        _unique([p.name for p in self.pillars], "pillar names")
        return self

    def thesis_id(self) -> str:
        """Content-addressed: filing the same thesis twice is the same thesis."""
        return "th_" + hashlib.sha256(canonical_json(self.model_dump(mode="json"))).hexdigest()[:12]


class PillarUpdate(_M):
    pillar: str = Field(min_length=3, max_length=80)
    status: PillarStatus
    trend: Trend = "stable"


class ThesisUpdate(_M):
    """One dated data point against a filed thesis."""

    thesis_id: str = Field(pattern=_THESIS_ID)
    analyst: str = Field(pattern=_HANDLE)
    date: Day = Field(description="When the data point happened, not when it was logged")
    data_point: str = Field(min_length=5, max_length=300)
    impact: Impact
    action: Action = "no_change"
    conviction: Conviction
    pillar_updates: list[PillarUpdate] = Field(default_factory=list, max_length=5)
    outcome: Outcome | None = Field(default=None, description="Required when the action is exit: how the thesis fared")
    sources: list[str] = Field(min_length=1, max_length=12)
    intent_ids: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("sources")
    @classmethod
    def _lines(cls, v: list[str]) -> list[str]:
        v = [x.strip() for x in v]
        if any(not x or len(x) > 240 for x in v):
            raise ValueError("each source needs 1 to 240 characters")
        return v

    @model_validator(mode="after")
    def _exit_names_its_outcome(self) -> ThesisUpdate:
        if self.action == "exit" and self.outcome is None:
            raise ValueError("an exit says how the thesis fared: outcome is confirmed, falsified or inconclusive")
        if self.action != "exit" and self.outcome is not None:
            raise ValueError("outcome belongs to an exit; a thesis that is still open has none yet")
        return self


# ----------------------------------------------------------------------------------------------- reading


def desk_rows(ledger_dir: str | Path) -> list[dict[str, Any]]:
    """The desk's rows in chain order, read without creating anything. Other events in the stream are ignored."""
    files = sorted(Path(ledger_dir).glob(f"*.{LEDGER_STREAM}.jsonl")) if Path(ledger_dir).is_dir() else []
    rows: list[dict[str, Any]] = []
    for f in files:
        rows.extend(read_stream(f))
    return rows


def stream_ok(ledger_dir: str | Path) -> tuple[bool, str]:
    rows = desk_rows(ledger_dir)
    return verify_chain(rows) if rows else (True, "empty")


def _day(ts: Any) -> date | None:
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).date()
    except ValueError:
        return None


def build_view(rows: Iterable[Mapping[str, Any]], *, today: date | None = None,
               links: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The desk as a reader sees it, derived from the rows. ``links`` maps an intent id to the card's verdict."""
    today = today or datetime.now(UTC).date()
    links = links or {}
    theses: dict[str, dict[str, Any]] = {}
    orphans = 0
    for r in rows:
        ev, p = r.get("event"), dict(r.get("payload") or {})
        if ev == FILED and isinstance(p.get("thesis_id"), str):
            tid = p["thesis_id"]
            if tid in theses:
                continue
            theses[tid] = {
                **{k: p.get(k) for k in ("thesis_id", "analyst", "symbol", "company", "position", "statement", "risks",
                                         "target", "stop_trigger", "sources", "review_by")},
                "filed_at": r.get("ts"), "filed_seq": r.get("seq"), "conviction": p.get("conviction"),
                "filed_conviction": p.get("conviction"),
                "catalysts": [dict(c) for c in p.get("catalysts") or []],
                "scorecard": [{"pillar": x["name"], "expectation": x["expectation"], "status": "pending",
                               "trend": "watch", "last_update": None} for x in p.get("pillars") or []],
                "log": [], "intent_ids": list(p.get("intent_ids") or []),
                "status": "open", "outcome": None, "updated_at": r.get("ts"), "last_action": None,
            }
        elif ev == UPDATED:
            t = theses.get(str(p.get("thesis_id")))
            if t is None:
                orphans += 1
                continue
            t["log"].append({"seq": r.get("seq"), "logged_at": r.get("ts"), "analyst": p.get("analyst"),
                             "date": p.get("date"), "data_point": p.get("data_point"), "impact": p.get("impact"),
                             "action": p.get("action"), "conviction": p.get("conviction"),
                             "outcome": p.get("outcome"), "sources": p.get("sources") or []})
            t["conviction"], t["updated_at"], t["last_action"] = p.get("conviction"), r.get("ts"), p.get("action")
            for u in p.get("pillar_updates") or []:
                for s in t["scorecard"]:
                    if s["pillar"] == u.get("pillar"):
                        s.update(status=u.get("status"), trend=u.get("trend"), last_update=p.get("date"))
            for i in p.get("intent_ids") or []:
                if i not in t["intent_ids"]:
                    t["intent_ids"].append(i)
            if p.get("action") == "exit":
                t["status"], t["outcome"] = "closed", p.get("outcome")

    out: list[dict[str, Any]] = []
    for t in theses.values():
        flags: list[str] = []
        if t["status"] == "open":
            broken = [s["pillar"] for s in t["scorecard"] if s["status"] == "broken"]
            if broken:
                flags.append(f"Pillar broken: {', '.join(broken)}")
            rb = _day(t["review_by"]) if t["review_by"] else None
            if rb and rb < today:
                flags.append(f"Review was due {rb.isoformat()}")
            for c in t["catalysts"]:
                cd = _day(c.get("date"))
                if cd and cd < today and not any((_day(e["date"]) or date.min) >= cd for e in t["log"]):
                    flags.append(f"Catalyst passed with no update: {c.get('event')} ({cd.isoformat()})")
        for c in t["catalysts"]:
            cd = _day(c.get("date"))
            c["days_to"] = (cd - today).days if cd else None
        t["flags"] = flags
        t["links"] = [{"intent_id": i, "verdict": links.get(i)} for i in t["intent_ids"]]
        t["log"].reverse()                              # newest first for a reader
        out.append(t)
    out.sort(key=lambda t: str(t["updated_at"]), reverse=True)     # newest first, then open ahead of closed
    out.sort(key=lambda t: t["status"] != "open")

    roster: dict[str, dict[str, Any]] = {}
    for t in out:
        a = roster.setdefault(str(t["analyst"]), {"analyst": t["analyst"], "filed": 0, "open": 0, "closed": 0,
                                                  "confirmed": 0, "falsified": 0, "inconclusive": 0, "updates": 0,
                                                  "last_active": None})
        a["filed"] += 1
        a["open" if t["status"] == "open" else "closed"] += 1
        if t["outcome"]:
            a[t["outcome"]] += 1
        a["updates"] += len(t["log"])
        if a["last_active"] is None or str(t["updated_at"]) > str(a["last_active"]):
            a["last_active"] = t["updated_at"]
    calendar = sorted(({"date": c["date"], "days_to": c["days_to"], "event": c["event"], "expected_impact": c["expected_impact"],
                        "notes": c.get("notes", ""), "thesis_id": t["thesis_id"], "symbol": t["symbol"], "analyst": t["analyst"],
                        "position": t["position"]} for t in out if t["status"] == "open" for c in t["catalysts"]),
                      key=lambda c: str(c["date"]))
    counts = Counter(t["status"] for t in out)
    return {"version": VIEW_VERSION, "as_of": today.isoformat(), "framing": FRAMING,
            "totals": {"theses": len(out), "open": counts["open"], "closed": counts["closed"], "orphan_updates": orphans},
            "analysts": sorted(roster.values(), key=lambda a: str(a["last_active"]), reverse=True),
            "theses": out, "catalysts": calendar}


# ----------------------------------------------------------------------------------------------- writing


class AnalystDesk:
    """Writes filings and updates to the ledger's ``thesis`` stream, after the checks a filing must pass."""

    def __init__(self, ledger_dir: str | Path | None = None, *, user_id: str = "analyst-desk") -> None:
        root = Path(ledger_dir) if ledger_dir is not None else Path(get_settings().state_dir) / "ledger"
        self.root = root
        self._ledger = Ledger(root, stream=LEDGER_STREAM, mode=MODE, user_id=user_id, shared=True)

    def view(self, *, today: date | None = None, links: Mapping[str, str] | None = None) -> dict[str, Any]:
        return build_view(desk_rows(self.root), today=today, links=links)

    def verify(self) -> tuple[bool, str]:
        return self._ledger.verify()

    def file(self, filing: ThesisFiling, *, today: date | None = None) -> tuple[str, bool]:
        """Record a thesis. Returns its id and whether it was new; the same filing twice is one thesis."""
        today = today or datetime.now(UTC).date()
        for c in filing.catalysts:
            if c.date < today - timedelta(days=1):
                raise DeskError(f"catalyst {c.event!r} is dated {c.date}, in the past: a catalyst is something still to come")
        if filing.review_by is not None and filing.review_by <= today:
            raise DeskError("review_by must be after today")
        tid = filing.thesis_id()
        if any(r.get("event") == FILED and (r.get("payload") or {}).get("thesis_id") == tid for r in desk_rows(self.root)):
            return tid, False
        body = filing.model_dump(mode="json")
        body["thesis_id"] = tid
        self._ledger.append(FILED, body)
        return tid, True

    def update(self, upd: ThesisUpdate, *, today: date | None = None) -> int:
        """Record a data point. Returns the ledger sequence number of the new row."""
        today = today or datetime.now(UTC).date()
        view = {t["thesis_id"]: t for t in self.view(today=today)["theses"]}
        t = view.get(upd.thesis_id)
        if t is None:
            raise DeskError(f"no thesis {upd.thesis_id} is filed on this desk")
        if t["status"] == "closed":
            raise DeskError(f"{upd.thesis_id} is closed ({t['outcome']}); file a new thesis rather than reopen it")
        if upd.date > today + timedelta(days=1):
            raise DeskError(f"the data point is dated {upd.date}, in the future")
        names = {s["pillar"] for s in t["scorecard"]}
        for u in upd.pillar_updates:
            if u.pillar not in names:
                raise DeskError(f"pillar {u.pillar!r} is not one of this thesis's pillars: {sorted(names)}")
        body = upd.model_dump(mode="json")
        row = self._ledger.append(UPDATED, body)
        if row is None:
            raise DeskError("the ledger write failed; nothing was recorded")
        return int(row["seq"])
