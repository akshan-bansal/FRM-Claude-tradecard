"""The AI analyst paper desk: filings are validated and tamper-evident, the view is derived, nothing acts.

The theses in these tests are made up ("ACME", "test-analyst"): they exercise the structure, they are not research.
"""
from __future__ import annotations

import copy
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import trading_live_claude
from trading_live_claude.audit.ledger import LEDGER_EVENTS, Ledger, verify_chain
from trading_live_claude.intel.analyst_cli import analyst_app
from trading_live_claude.intel.analyst_desk import (
    FILED,
    UPDATED,
    AnalystDesk,
    DeskError,
    ThesisFiling,
    ThesisUpdate,
    build_view,
    desk_rows,
)
from trading_live_claude.intel.thesis_signal import ThesisBook

TODAY = date(2026, 12, 11)


def _filing(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "analyst": "test-analyst", "symbol": "acme", "company": "ACME Corp", "position": "long",
        "statement": "Margins expand as the mix shifts to software, and operating leverage follows.",
        "pillars": [{"name": "Revenue growth above 20%", "expectation": "Each quarter prints 20% or more"},
                    {"name": "Margin expansion", "expectation": "Gross margin up 200bp a year"},
                    {"name": "Software mix", "expectation": "Software passes half of revenue"}],
        "risks": ["Pricing power fails", "A larger rival bundles the product", "Churn rises above 8%"],
        "catalysts": [{"date": "2026-12-20", "event": "Q4 results", "expected_impact": "positive"},
                      {"date": "2027-02-01", "event": "Product launch", "expected_impact": "uncertain"}],
        "target": "Worth 18x forward sales if the pillars hold",
        "stop_trigger": "Two quarters of gross margin below the prior year",
        "conviction": "medium", "sources": ["ACME 10-Q for Q3 2026, filed 2026-11-03"], "review_by": "2027-03-01",
    }
    base.update(over)
    return base


def _update(tid: str, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"thesis_id": tid, "analyst": "test-analyst", "date": "2026-12-10",
                            "data_point": "Q3 gross margin printed flat year on year", "impact": "weakens",
                            "action": "no_change", "conviction": "medium",
                            "pillar_updates": [{"pillar": "Margin expansion", "status": "behind", "trend": "concerning"}],
                            "sources": ["ACME 10-Q for Q3 2026"]}
    base.update(over)
    return base


@pytest.fixture
def desk(tmp_path: Path) -> AnalystDesk:
    return AnalystDesk(tmp_path / "ledger")


def _file(desk: AnalystDesk, **over: Any) -> str:
    return desk.file(ThesisFiling.model_validate(_filing(**over)), today=TODAY)[0]


# ------------------------------------------------------------------------------------ the filing's shape


@pytest.mark.parametrize("change", [
    {"pillars": _filing()["pillars"][:2]},                                  # fewer than three pillars
    {"risks": ["only one risk"]},
    {"stop_trigger": ""},                                                   # a thesis that cannot be falsified
    {"sources": []},                                                        # facts with no source
    {"symbol": "not a symbol"},
    {"analyst": "Has Spaces"},
    {"position": "buy"},
    {"statement": "too short"},
    {"conviction": "certain"},
    {"surprise": "extra fields are refused"},
])
def test_a_filing_that_is_not_a_thesis_is_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ThesisFiling.model_validate(_filing(**change))


def test_pillar_names_must_differ() -> None:
    p = _filing()["pillars"]
    p[1]["name"] = p[0]["name"].upper()
    with pytest.raises(ValidationError, match="different"):
        ThesisFiling.model_validate(_filing(pillars=p))


def test_an_exit_names_its_outcome_and_only_an_exit_does() -> None:
    with pytest.raises(ValidationError, match="outcome"):
        ThesisUpdate.model_validate(_update("th_000000000000", action="exit"))
    with pytest.raises(ValidationError, match="outcome"):
        ThesisUpdate.model_validate(_update("th_000000000000", outcome="confirmed"))
    ThesisUpdate.model_validate(_update("th_000000000000", action="exit", outcome="falsified"))


def test_the_symbol_is_upper_cased_and_the_id_is_the_content() -> None:
    a = ThesisFiling.model_validate(_filing())
    assert a.symbol == "ACME"
    assert a.thesis_id() == ThesisFiling.model_validate(_filing()).thesis_id()
    assert a.thesis_id() != ThesisFiling.model_validate(_filing(conviction="high")).thesis_id()


# ------------------------------------------------------------------------------------ the ledger


def test_a_filing_is_one_chained_row_in_the_thesis_stream(desk: AnalystDesk, tmp_path: Path) -> None:
    tid, new = desk.file(ThesisFiling.model_validate(_filing()), today=TODAY)
    assert new and desk.file(ThesisFiling.model_validate(_filing()), today=TODAY) == (tid, False)
    rows = desk_rows(tmp_path / "ledger")
    assert [r["event"] for r in rows] == [FILED] and rows[0]["stream"] == "thesis" and rows[0]["mode"] == "research"
    assert rows[0]["payload"]["thesis_id"] == tid and verify_chain(rows)[0] and desk.verify()[0]
    assert {FILED, UPDATED} <= LEDGER_EVENTS


def test_editing_a_filed_row_breaks_the_chain(desk: AnalystDesk, tmp_path: Path) -> None:
    _file(desk)
    path = next((tmp_path / "ledger").glob("*.thesis.jsonl"))
    path.write_text(path.read_text(encoding="utf-8").replace("Pricing power fails", "Nothing can go wrong"), encoding="utf-8")
    ok, why = AnalystDesk(tmp_path / "ledger").verify()
    assert not ok and ("modified" in why or "payload" in why)


def test_a_catalyst_in_the_past_and_a_review_date_in_the_past_are_refused(desk: AnalystDesk) -> None:
    old = _filing()["catalysts"] + [{"date": "2026-01-01", "event": "Already happened", "expected_impact": "positive"}]
    with pytest.raises(DeskError, match="past"):
        desk.file(ThesisFiling.model_validate(_filing(catalysts=old)), today=TODAY)
    with pytest.raises(DeskError, match="review_by"):
        desk.file(ThesisFiling.model_validate(_filing(review_by="2026-12-01")), today=TODAY)


def test_updates_are_checked_against_the_thesis(desk: AnalystDesk) -> None:
    tid = _file(desk)
    with pytest.raises(DeskError, match="no thesis"):
        desk.update(ThesisUpdate.model_validate(_update("th_ffffffffffff")), today=TODAY)
    with pytest.raises(DeskError, match="not one of this thesis"):
        desk.update(ThesisUpdate.model_validate(_update(tid, pillar_updates=[{"pillar": "Invented", "status": "broken"}])), today=TODAY)
    with pytest.raises(DeskError, match="future"):
        desk.update(ThesisUpdate.model_validate(_update(tid, date=(TODAY + timedelta(days=30)).isoformat())), today=TODAY)
    assert desk.update(ThesisUpdate.model_validate(_update(tid)), today=TODAY) == 1


def test_a_closed_thesis_is_not_reopened(desk: AnalystDesk) -> None:
    tid = _file(desk)
    desk.update(ThesisUpdate.model_validate(_update(tid, action="exit", outcome="falsified")), today=TODAY)
    with pytest.raises(DeskError, match="closed"):
        desk.update(ThesisUpdate.model_validate(_update(tid)), today=TODAY)


def test_the_shadow_book_and_the_desk_share_a_stream_without_reading_each_other(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    Ledger(root, stream="thesis", mode="shadow", shared=True).append(
        "THESIS_SIGNAL", {"signal_id": "s1", "as_of": "2026-12-01T00:00:00+00:00", "stage": "shadow"})
    desk = AnalystDesk(root)
    tid = _file(desk)
    desk.update(ThesisUpdate.model_validate(_update(tid)), today=TODAY)
    assert [p["signal_id"] for p in ThesisBook(root).signals()] == ["s1"]
    assert build_view(desk_rows(root), today=TODAY)["totals"]["theses"] == 1
    assert verify_chain(desk_rows(root))[0]


# ------------------------------------------------------------------------------------ the derived view


def test_an_empty_desk_shows_nothing_in_its_place(tmp_path: Path) -> None:
    v = build_view(desk_rows(tmp_path / "missing"), today=TODAY)
    assert v["theses"] == [] and v["analysts"] == [] and v["catalysts"] == [] and v["totals"]["theses"] == 0
    assert not (tmp_path / "missing").exists(), "reading must not create the ledger directory"


def test_the_scorecard_is_derived_from_the_log(desk: AnalystDesk) -> None:
    tid = _file(desk)
    t0 = desk.view(today=TODAY)["theses"][0]
    assert {s["status"] for s in t0["scorecard"]} == {"pending"} and t0["conviction"] == "medium" and t0["status"] == "open"
    desk.update(ThesisUpdate.model_validate(_update(tid, conviction="low")), today=TODAY)
    t = desk.view(today=TODAY)["theses"][0]
    margin = next(s for s in t["scorecard"] if s["pillar"] == "Margin expansion")
    assert (margin["status"], margin["trend"], margin["last_update"]) == ("behind", "concerning", "2026-12-10")
    assert t["conviction"] == "low" and t["filed_conviction"] == "medium" and len(t["log"]) == 1 and t["log"][0]["impact"] == "weakens"


def test_flags_are_facts_about_the_record_not_advice(desk: AnalystDesk) -> None:
    tid = _file(desk, review_by="2026-12-12")
    assert desk.view(today=TODAY)["theses"][0]["flags"] == []
    desk.update(ThesisUpdate.model_validate(_update(tid, pillar_updates=[{"pillar": "Software mix", "status": "broken", "trend": "concerning"}])), today=TODAY)
    later = date(2026, 12, 25)                                   # Q4 results (12-20) passed; review (12-12) overdue
    flags = desk.view(today=later)["theses"][0]["flags"]
    assert any("Pillar broken: Software mix" in f for f in flags)
    assert any("Review was due 2026-12-12" in f for f in flags)
    assert any("Catalyst passed with no update: Q4 results" in f for f in flags)
    desk.update(ThesisUpdate.model_validate(_update(tid, date="2026-12-22", data_point="Q4 results were reported in line", impact="neutral")), today=later)
    assert not any("Catalyst passed" in f for f in desk.view(today=later)["theses"][0]["flags"])


def test_the_roster_counts_only_what_closed(desk: AnalystDesk) -> None:
    a = _file(desk)
    b = _file(desk, symbol="BOLT", company="Bolt Inc")
    _file(desk, analyst="second-analyst", symbol="CRUX", company="Crux plc")
    desk.update(ThesisUpdate.model_validate(_update(a, action="exit", outcome="confirmed", impact="strengthens")), today=TODAY)
    desk.update(ThesisUpdate.model_validate(_update(b, action="exit", outcome="falsified")), today=TODAY)
    v = desk.view(today=TODAY)
    roster = {r["analyst"]: r for r in v["analysts"]}
    assert (roster["test-analyst"]["filed"], roster["test-analyst"]["closed"], roster["test-analyst"]["confirmed"], roster["test-analyst"]["falsified"]) == (2, 2, 1, 1)
    assert (roster["second-analyst"]["open"], roster["second-analyst"]["closed"]) == (1, 0)
    assert [t["status"] for t in v["theses"]] == ["open", "closed", "closed"], "open theses come first"


def test_the_calendar_lists_only_open_theses_soonest_first(desk: AnalystDesk) -> None:
    a = _file(desk)
    _file(desk, symbol="BOLT", company="Bolt Inc", catalysts=[{"date": "2026-12-15", "event": "Investor day", "expected_impact": "positive"}])
    cal = desk.view(today=TODAY)["catalysts"]
    assert [c["date"] for c in cal] == ["2026-12-15", "2026-12-20", "2027-02-01"] and cal[0]["days_to"] == 4
    desk.update(ThesisUpdate.model_validate(_update(a, action="exit", outcome="inconclusive")), today=TODAY)
    assert [c["symbol"] for c in desk.view(today=TODAY)["catalysts"]] == ["BOLT"]


def test_linked_intents_carry_the_cards_verdict_and_nothing_else(desk: AnalystDesk) -> None:
    _file(desk, intent_ids=["intent-1", "intent-2"])
    t = desk.view(today=TODAY, links={"intent-1": "APPROVED"})["theses"][0]
    assert t["links"] == [{"intent_id": "intent-1", "verdict": "APPROVED"}, {"intent_id": "intent-2", "verdict": None}]


def test_an_update_for_a_thesis_that_is_not_filed_is_counted_not_shown() -> None:
    rows = [{"event": UPDATED, "ts": "2026-12-10T00:00:00+00:00", "seq": 0, "payload": {"thesis_id": "th_aaaaaaaaaaaa"}}]
    v = build_view(rows, today=TODAY)
    assert v["theses"] == [] and v["totals"]["orphan_updates"] == 1


# ------------------------------------------------------------------------------------ nothing acts


def test_nothing_on_the_order_path_reads_the_desk_and_the_desk_imports_none_of_it() -> None:
    root = Path(trading_live_claude.__file__).resolve().parent
    for folder in ("monitor", "risk", "brokers", "strategies"):
        for path in (root / folder).rglob("*.py"):
            assert "analyst_desk" not in path.read_text(encoding="utf-8"), path
    assert "analyst_desk" not in (root / "execution" / "router.py").read_text(encoding="utf-8")
    src = (root / "intel" / "analyst_desk.py").read_text(encoding="utf-8")
    for banned in ("execution", "brokers", "risk", "monitor", "router", "place_order", "Router"):
        assert f"from ..{banned}" not in src and f"import {banned}" not in src, banned
    assert "place_order" not in src and "Router(" not in src


# ------------------------------------------------------------------------------------ the CLI


def test_the_cli_files_updates_and_lists_into_a_chosen_state_dir(tmp_path: Path) -> None:
    runner = CliRunner()
    state = tmp_path / "state"
    f = tmp_path / "filing.json"
    f.write_text(json.dumps(_filing(catalysts=[{"date": (date.today() + timedelta(days=10)).isoformat(), "event": "Q4 results"}],
                                    review_by=(date.today() + timedelta(days=90)).isoformat())), encoding="utf-8")
    res = runner.invoke(analyst_app, ["file", str(f), "--state-dir", str(state)])
    assert res.exit_code == 0 and "Filed" in res.output
    tid = json.loads(runner.invoke(analyst_app, ["list", "--json", "--state-dir", str(state)]).output)["theses"][0]["thesis_id"]
    u = tmp_path / "update.json"
    u.write_text(json.dumps(_update(tid, date=date.today().isoformat())), encoding="utf-8")
    assert runner.invoke(analyst_app, ["update", str(u), "--state-dir", str(state)]).exit_code == 0
    out = json.loads(runner.invoke(analyst_app, ["list", "--json", "--state-dir", str(state)]).output)
    assert out["chain"]["ok"] is True and len(out["theses"][0]["log"]) == 1


def test_the_cli_refuses_in_words_and_with_a_nonzero_exit(tmp_path: Path) -> None:
    runner = CliRunner()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(copy.deepcopy(_filing(stop_trigger=""))), encoding="utf-8")
    res = runner.invoke(analyst_app, ["file", str(bad), "--state-dir", str(tmp_path / "s")])
    assert res.exit_code == 2 and "stop_trigger" in res.output
    assert runner.invoke(analyst_app, ["file", str(tmp_path / "missing.json")]).exit_code == 2
    assert "pillars" in runner.invoke(analyst_app, ["schema", "file"]).output
    assert runner.invoke(analyst_app, ["schema", "nonsense"]).exit_code == 2
    empty = runner.invoke(analyst_app, ["list", "--state-dir", str(tmp_path / "s")])
    assert "No analyst has filed" in empty.output
