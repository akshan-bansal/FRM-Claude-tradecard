"""The ATLAS tab's charts, BI functions and plain-words chart query (atlas/meter_bi.py, atlas/chart_query.py).

In the order the desk uses them:

1. Every catalogue meter is bound to one chart kind and one BI function, read off the catalogue's own
   columns (kind, bounds) and the configured limits, never off a reading.
2. A meter a journal carries is drawn from that journal, every point naming its row; the newest point is
   the snapshot's reading. A meter no journal carries is drawn as absence: no points, no figures.
3. A plain-words request is read as meters, a window and a figure, or refused with candidates. Mixed
   units become small multiples, never a second axis.
4. The WebHUD serves the three routes behind its token; the page builder bakes the same figures.

The recording is a paper session the engine journals itself (scripts/desk_session.py): a PaperBroker
traded only through a paper Router, an approval.db answered by an Ed25519 card, on a simulated clock.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from trading_live_claude.atlas.chart_query import MAX_METERS, QueryRefused, parse, run
from trading_live_claude.atlas.meter_bi import (
    FLOW_IDS,
    HELD_IDS,
    JOURNALED,
    JournalError,
    analyse,
    bindings,
    journal_series,
    limits_from_settings,
    meter_report,
)
from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore
from trading_live_claude.execution.approval_asgi import create_app
from trading_live_claude.execution.desk_feed import catalog_rows, meter_bindings, meters_snapshot

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "atlas-test-token"


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod                       # dataclasses resolve their module by name
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture(scope="module")
def rec(tmp_path_factory: pytest.TempPathFactory) -> Any:
    return _script("desk_session").record(tmp_path_factory.mktemp("desk") / "state", seed="atlas-tests", hours=4)


@pytest.fixture(scope="module")
def rows() -> list[dict[str, Any]]:
    return catalog_rows(ROOT)[1]


@pytest.fixture(scope="module")
def binds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return bindings(rows)


def client(state_dir: Path | None = None, session_id: str | None = None, token: str | None = TOKEN) -> TestClient:
    registry = CardRegistry()
    return TestClient(create_app(InMemoryApprovalStore(registry), registry, auth_token=token,
                                 state_dir=state_dir, session_id=session_id, account_currency="CAD"))


AUTH = {"Authorization": f"Bearer {TOKEN}"}


# --------------------------------------------------------------------------- 1. bindings

def test_every_meter_is_bound_once(rows: list[dict[str, Any]], binds: dict[str, Any]) -> None:
    assert len(rows) == 120 and set(binds) == {r["id"] for r in rows}
    fams = {f: sum(1 for b in binds.values() if b.family == f) for f in ("level", "bounded", "state", "flow")}
    assert fams == {"level": 61, "bounded": 25, "state": 22, "flow": 12}


def test_family_follows_the_catalogue_columns(rows: list[dict[str, Any]], binds: dict[str, Any]) -> None:
    for r in rows:
        b = binds[r["id"]]
        if r["kind"] == "status":
            assert (b.family, b.chart) == ("state", "timeline"), r["id"]
        elif r["id"] in FLOW_IDS:
            assert (b.family, b.chart) == ("flow", "step"), r["id"]
        elif r["bounds"]:
            assert (b.family, b.chart) == ("bounded", "band") and b.bounds == tuple(r["bounds"]), r["id"]
        else:
            assert b.family == "level" and b.chart == ("step" if r["id"] in HELD_IDS else "line"), r["id"]
        assert b.source == JOURNALED.get(r["id"], "")


def test_limits_come_from_the_settings_the_router_reads(rows: list[dict[str, Any]]) -> None:
    s = SimpleNamespace(max_drawdown_kill_switch=0.03, portfolio_heat_cap=0.05, card_ttl_seconds=90)
    lim = limits_from_settings(s)
    assert lim == {"009": (3.0, "kill-switch drawdown"), "061": (5.0, "portfolio heat cap"),
                   "098": (90.0, "card prompt TTL")}
    b = bindings(rows, lim)
    assert b["009"].limit == 3.0 and b["001"].limit is None
    assert limits_from_settings(SimpleNamespace(max_drawdown_kill_switch=float("nan"))) == {}


def test_a_duplicate_meter_is_refused(rows: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="defined twice"):
        bindings([rows[0], dict(rows[0])])


# --------------------------------------------------------------------------- 2. series and figures

def test_no_journal_no_numbers(binds: dict[str, Any]) -> None:
    for mid in ("001", "064", "101", "108"):
        rep = analyse(binds[mid], None, reason="not journaled")
        assert rep["status"] == "NO DATA" and rep["points"] == [] and rep["kpis"] == [] and rep["n"] == 0
    rep = meter_report(binds["064"], None)
    assert rep["status"] == "NO DATA" and rep["kpis"] == []


def test_series_match_the_snapshot(rec: Any, binds: dict[str, Any]) -> None:
    snap = meters_snapshot(rec.state_dir, ROOT, session_id=rec.session_id, currency="CAD")
    assert set(JOURNALED) <= set(snap["readings"])
    for mid in sorted(JOURNALED):
        rep = meter_report(binds[mid], rec.state_dir, session_id=rec.session_id)
        assert rep["status"] == "OBSERVED", mid
        assert rep["points"][-1][1] == pytest.approx(snap["readings"][mid]["value"]), mid
        assert all(p[2].get("journal") in ("paper_equity.csv", "paper_fills.jsonl", "approval.db")
                   for p in rep["points"]), mid


def test_every_point_names_its_row(rec: Any) -> None:
    with (rec.state_dir / "paper_equity.csv").open(newline="", encoding="utf-8") as fh:
        eq = list(csv.DictReader(fh))
    for p in journal_series(rec.state_dir, "001", session_id=rec.session_id) or []:
        row = eq[p.ref["row"] - 1]
        assert row["ts"] == p.ref["ts"] and float(row["equity"]) == p.v
    fills = (rec.state_dir / "paper_fills.jsonl").read_text(encoding="utf-8").splitlines()
    pts = journal_series(rec.state_dir, "088", session_id=rec.session_id) or []
    assert len(pts) == rec.fills
    for n, p in enumerate(pts, 1):
        assert json.loads(fills[p.ref["line"] - 1])["fill_time"] == p.ref["fill_time"] and p.v == n


def test_the_recorders_own_count(rec: Any, binds: dict[str, Any]) -> None:
    def latest(mid: str) -> Any:
        rep = meter_report(binds[mid], rec.state_dir, session_id=rec.session_id)
        return {k["key"]: k["value"] for k in rep["kpis"]}
    assert latest("081")["total"] == rec.prompts
    assert latest("085")["total"] == rec.verdicts.get("ACCEPT", 0)
    assert latest("086")["total"] == rec.verdicts.get("DECLINE", 0)
    assert latest("088")["total"] == rec.fills


def test_a_window_keeps_only_its_readings(rec: Any, binds: dict[str, Any]) -> None:
    until = rec.end
    since = until - timedelta(hours=1)
    full = meter_report(binds["088"], rec.state_dir, session_id=rec.session_id, until=until, now=until)
    part = meter_report(binds["088"], rec.state_dir, session_id=rec.session_id, since=since, until=until, now=until)
    inside = [p for p in full["points"] if datetime.fromisoformat(p[0]) >= since]
    assert part["n"] == len(inside)
    if inside:
        k = {x["key"]: x["value"] for x in part["kpis"]}
        assert k["total"] == full["points"][-1][1] and k["added"] == len(inside)
    eq = meter_report(binds["001"], rec.state_dir, session_id=rec.session_id, since=since, until=until, now=until)
    assert all(since <= datetime.fromisoformat(p[0]) <= until for p in eq["points"])


def test_level_figures_are_the_journals(rec: Any, binds: dict[str, Any]) -> None:
    pts = journal_series(rec.state_dir, "002", session_id=rec.session_id) or []
    vals = [float(p.v) for p in pts]
    k = {x["key"]: x["value"] for x in meter_report(binds["002"], rec.state_dir, session_id=rec.session_id)["kpis"]}
    assert k["latest"] == pytest.approx(vals[-1]) and k["high"] == pytest.approx(max(vals))
    assert k["low"] == pytest.approx(min(vals)) and k["mean"] == pytest.approx(sum(vals) / len(vals))


def test_a_contradictory_row_is_reported_not_smoothed(tmp_path: Path, binds: dict[str, Any]) -> None:
    (tmp_path / "paper_equity.csv").write_text(
        "ts,session_id,equity,cash,positions_value,realized_pnl,unrealized_pnl,peak_equity,drawdown_pct\n"
        "2026-12-09T10:00:00+00:00,s1,1000,900,50,0,0,1000,0\n", encoding="utf-8")
    with pytest.raises(JournalError, match="reconcile"):
        meter_report(binds["001"], tmp_path, session_id="s1")


# --------------------------------------------------------------------------- 3. the chart query

NOW = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)


@pytest.mark.parametrize(("text", "meters", "agg", "since"), [
    ("drawdown over the last 6 hours", ("009",), None, NOW - timedelta(hours=6)),
    ("nav and cash", ("001", "002"), None, None),
    ("how many fills in the last 2 hours", ("088",), "added", NOW - timedelta(hours=2)),
    ("average p&l today", ("003",), "mean", NOW.replace(hour=0)),
    ("meter 9 vs meter 10", ("009", "010"), None, None),
    ("fills per hour since 2026-12-08", ("088",), "per_hour", datetime(2026, 12, 8, tzinfo=UTC)),
    ("display and cpu", ("108", "101"), None, None),
])
def test_requests_are_read(rows: list[dict[str, Any]], text: str, meters: tuple[str, ...], agg: str | None,
                           since: datetime | None) -> None:
    q = parse(text, rows, now=NOW)
    assert (q.meters, q.agg, q.since) == (meters, agg, since)


@pytest.mark.parametrize("text", ["banana", "drawdown and horoscope", "meter 999", "the weather today"])
def test_unreadable_requests_are_refused(rows: list[dict[str, Any]], text: str) -> None:
    with pytest.raises(QueryRefused) as exc:
        parse(text, rows, now=NOW)
    body = exc.value.to_dict()
    assert body["refused"] and all(c["meter"] in {r["id"] for r in rows} for c in body["candidates"])


@pytest.mark.parametrize("text", ["meter 88", "drawdown over the last 6 hours"])
def test_a_host_without_the_catalogue_refuses_rather_than_fails(text: str) -> None:
    """The WebHUD image once had no catalogue: 'meter 88' raised max() of nothing, a 500."""
    with pytest.raises(QueryRefused) as exc:
        parse(text, [], now=NOW)
    assert "no meter catalogue" in exc.value.to_dict()["refused"]


def test_an_installed_package_finds_the_catalogue_through_the_asset_root(tmp_path: Path) -> None:
    """Installed as a wheel the checkout-relative path is inside site-packages; TRADECARD_ASSET_ROOT wins."""
    import subprocess
    src = ROOT / "OS-InvestmentIntelligenceDashboard" / "meter_catalog.csv"
    (tmp_path / "OS-InvestmentIntelligenceDashboard").mkdir()
    (tmp_path / "OS-InvestmentIntelligenceDashboard" / "meter_catalog.csv").write_bytes(src.read_bytes())
    code = ("from trading_live_claude.execution import desk_feed as d; "
            "print(d.REPO_ROOT, len(d.catalog_rows()[1]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={"TRADECARD_ASSET_ROOT": str(tmp_path), "PATH": "/usr/bin:/bin"}).stdout.split()
    assert out == [str(tmp_path), "120"]


def test_too_many_meters_are_refused(rows: list[dict[str, Any]]) -> None:
    text = " and ".join(f"meter {i}" for i in range(1, MAX_METERS + 2))
    with pytest.raises(QueryRefused):
        parse(text, rows, now=NOW)


def test_mixed_units_are_multiples_never_a_second_axis(rec: Any, rows: list[dict[str, Any]],
                                                       binds: dict[str, Any]) -> None:
    now = rec.end
    one = run(parse("nav and cash", rows, now=now), rows, binds, rec.state_dir, session_id=rec.session_id)
    assert one["layout"] == "overlay"
    mixed = run(parse("nav and drawdown", rows, now=now), rows, binds, rec.state_dir, session_id=rec.session_id)
    assert mixed["layout"] == "multiples"
    table = run(parse("nav as a table", rows, now=now), rows, binds, rec.state_dir, session_id=rec.session_id)
    assert table["layout"] == "table"
    empty = run(parse("meter 64", rows, now=now), rows, binds, rec.state_dir, session_id=rec.session_id)
    assert empty["series"][0]["status"] == "NO DATA" and any("not as zero" in n for n in empty["notes"])


# --------------------------------------------------------------------------- 4. routes and the build

@pytest.mark.parametrize("path", ["/v1/atlas/bindings", "/v1/atlas/meters/001", "/v1/atlas/query?q=nav"])
def test_routes_need_the_token(path: str) -> None:
    cl = client()
    assert cl.get(path).status_code == 401
    assert cl.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_routes_answer_from_the_journals(rec: Any) -> None:
    cl = client(rec.state_dir, rec.session_id)
    b = cl.get("/v1/atlas/bindings", headers=AUTH).json()
    assert len(b["bindings"]) == 120 and b["catalog"] == meter_bindings(ROOT)[0]
    m = cl.get("/v1/atlas/meters/001", headers=AUTH)
    assert m.status_code == 200 and m.json()["status"] == "OBSERVED"
    w = cl.get("/v1/atlas/meters/088", params={"window_s": 3600}, headers=AUTH).json()
    assert w["window"]["since"] is not None
    assert cl.get("/v1/atlas/meters/999", headers=AUTH).status_code == 404
    assert cl.get("/v1/atlas/meters/001", params={"since": "yesterday"}, headers=AUTH).status_code == 422
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    assert cl.get("/v1/atlas/meters/001", params={"since": future}, headers=AUTH).status_code == 422
    q = cl.get("/v1/atlas/query", params={"q": "drawdown last 2 hours"}, headers=AUTH)
    assert q.status_code == 200 and q.json()["query"]["meters"] == ["009"]
    r = cl.get("/v1/atlas/query", params={"q": "banana"}, headers=AUTH)
    assert r.status_code == 422 and r.json()["refused"]


def test_a_contradictory_journal_is_a_409(tmp_path: Path) -> None:
    (tmp_path / "paper_equity.csv").write_text(
        "ts,session_id,equity,cash,positions_value,realized_pnl,unrealized_pnl,peak_equity,drawdown_pct\n"
        "2026-12-09T10:00:00+00:00,s1,1000,900,50,0,0,1000,0\n", encoding="utf-8")
    cl = client(tmp_path, "s1")
    assert cl.get("/v1/atlas/meters/001", headers=AUTH).status_code == 409
    assert cl.get("/v1/atlas/query", params={"q": "nav"}, headers=AUTH).status_code == 409


def test_the_build_bakes_the_same_figures(rec: Any) -> None:
    dash = _script("build_desk_dash")
    rows_ = catalog_rows(ROOT)[1]
    binds_, figures = dash.atlas_bi(rec.state_dir, rows_)
    assert len(binds_) == 120 and set(figures) == {r["id"] for r in rows_}
    assert figures["001"]["status"] == "OBSERVED" and figures["064"]["status"] == "NO DATA"
    assert dash.atlas_bi(rec.state_dir, []) == ([], {})
