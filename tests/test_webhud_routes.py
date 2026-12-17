"""The web app's route contract, its /v1/app routes, and the pages the WebHUD serves for it.

``contracts/webhud_routes.v1.json`` is the one list of pages. These tests hold the WebHUD to it (every
page served, every route a page reads exists, every meter it names is in the catalogue) and hold the
web app to it (``webhud/src`` builds its router from the same file, so a page cannot be added on one
side only). They also pin what the app may write: preferences, layouts and onboarding, nothing else.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient

from trading_live_claude.audit.ledger import Ledger
from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore
from trading_live_claude.execution.approval_asgi import create_app
from trading_live_claude.execution.desk_feed import catalog_rows
from trading_live_claude.execution.webhud_app import app_paths, load_contract
from trading_live_claude.execution.webhud_store import WebAppStore

FULL, READ = "full-token-abc", "read-token-xyz"
ROOT = Path(__file__).resolve().parents[1]
CONTRACT = load_contract()


def _h(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    d = tmp_path / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text('<!doctype html><html lang="en"><title>WebHUD</title><div id=root></div>', encoding="utf-8")
    (d / "assets" / "app-abc123.js").write_text("console.log('webhud')", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("not for the web", encoding="utf-8")
    return d


def _client(tmp_path: Path, dist: Path | None = None, *, store: bool = True, auth: str | None = FULL):
    reg = CardRegistry()
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    app = create_app(InMemoryApprovalStore(reg), reg, auth_token=auth, metrics_token=READ if auth else None,
                     state_dir=state, writeup_dir=tmp_path / "writeups",
                     app_store=WebAppStore("sqlite://") if store else None,
                     web_app_dir=dist if dist is not None else tmp_path / "no-build")
    return TestClient(app), state


# --------------------------------------------------------------------------------------------- #
# the contract                                                                                  #
# --------------------------------------------------------------------------------------------- #

def test_contract_shape() -> None:
    routes = CONTRACT["routes"]
    assert CONTRACT["contract"] == "webhud-routes" and re.match(r"^\d+\.\d+\.\d+$", CONTRACT["version"])
    assert len(routes) == 48
    paths = [r["path"] for r in routes]
    assert len(set(paths)) == len(paths), "a page is listed twice"
    modules = {m["id"] for m in CONTRACT["modules"]}
    for r in routes:
        assert r["section"] in ("site", "access", "app"), r["path"]
        assert r["scope"] in CONTRACT["scopes"], r["path"]
        assert r["title"] and r["question"], r["path"]
        assert r["title"][0].isupper() and not r["title"].isupper(), f"{r['path']}: sentence case"
        if r["section"] == "app":
            assert r["path"].startswith("/app") and r.get("module") in modules, r["path"]


def _template(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path)


def test_every_route_a_page_reads_exists(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    served = {_template(getattr(r, "path", "")) for r in client.app.routes}
    missing = sorted({(r["path"], p) for r in CONTRACT["routes"] for p in r["reads"]
                      if _template(p.split("?")[0]) not in served})
    assert not missing, f"pages read routes the WebHUD does not serve: {missing}"


def test_every_meter_a_page_names_is_in_the_catalogue() -> None:
    ids = {row["id"] for row in catalog_rows()[1]}
    assert len(ids) == 120
    unknown = sorted({(r["path"], m) for r in CONTRACT["routes"] for m in r["meters"] if m not in ids})
    assert not unknown, unknown


def test_the_trade_desk_reads_and_never_writes() -> None:
    desk = next(r for r in CONTRACT["routes"] if r["path"] == "/app/trade-desk")
    assert desk["reads"] and all(not p.endswith(("/response", "/register", "/propose")) for p in desk["reads"])
    assert "read-only" in desk["note"].lower()


# --------------------------------------------------------------------------------------------- #
# serving the built app                                                                         #
# --------------------------------------------------------------------------------------------- #

def test_every_contract_page_serves_the_app_without_a_token(tmp_path: Path, dist: Path) -> None:
    client, _ = _client(tmp_path, dist)
    for path in sorted(app_paths()):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "<div id=root>" in r.text, path
        csp = r.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
        assert "emergent" not in csp and "stripe" not in csp


def test_the_public_site_opens_in_the_day_theme_and_the_app_in_the_space_theme(tmp_path: Path, dist: Path) -> None:
    # Stamped by the server, before any script runs, so neither surface flashes the other's theme.
    client, _ = _client(tmp_path, dist)
    theme = lambda path: re.search(r'<html lang="en" data-theme="(\w+)"', client.get(path).text).group(1)  # noqa: E731
    for r in CONTRACT["routes"]:
        space = r["section"] == "app" or (r["section"] == "access" and r["scope"] != "public")
        assert theme(r["path"]) == ("dark" if space else "light"), r["path"]
    assert theme("/") == theme("/signup") == theme("/login") == "light"
    assert theme("/app") == theme("/app/trade-desk") == theme("/console") == "dark"


def test_the_pages_carry_no_data_and_the_routes_behind_them_stay_locked(tmp_path: Path, dist: Path) -> None:
    client, _ = _client(tmp_path, dist)
    assert client.get("/app/trade-desk").status_code == 200
    for route in ("/v1/stats", "/v1/intents/pending", "/v1/app/status", "/v1/app/ledger", "/v1/app/prefs"):
        assert client.get(route).status_code == 401, route


def test_app_pages_are_not_rewritten_as_legacy_paths(tmp_path: Path, dist: Path) -> None:
    client, _ = _client(tmp_path, dist)
    # /app/settings would become /v1/app/settings under the legacy rewrite; it must stay a page.
    assert "<div id=root>" in client.get("/app/settings").text
    # a path that is not a page keeps the legacy behaviour
    assert client.get("/stats", headers=_h(FULL)).status_code == 200


def test_assets_are_served_and_cannot_escape_the_build(tmp_path: Path, dist: Path) -> None:
    client, _ = _client(tmp_path, dist)
    r = client.get("/assets/app-abc123.js")
    assert r.status_code == 200 and "immutable" in r.headers["cache-control"]
    for bad in ("/assets/../index.html", "/assets/%2e%2e/%2e%2e/secret.txt", "/assets/nope.js"):
        assert client.get(bad).status_code == 404, bad


def test_the_real_build_serves_every_asset_it_names_and_runs_under_the_csp(tmp_path: Path) -> None:
    """The built app (CI builds it before this slice; locally, `npm run build` in webhud/)."""
    import os

    built = Path(os.environ.get("TRADECARD_WEB_APP") or ROOT / "webhud" / "dist")
    if not (built / "index.html").is_file():
        pytest.skip("webhud/dist is not built (cd webhud && npm ci && npm run build)")
    client, _ = _client(tmp_path, built)
    page = client.get("/app/trade-desk")
    assert page.status_code == 200 and "script-src 'self'" in page.headers["content-security-policy"]
    # Under script-src 'self' an inline script would be blocked: every script must be a file.
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", page.text, re.S)
    assert scripts and all('src="' in attrs and not body.strip() for attrs, body in scripts), scripts
    named = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
    assert any(n.endswith(".js") for n in named) and any(n.endswith(".css") for n in named), named
    for asset in named:
        r = client.get(asset)
        assert r.status_code == 200 and r.content, asset


def test_an_unbuilt_app_says_how_to_build_it(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    r = client.get("/app")
    assert r.status_code == 404 and "npm run build" in r.text and "/desk" in r.text


def test_no_page_shadows_the_legacy_alias_of_a_v1_route(tmp_path: Path, dist: Path) -> None:
    # Unversioned paths still reach /v1 during the deprecation window (/device -> /v1/device), and a
    # page is served ahead of that rewrite, so a page at such a path would hide the route from old clients.
    client, _ = _client(tmp_path, dist)
    v1 = [p for p in client.get("/openapi.json").json()["paths"] if p.startswith("/v1/")]
    for page in app_paths():
        for route in v1:
            pattern = re.sub(r"\\\{[^}]+\\\}", "[^/]+", re.escape(route[3:]))
            assert not re.fullmatch(pattern, page), f"page {page} shadows {route}"
    assert client.get("/device", headers=_h(FULL)).headers["content-type"].startswith("application/json")


def test_a_path_outside_the_contract_is_not_a_page(tmp_path: Path, dist: Path) -> None:
    client, _ = _client(tmp_path, dist)
    assert client.get("/app/not-a-page", headers=_h(FULL)).status_code == 404


# --------------------------------------------------------------------------------------------- #
# /v1/app                                                                                       #
# --------------------------------------------------------------------------------------------- #

def test_whoami_names_the_scope(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    assert client.get("/v1/app/whoami", headers=_h(FULL)).json()["scope"] == "full"
    body = client.get("/v1/app/whoami", headers=_h(READ)).json()
    assert body["scope"] == "read" and body["contract"] == CONTRACT["version"] and body["product"] == "WebHUD"
    assert client.get("/v1/app/whoami").json()["scope"] == "none"
    assert client.get("/v1/app/whoami", headers=_h("wrong")).json()["scope"] == "none"
    assert client.get("/v1/app/whoami", headers={"Authorization": FULL}).json()["scope"] == "none"
    open_client, _ = _client(tmp_path, auth=None)
    assert open_client.get("/v1/app/whoami").json()["scope"] == "open"


def test_status_is_full_scope_and_reads_the_sentinels_without_touching_them(tmp_path: Path) -> None:
    client, state = _client(tmp_path)
    assert client.get("/v1/app/status", headers=_h(READ)).status_code == 401
    body = client.get("/v1/app/status", headers=_h(FULL)).json()
    checks = {c["id"]: c for c in body["checks"]}
    assert checks["kill_money"]["ok"] is True and checks["kill_paper"]["ok"] is True
    assert {"state", "mode", "card", "books", "desk", "catalogue", "app_db", "web_app"} <= set(checks)
    assert body["tokens"] == {"full": True, "read": True}
    assert FULL not in json.dumps(body) and READ not in json.dumps(body)
    (state / "HALTED").write_text("test", encoding="utf-8")
    (state / "HALTED_PAPER").write_text("test", encoding="utf-8")
    checks = {c["id"]: c for c in client.get("/v1/app/status", headers=_h(FULL)).json()["checks"]}
    assert checks["kill_money"]["ok"] is False and "human" in checks["kill_money"]["fix"].lower()
    assert checks["kill_paper"]["ok"] is False
    assert (state / "HALTED").exists() and (state / "HALTED_PAPER").exists()


def test_status_check_rows_are_whole(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    for c in client.get("/v1/app/status", headers=_h(FULL)).json()["checks"]:
        assert set(c) == {"id", "label", "ok", "detail", "fix"}
        assert c["ok"] in (True, False, None)
        if c["ok"] is False:
            assert c["fix"], f"{c['id']} fails with no way forward"


def test_ledger_lists_newest_first_and_verifies_each_chain(tmp_path: Path) -> None:
    client, state = _client(tmp_path)
    assert client.get("/v1/app/ledger", headers=_h(FULL)).json()["rows"] == []
    led = Ledger(state / "ledger", stream="kraken", session_id="s1", fsync=False)
    led.append("SESSION_STARTED", {"venue": "kraken"})
    led.append("RISK_REJECTED", {"reason": "heat cap", "nested": {"dropped": True}}, intent_id="i-1")
    led.append("SESSION_STOPPED", {})
    body = client.get("/v1/app/ledger", headers=_h(FULL)).json()
    assert [r["event"] for r in body["rows"]] == ["SESSION_STOPPED", "RISK_REJECTED", "SESSION_STARTED"]
    assert body["streams"] == [{**body["streams"][0], "stream": "kraken", "rows": 3, "chain_ok": True}]
    rejected = body["rows"][1]
    assert rejected["intent_id"] == "i-1" and rejected["payload"] == {"reason": "heat cap"}
    alerts = client.get("/v1/app/ledger?alerts=true", headers=_h(FULL)).json()["rows"]
    assert [r["event"] for r in alerts] == ["RISK_REJECTED"]
    only = client.get("/v1/app/ledger?event=SESSION_STARTED,SESSION_STOPPED&limit=1", headers=_h(FULL)).json()
    assert len(only["rows"]) == 1 and only["total"] == 2
    assert client.get("/v1/app/ledger", headers=_h(READ)).status_code == 401


def test_ledger_reports_a_broken_chain_and_leaves_it(tmp_path: Path) -> None:
    client, state = _client(tmp_path)
    led = Ledger(state / "ledger", stream="ib", fsync=False)
    led.append("SESSION_STARTED", {})
    led.append("SESSION_STOPPED", {})
    f = next((state / "ledger").glob("*.ib.jsonl"))
    lines = f.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["payload"] = {"edited": True}
    f.write_text("\n".join([json.dumps(tampered), lines[1]]) + "\n", encoding="utf-8")
    before = f.read_bytes()
    stream = client.get("/v1/app/ledger", headers=_h(FULL)).json()["streams"][0]
    assert stream["chain_ok"] is False and stream["detail"]
    assert f.read_bytes() == before


def test_prefs_layouts_onboarding_round_trip(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    h = _h(FULL)
    assert client.put("/v1/app/prefs", json={"theme": "dark"}, headers=h).json()["theme"] == "dark"
    assert client.put("/v1/app/prefs", json={"theme": "neon"}, headers=h).status_code == 422
    assert client.put("/v1/app/prefs", json={"theme": "light"}, headers=_h(READ)).status_code == 401
    panels = [{"i": "equity", "type": "meter", "x": 0, "y": 0, "w": 4, "h": 3}]
    r = client.put("/v1/app/layouts/main", json={"name": "Main", "panels": panels}, headers=h)
    assert r.status_code == 200 and r.json()["panels"] == panels
    assert client.put("/v1/app/layouts/main", json={"name": "Main", "panels": []}, headers=h).status_code == 422
    assert [x["id"] for x in client.get("/v1/app/layouts", headers=h).json()["layouts"]] == ["main"]
    assert client.delete("/v1/app/layouts/main", headers=h).status_code == 200
    assert client.delete("/v1/app/layouts/main", headers=h).status_code == 404
    out = client.put("/v1/app/onboarding/connect", json={"done": True}, headers=h).json()
    assert out["steps"]["connect"] is not None
    assert client.put("/v1/app/onboarding/skip", json={}, headers=h).status_code == 422
    # No body marks the step done; done=false reopens it.
    assert client.put("/v1/app/onboarding/card", headers=h).json()["steps"]["card"] is not None
    assert client.put("/v1/app/onboarding/card", json={"done": False}, headers=h).json()["steps"]["card"] is None
    ob = client.get("/v1/app/onboarding", headers=h).json()
    assert ob["steps"]["connect"] and "checks" in ob["status"]


def test_without_an_app_database_writes_answer_503(tmp_path: Path) -> None:
    client, _ = _client(tmp_path, store=False)
    r = client.put("/v1/app/prefs", json={"theme": "dark"}, headers=_h(FULL))
    assert r.status_code == 503 and "app database" in r.json()["detail"]
    checks = {c["id"]: c for c in client.get("/v1/app/status", headers=_h(FULL)).json()["checks"]}
    assert checks["app_db"]["ok"] is False and checks["app_db"]["fix"]


def test_the_app_writes_only_its_own_state(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    writes = sorted((r.path, m) for r in client.app.routes if getattr(r, "path", "").startswith("/v1/app")
                    for m in getattr(r, "methods", set()) if m in ("POST", "PUT", "PATCH", "DELETE"))
    assert writes == [("/v1/app/layouts/{layout_id}", "DELETE"), ("/v1/app/layouts/{layout_id}", "PUT"),
                      ("/v1/app/onboarding/{step}", "PUT"), ("/v1/app/prefs", "PUT")]


# --------------------------------------------------------------------------------------------- #
# the web app is built from the same contract                                                   #
# --------------------------------------------------------------------------------------------- #

WEB = ROOT / "webhud" / "src"


@pytest.mark.skipif(not WEB.is_dir(), reason="webhud/ is not in this checkout")
def test_the_web_app_router_is_the_contract() -> None:
    contract_ts = (WEB / "lib" / "contract.ts").read_text(encoding="utf-8")
    assert "contracts/webhud_routes.v1.json" in contract_ts, "the app must import the contract, not copy it"
    routes_tsx = (WEB / "routes.tsx").read_text(encoding="utf-8")
    assert "ROUTES.filter" in routes_tsx and "<Gate scope={route.scope}>" in routes_tsx
    pages = (WEB / "pages" / "index.ts").read_text(encoding="utf-8")
    origins = {r["origin"] for r in CONTRACT["routes"]}
    keys = set(re.findall(r'^\s*"([^"]+\.tsx(?:#\w+)?)"\s*:', pages, flags=re.M))
    assert keys == origins, f"pages without a contract row {keys - origins}, rows without a page {origins - keys}"


@pytest.mark.skipif(not WEB.is_dir(), reason="webhud/ is not in this checkout")
def test_the_web_app_calls_only_webhud_routes() -> None:
    called: set[str] = set()
    for f in WEB.rglob("*.ts*"):
        called |= set(re.findall(r"""['"`](/v1/[A-Za-z0-9_/{}.\-$]*)""", f.read_text(encoding="utf-8")))
    # `${x}` after a slash is a path parameter; anywhere else it builds a query string.
    client_paths = {_template(re.sub(r"\$\{.*$", "", re.sub(r"/\$\{.*$", "/{x}", p))).rstrip("/") for p in called}
    reg = CardRegistry()
    app = create_app(InMemoryApprovalStore(reg), reg, app_store=WebAppStore("sqlite://"))
    served = {_template(getattr(r, "path", "")) for r in app.routes}
    unknown = sorted(p for p in client_paths if p not in served and not any(s.startswith(p + "/") for s in served))
    assert not unknown, f"the web app calls routes the WebHUD lacks: {unknown}"
    for f in WEB.rglob("*.ts*"):
        text = f.read_text(encoding="utf-8").lower()
        for banned in ("emergent", "stripe", "/auth/", "axios", "plotly", "localhost:8001"):
            assert banned not in text, f"{f.relative_to(ROOT)} still carries {banned}"



# --------------------------------------------------------------------------------------------- #
# the AI analyst paper desk: read-only                                                          #
# --------------------------------------------------------------------------------------------- #

def _file_thesis(state: Path, **over) -> str:
    from trading_live_claude.intel.analyst_desk import AnalystDesk, ThesisFiling
    body = {"analyst": "test-analyst", "symbol": "ACME", "company": "ACME Corp", "position": "long",
            "statement": "Margins expand as the mix shifts to software, and operating leverage follows.",
            "pillars": [{"name": f"Pillar {i}", "expectation": "It shows what it should"} for i in range(3)],
            "risks": ["Risk one", "Risk two", "Risk three"], "target": "Whatever the pillars imply",
            "stop_trigger": "Two quarters of decline", "conviction": "medium", "sources": ["A filing, dated"],
            "intent_ids": ["intent-1"]}
    body.update(over)
    return AnalystDesk(state / "ledger").file(ThesisFiling.model_validate(body))[0]


def test_the_analyst_desk_is_read_only_and_full_scope(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    for path in ("/v1/analysts", "/v1/analysts/catalysts"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=_h(READ)).status_code == 401
        assert client.get(path, headers=_h(FULL)).status_code == 200
        for verb in ("post", "put", "patch", "delete"):
            assert getattr(client, verb)(path, headers=_h(FULL)).status_code == 405, (verb, path)


def test_an_empty_desk_is_empty_and_writes_nothing(tmp_path: Path) -> None:
    client, state = _client(tmp_path)
    body = client.get("/v1/analysts", headers=_h(FULL)).json()
    assert body["theses"] == [] and body["totals"]["theses"] == 0 and body["chain"]["ok"] is True
    assert "No analyst has filed" in body["note"] and body["version"] == "analysts.v1"
    assert not (state / "ledger").exists(), "reading the desk must not create the ledger"
    assert client.get("/v1/analysts/catalysts", headers=_h(FULL)).json()["catalysts"] == []


def test_a_filed_thesis_is_read_back_with_its_chain_and_links(tmp_path: Path) -> None:
    client, state = _client(tmp_path)
    tid = _file_thesis(state)
    body = client.get("/v1/analysts", headers=_h(FULL)).json()
    assert [t["thesis_id"] for t in body["theses"]] == [tid] and body["chain"]["ok"] is True
    t = body["theses"][0]
    assert t["symbol"] == "ACME" and t["status"] == "open" and {s["status"] for s in t["scorecard"]} == {"pending"}
    assert t["links"] == [{"intent_id": "intent-1", "verdict": None}]
    assert "not advice" in body["framing"].lower()


def test_a_tampered_thesis_stream_is_reported_not_repaired(tmp_path: Path) -> None:
    client, state = _client(tmp_path)
    _file_thesis(state)
    f = next((state / "ledger").glob("*.thesis.jsonl"))
    before = f.read_text(encoding="utf-8")
    f.write_text(before.replace("Risk one", "Nothing can go wrong"), encoding="utf-8")
    tampered = f.read_text(encoding="utf-8")
    body = client.get("/v1/analysts", headers=_h(FULL)).json()
    assert body["chain"]["ok"] is False
    assert f.read_text(encoding="utf-8") == tampered, "a broken chain is reported, never repaired"


def test_the_analyst_pages_are_in_the_contract_and_drawn_in_the_space_theme(tmp_path: Path, dist: Path) -> None:
    client, _ = _client(tmp_path, dist)
    by_path = {r["path"]: r for r in CONTRACT["routes"]}
    for path in ("/app/analysts", "/app/analysts/catalysts"):
        assert by_path[path]["module"] == "analysts" and by_path[path]["scope"] == "full"
        assert all(p.startswith("/v1/analysts") for p in by_path[path]["reads"])
        assert 'data-theme="dark"' in client.get(path).text
