"""The Port.os bridge: GET /v1/bridge/prompts, its token scope, and agreement with contracts/portos_bridge.v1.json.

No network and no broker: prompts are published straight into an in-memory store, as the WebHUD tests do.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trading_live_claude.execution import approval_cli
from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore, fingerprint
from trading_live_claude.execution.approval_asgi import SPEC_VERSION, create_app
from trading_live_claude.execution.portos_bridge import (
    BRIDGE_VERSION,
    NEVER_CARRIED,
    SCREEN_FIELDS,
    PromptView,
    Unrenderable,
    prompt_view,
    prompt_views,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / "contracts/portos_bridge.v1.json").read_text(encoding="utf-8"))
FULL, READ, BRIDGE = "full-token-0123456789", "read-token-9876543210", "bridge-token-5555555555"
INTENT = {"symbol": "AAA", "action": "Buy", "shares": 3, "entry": 10.5, "stop": 9.0, "target": 12.0,
          "strategy": "t", "risk_dollars": 4.5, "account_number": "p1", "broker": "ib", "ttl_seconds": 30,
          "thesis": "a thesis the bridge must not carry"}


def _app(tmp_path: Path, *, auth: str | None = FULL, read: str | None = READ, bridge: str | None = BRIDGE):
    reg = CardRegistry()
    store = InMemoryApprovalStore(reg)
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    app = create_app(store, reg, auth_token=auth, metrics_token=read, bridge_token=bridge, state_dir=state,
                     writeup_dir=tmp_path / "writeups")
    return TestClient(app), store


def _h(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _publish(client: TestClient, **over) -> dict:
    r = client.post("/v1/intents", json={**INTENT, **over}, headers=_h(FULL))
    assert r.status_code == 201, r.text
    return r.json()


# --------------------------------------------------------------------------------------------- #
# the contract                                                                                  #
# --------------------------------------------------------------------------------------------- #

def test_the_model_agrees_with_the_contract() -> None:
    assert CONTRACT["version"] == BRIDGE_VERSION
    assert list(PromptView.model_fields) == list(CONTRACT["prompt_view"])
    assert list(SCREEN_FIELDS) == CONTRACT["screen_fields"]
    assert list(NEVER_CARRIED) == CONTRACT["never_carried"]
    assert not set(NEVER_CARRIED) & set(PromptView.model_fields)
    assert CONTRACT["route"]["path"] == "/v1/bridge/prompts"
    example = CONTRACT["example"]
    assert set(example) == set(CONTRACT["response"])
    for view in example["prompts"]:
        PromptView(**view)                     # the example is a valid view: every field, nothing extra


def test_a_view_refuses_extra_or_missing_fields() -> None:
    view = dict(CONTRACT["example"]["prompts"][0])
    with pytest.raises(ValidationError):
        PromptView(**view, nonce="00")
    del view["fingerprint"]
    with pytest.raises(ValidationError):
        PromptView(**view)


# --------------------------------------------------------------------------------------------- #
# the route                                                                                     #
# --------------------------------------------------------------------------------------------- #

def test_the_view_is_cut_from_the_signed_bytes(tmp_path: Path) -> None:
    client, _ = _app(tmp_path)
    published = _publish(client)
    r = client.get("/v1/bridge/prompts", headers=_h(BRIDGE))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["bridge_version"] == "1" and body["unrenderable"] == [] and body["more"] is False
    (view,) = body["prompts"]
    assert set(view) == set(CONTRACT["prompt_view"])
    signed = published["canonical"].split("|")
    assert [view[k] for k in (*SCREEN_FIELDS, "account", "intent_id")] == signed[:8]
    assert view["shares"] == "3" and view["entry"] == "10.5000" and view["notional"] == "31.50"
    assert view["fingerprint"] == published["fingerprint"] == fingerprint(published["canonical"].encode())
    assert view["mode"] == "paper"
    text = r.text
    for secret in (published["nonce"], published["canonical"], INTENT["thesis"]):
        assert secret not in text


def test_the_cursor_pages_like_the_pending_route(tmp_path: Path) -> None:
    client, _ = _app(tmp_path)
    for sym in ("AAA", "BBB", "CCC"):
        _publish(client, symbol=sym)
    first = client.get("/v1/bridge/prompts", params={"limit": 2}, headers=_h(BRIDGE)).json()
    assert [p["symbol"] for p in first["prompts"]] == ["AAA", "BBB"] and first["more"] is True
    rest = client.get("/v1/bridge/prompts", params={"since": first["cursor"]}, headers=_h(BRIDGE)).json()
    assert [p["symbol"] for p in rest["prompts"]] == ["CCC"] and rest["more"] is False
    pending = client.get("/v1/intents/pending", params={"limit": 2}, headers=_h(FULL)).json()
    assert pending["cursor"] == first["cursor"]


def test_a_prompt_the_card_cannot_parse_is_named_not_shown(tmp_path: Path) -> None:
    client, store = _app(tmp_path)
    good = _publish(client)
    bad = store.pending()[0]
    broken = replace(bad, intent_id="x-1", canonical=bad.canonical + "|extra")
    with pytest.raises(Unrenderable):
        prompt_view(broken)
    with pytest.raises(Unrenderable):
        prompt_view(replace(bad, intent_id="someone-else"))
    views = prompt_views([bad, broken])
    assert [v.intent_id for v in views.prompts] == [good["intent_id"]] and views.unrenderable == ["x-1"]


# --------------------------------------------------------------------------------------------- #
# scope                                                                                         #
# --------------------------------------------------------------------------------------------- #

def test_the_bridge_token_opens_the_bridge_and_nothing_else(tmp_path: Path) -> None:
    client, _ = _app(tmp_path)
    _publish(client)
    assert client.get("/v1/bridge/prompts", headers=_h(BRIDGE)).status_code == 200
    assert client.get("/v1/bridge/prompts", headers=_h(FULL)).status_code == 200
    for path in ("/v1/intents/pending", "/v1/stats", "/v1/passbook", "/v1/device", "/metrics", "/v1/hud/page"):
        assert client.get(path, headers=_h(BRIDGE)).status_code == 401, path
    assert client.post("/v1/intents", json=INTENT, headers=_h(BRIDGE)).status_code == 401
    assert client.post("/v1/card/register", json={"card_id": "c", "pubkey_pem": "x"},
                       headers=_h(BRIDGE)).status_code == 401


def test_other_tokens_do_not_open_the_bridge(tmp_path: Path) -> None:
    client, _ = _app(tmp_path)
    assert client.get("/v1/bridge/prompts", headers=_h(READ)).status_code == 401
    assert client.get("/v1/bridge/prompts").status_code == 401
    assert client.get("/v1/bridge/prompts", headers=_h("nope")).status_code == 401
    assert client.get("/v1/bridge/prompts", headers={"Authorization": BRIDGE}).status_code == 401


def test_the_bridge_is_read_only(tmp_path: Path) -> None:
    client, _ = _app(tmp_path)
    for method in ("post", "put", "delete", "patch"):
        r = getattr(client, method)("/v1/bridge/prompts", headers=_h(FULL))
        assert r.status_code == 405, method


def test_without_a_bridge_token_only_the_full_token_opens_it(tmp_path: Path) -> None:
    client, _ = _app(tmp_path, bridge=None)
    assert client.get("/v1/bridge/prompts", headers=_h(FULL)).status_code == 200
    assert client.get("/v1/bridge/prompts", headers=_h(BRIDGE)).status_code == 401


def test_the_route_is_in_the_published_spec(tmp_path: Path) -> None:
    client, _ = _app(tmp_path)
    spec = client.get("/openapi.json").json()
    assert spec["info"]["version"] == SPEC_VERSION                   # the bridge arrived in 1.2.0
    assert tuple(int(x) for x in SPEC_VERSION.split(".")) >= (1, 2, 0)
    assert "get" in spec["paths"]["/v1/bridge/prompts"]
    assert set(spec["paths"]["/v1/bridge/prompts"]) == {"get"}


# --------------------------------------------------------------------------------------------- #
# the CLI                                                                                       #
# --------------------------------------------------------------------------------------------- #

def _clean_env(monkeypatch) -> None:
    for k in list(os.environ):
        if k.startswith("TRADECARD_"):
            monkeypatch.delenv(k)


def _run_cli(monkeypatch, argv: list[str]) -> dict:
    seen: dict = {}
    monkeypatch.setattr(approval_cli, "run_webhud", lambda store, registry, **kw: seen.update(kw))
    approval_cli.main(argv)
    return seen


def test_cli_passes_the_bridge_token(tmp_path: Path, monkeypatch) -> None:
    _clean_env(monkeypatch)
    (tmp_path / "bridge").write_text(BRIDGE + "\n")
    monkeypatch.setenv("TRADECARD_BRIDGE_TOKEN_FILE", str(tmp_path / "bridge"))
    kw = _run_cli(monkeypatch, ["--auth-token", FULL, "--metrics-token", READ])
    assert kw["bridge_token"] == BRIDGE and kw["auth_token"] == FULL and kw["metrics_token"] == READ


@pytest.mark.parametrize("argv", [
    ["--auth-token", "same", "--bridge-token", "same"],                              # bridge == full
    ["--auth-token", "a", "--metrics-token", "same", "--bridge-token", "same"],      # bridge == read
    ["--auth-token", "a", "--bridge-token", "b", "--bridge-token-file", "/nope"],    # both
])
def test_cli_refuses_unsafe_bridge_tokens(monkeypatch, argv) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, argv)


# --------------------------------------------------------------------------------------------- #
# end to end: the Port.os agent's own client against the real WebHUD on a socket                 #
# --------------------------------------------------------------------------------------------- #

AGENT_DIR = ROOT / "OS-InvestmentIntelligenceDashboard" / "Port.os" / "agent"


def test_the_portos_agent_reads_the_real_webhud(tmp_path: Path, monkeypatch) -> None:
    import socket
    import time
    import urllib.error
    import urllib.request

    from trading_live_claude.execution.approval_server import start_webhud_thread

    monkeypatch.syspath_prepend(str(AGENT_DIR))
    from portos_agent.bridge import BridgeError, WebHUDClient
    from portos_agent.card_check import CardReading, check_card

    reg = CardRegistry()
    store = InMemoryApprovalStore(reg)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    start_webhud_thread(store, reg, "127.0.0.1", port, writeup_dir=tmp_path, auth_token=FULL,
                      metrics_token=READ, bridge_token=BRIDGE, state_dir=tmp_path)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/healthz", timeout=1).close()
            break
        except (urllib.error.URLError, OSError):
            time.sleep(0.05)

    body = json.dumps({**INTENT, "broker": "kraken", "symbol": "XBTCAD", "shares": 0.015, "entry": 98250.0}).encode()
    req = urllib.request.Request(url + "/v1/intents", data=body, method="POST",
                                 headers={"Content-Type": "application/json", **_h(FULL)})
    with urllib.request.urlopen(req, timeout=5) as resp:
        published = json.loads(resp.read())

    client = WebHUDClient(url, BRIDGE)
    (view,) = client.pending()
    assert view.intent_id == published["intent_id"] and view.fingerprint == published["fingerprint"]
    # What the firmware puts on rows 0 to 4 is cut from the same signed string.
    broker, action, symbol, shares, entry, notional = published["canonical"].split("|")[:6]
    on_screen = {"broker": broker, "action": action, "symbol": symbol, "shares": f"{shares}sh", "entry": f"@{entry}",
                 "notional": f"${notional}"}
    assert check_card(CardReading.from_dict(on_screen), [view]).ok
    tampered = check_card(CardReading.from_dict({**on_screen, "shares": "1.5sh"}), [view])
    assert not tampered.ok and tampered.mismatches == ("shares",)

    with pytest.raises(BridgeError, match="refused"):
        WebHUDClient(url, READ).prompts()          # the metrics token does not open the bridge
