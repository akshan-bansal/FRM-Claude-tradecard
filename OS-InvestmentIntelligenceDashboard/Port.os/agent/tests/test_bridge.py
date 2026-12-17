"""The TradeCard bridge from the device's side: the WebHUD client, the card-screen check, the agent routes and the CLI.

A fake WebHUD on a loopback socket stands in for the real one. The trading repository runs the agent's client against
the real WebHUD (tests/test_portos_bridge.py there); here the contract file, when present, pins the field lists.
"""
from __future__ import annotations

import copy
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from portos_agent import __main__ as cli
from portos_agent import bridge
from portos_agent.bridge import BridgeError, WebHUDClient, check_url, parse_page
from portos_agent.card_check import CardReading, ReadingError, check_card, differences
from portos_agent.server import Agent, make_server
from portos_agent.state import DeviceState
from portos_agent.system import Actuator
from portos_agent.tokens import TEST_SECRET, Tokens

CONTRACT_FILE = Path(__file__).resolve().parents[4] / "contracts" / "portos_bridge.v1.json"
TOKEN = "bridge-token-5555555555"

VIEW = {"intent_id": "a-1", "fingerprint": "7F3A...91C2", "broker": "kraken", "action": "Buy", "symbol": "XBTCAD",
        "shares": "0.015", "entry": "98250.0000", "notional": "1473.75", "account": "paper-kraken", "mode": "paper",
        "issued_at": "2026-12-09T15:04:05+00:00", "expires_at": "2026-12-09T15:05:35+00:00"}


def _page(*views, cursor="1", more=False, unrenderable=()):
    return {"bridge_version": "1", "prompts": [dict(v) for v in views], "cursor": cursor, "more": more,
            "unrenderable": list(unrenderable)}


def _view(**over):
    return {**VIEW, **over}


class FakeWebHUD:
    """Serves GET /v1/bridge/prompts from a list of pages keyed by `since`; records every request."""

    def __init__(self):
        self.pages = {None: _page(VIEW)}
        self.requests = []
        self.status = 200
        self.raw = None
        self.redirect_to = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake.requests.append({"path": self.path, "auth": self.headers.get("Authorization")})
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    return self._send(401, b'{"detail":"auth required"}')
                if fake.redirect_to:
                    self.send_response(302)
                    self.send_header("Location", fake.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None
                if fake.raw is not None:
                    return self._send(fake.status, fake.raw)
                since = None
                if "since=" in self.path:
                    since = self.path.split("since=")[1].split("&")[0]
                return self._send(fake.status, json.dumps(fake.pages.get(since, _page())).encode())

            def _send(self, status, body):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def webhud():
    fake = FakeWebHUD()
    yield fake
    fake.close()


# ── the contract ─────────────────────────────────────────────────────────────

@pytest.mark.skipif(not CONTRACT_FILE.exists(), reason="the agent is outside the trading repository")
def test_the_client_agrees_with_the_contract():
    contract = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))
    assert contract["version"] == bridge.BRIDGE_VERSION
    assert contract["route"]["method"] == "GET" and contract["route"]["path"] == bridge.ROUTE
    assert tuple(contract["prompt_view"]) == bridge.PROMPT_VIEW_FIELDS
    assert tuple(contract["response"]) == bridge.RESPONSE_FIELDS
    assert tuple(contract["screen_fields"]) == bridge.SCREEN_FIELDS
    assert tuple(contract["never_carried"]) == bridge.NEVER_CARRIED
    page = parse_page(contract["example"])
    assert page.to_dict() == contract["example"]


def test_parse_page_refuses_what_is_outside_the_contract():
    good = _page(VIEW)
    assert parse_page(good).prompts[0].symbol == "XBTCAD"
    for mutate in (
        lambda p: p.update(bridge_version="2"),
        lambda p: p.pop("unrenderable"),
        lambda p: p.update(extra=1),
        lambda p: p.update(more="no"),
        lambda p: p.update(cursor=3),
        lambda p: p.update(prompts={}),
        lambda p: p.update(unrenderable=[1]),
        lambda p: p["prompts"][0].update(nonce="00"),
        lambda p: p["prompts"][0].update(canonical="a|b"),
        lambda p: p["prompts"][0].pop("fingerprint"),
        lambda p: p["prompts"][0].update(shares=0.015),
    ):
        bad = copy.deepcopy(good)
        mutate(bad)
        with pytest.raises(BridgeError):
            parse_page(bad)
    with pytest.raises(BridgeError):
        parse_page([])


@pytest.mark.parametrize("url,ok", [
    ("http://127.0.0.1:8787", True), ("http://localhost:8787/", True), ("http://[::1]:8787", True),
    ("https://shim.example:8443", True), ("http://shim.example:8787", False), ("http://192.168.1.5:8787", False),
    ("ftp://127.0.0.1", False), ("http://user:pw@127.0.0.1:8787", False), ("http://127.0.0.1:8787/v1", False),
    ("http://127.0.0.1:8787?x=1", False), ("127.0.0.1:8787", False), ("http://127.0.0.1:99999", False),
])
def test_check_url(url, ok):
    if ok:
        assert check_url(url).startswith(("http://", "https://"))
    else:
        with pytest.raises(BridgeError):
            check_url(url)


# ── the client ───────────────────────────────────────────────────────────────

def test_client_reads_the_queue_with_the_bridge_token(webhud):
    client = WebHUDClient(webhud.url, TOKEN)
    page = client.prompts(limit=10)
    assert [p.intent_id for p in page.prompts] == ["a-1"]
    assert webhud.requests[-1] == {"path": "/v1/bridge/prompts?limit=10", "auth": f"Bearer {TOKEN}"}
    assert TOKEN not in repr(client)


def test_client_follows_the_cursor_to_the_end_of_the_queue(webhud):
    webhud.pages = {None: _page(VIEW, cursor="c1", more=True),
                  "c1": _page(_view(intent_id="a-2"), cursor="c2", more=True),
                  "c2": _page(_view(intent_id="a-3"), cursor="c3")}
    assert [p.intent_id for p in WebHUDClient(webhud.url, TOKEN).pending()] == ["a-1", "a-2", "a-3"]
    webhud.pages = {None: _page(VIEW, cursor=None, more=True)}
    with pytest.raises(BridgeError, match="no cursor"):
        WebHUDClient(webhud.url, TOKEN).pending()


def test_client_errors(webhud):
    with pytest.raises(BridgeError, match="refused the bridge token"):
        WebHUDClient(webhud.url, "wrong").prompts()
    webhud.status, webhud.raw = 500, b"oops"
    with pytest.raises(BridgeError, match="500"):
        WebHUDClient(webhud.url, TOKEN).prompts()
    webhud.status, webhud.raw = 200, b"not json"
    with pytest.raises(BridgeError, match="not JSON"):
        WebHUDClient(webhud.url, TOKEN).prompts()
    with pytest.raises(BridgeError):
        WebHUDClient(webhud.url, "  ")
    dead = FakeWebHUD()
    dead.close()
    with pytest.raises(BridgeError, match="unreachable"):
        WebHUDClient(dead.url, TOKEN, timeout=1).prompts()


def test_client_never_follows_a_redirect(webhud):
    elsewhere = FakeWebHUD()
    try:
        webhud.redirect_to = elsewhere.url + "/v1/bridge/prompts"
        with pytest.raises(BridgeError, match="redirect"):
            WebHUDClient(webhud.url, TOKEN).prompts()
        assert elsewhere.requests == []          # the token went nowhere else
    finally:
        elsewhere.close()


# ── the card check ───────────────────────────────────────────────────────────

def _views(*overs):
    return [parse_page(_page(_view(**o))).prompts[0] for o in overs]


def _reading(**over):
    base = {"broker": "kraken", "action": "Buy", "symbol": "XBTCAD", "shares": "0.015", "entry": "98250.0000",
            "notional": "1473.75"}
    return CardReading.from_dict({**base, **over})


def test_the_card_matches_what_the_webhud_queued():
    result = check_card(_reading(), _views({}))
    assert result.ok and result.matches == ("a-1",) and result.pending == 1


def test_a_reading_is_compared_as_the_card_writes_it():
    reading = _reading(broker=" KRAKEN ", action="buy", shares="0.015sh", entry="@98,250", notional="$1,473.750")
    assert differences(reading, _views({})[0]) == []
    assert check_card(_reading(fingerprint="7f3a 91c2", account="PAPER-KRAKEN"), _views({})).ok


def test_a_different_figure_is_an_alarm_naming_the_field():
    result = check_card(_reading(notional="1474.75"), _views({}, {"intent_id": "a-2", "symbol": "ETHCAD"}))
    assert not result.ok and result.closest == "a-1" and result.mismatches == ("notional",)
    assert not check_card(_reading(symbol="ETHCAD", shares="0.15"), _views({})).ok
    assert check_card(_reading(fingerprint="0000...0000"), _views({})).mismatches == ("fingerprint",)
    assert check_card(_reading(account="live-1"), _views({})).mismatches == ("account",)


def test_nothing_pending_means_the_card_should_be_blank():
    result = check_card(_reading(), [])
    assert not result.ok and "nothing is pending" in result.reason


def test_twins_need_the_fingerprint_to_tell_apart():
    twins = _views({}, {"intent_id": "a-2", "fingerprint": "0000...1111"})
    both = check_card(_reading(), twins)
    assert both.ok and both.matches == ("a-1", "a-2") and "fingerprint" in both.reason
    assert check_card(_reading(fingerprint="0000...1111"), twins).matches == ("a-2",)


def test_an_unreadable_number_never_matches():
    result = check_card(_reading(entry="9825O"), _views({}))
    assert not result.ok and result.unreadable == ("entry",) and "entry" in result.mismatches
    assert not check_card(_reading(entry="NaN"), _views({"entry": "NaN"})).ok


@pytest.mark.parametrize("body", [
    [], {"broker": "kraken"}, {**VIEW}, {"broker": "kraken", "action": "Buy", "symbol": "X", "shares": True,
                                         "entry": "1", "notional": "1"},
    {"broker": "", "action": "Buy", "symbol": "X", "shares": "1", "entry": "1", "notional": "1"},
])
def test_a_bad_reading_is_refused(body):
    with pytest.raises(ReadingError):
        CardReading.from_dict(body)


# ── the agent's routes ───────────────────────────────────────────────────────

@pytest.fixture
def agent_api(tmp_path, webhud):
    servers = []

    def start(configured=True):
        tokens = Tokens(TEST_SECRET)
        client = WebHUDClient(webhud.url, TOKEN) if configured else None
        agent = Agent(DeviceState(tmp_path / f"state{len(servers)}"), tokens, Actuator(False), webhud=client)
        server = make_server(agent, "127.0.0.1", 0)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"

        def call(method, path, body=None, scope="viewer"):
            headers = {"Content-Type": "application/json"}
            if scope:
                headers["Authorization"] = f"Bearer {tokens.issue(scope)}"
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read() or b"{}")
        return call

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_the_agent_shows_the_queue_to_a_viewer(agent_api, webhud):
    api = agent_api()
    status, body = api("GET", "/v1/bridge/prompts?limit=5")
    assert status == 200 and body["prompts"][0]["intent_id"] == "a-1" and body["webhud"] == webhud.url == body["shim"]
    assert webhud.requests[-1]["path"] == "/v1/bridge/prompts?limit=5"
    assert api("GET", "/v1/bridge/prompts", scope=None)[0] == 401
    assert api("POST", "/v1/bridge/prompts", {})[0] == 405
    assert api("GET", "/v1/bridge/prompts?limit=0")[0] == 400
    assert api("GET", "/v1/bridge/check")[0] == 405


def test_the_agent_checks_a_card_reading(agent_api):
    api = agent_api()
    reading = {"broker": "kraken", "action": "Buy", "symbol": "XBTCAD", "shares": "0.015", "entry": "98250.0000",
               "notional": "1473.75"}
    status, body = api("POST", "/v1/bridge/check", reading)
    assert status == 200 and body["ok"] is True and body["matches"] == ["a-1"]
    status, body = api("POST", "/v1/bridge/check", {**reading, "shares": "1.5"})
    assert status == 200 and body["ok"] is False and body["mismatches"] == ["shares"]
    assert api("POST", "/v1/bridge/check", {"broker": "kraken"})[0] == 400


def test_the_agent_without_a_webhud_says_so(agent_api):
    api = agent_api(configured=False)
    status, body = api("GET", "/v1/bridge/prompts")
    assert status == 503 and "--webhud-url" in body["error"]


def test_the_agent_reports_a_webhud_it_cannot_read(agent_api, webhud):
    api = agent_api()
    webhud.status, webhud.raw = 200, json.dumps({**_page(VIEW), "bridge_version": "9"}).encode()
    status, body = api("GET", "/v1/bridge/prompts")
    assert status == 502 and "version" in body["error"]


# ── the CLI ──────────────────────────────────────────────────────────────────

def _cli(monkeypatch, argv, env=None):
    for key in (cli.WEBHUD_URL_ENV, cli.WEBHUD_TOKEN_ENV, cli.WEBHUD_TOKEN_FILE_ENV):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    return cli.main(argv)


CHECK = ["--broker", "kraken", "--action", "Buy", "--symbol", "XBTCAD", "--shares", "0.015", "--entry", "98250",
         "--notional", "1473.75"]


def test_cli_check_exit_codes(monkeypatch, webhud, tmp_path, capsys):
    env = {cli.WEBHUD_TOKEN_ENV: TOKEN}
    assert _cli(monkeypatch, ["bridge", "check", "--webhud-url", webhud.url, *CHECK], env) == 0
    assert json.loads(capsys.readouterr().out)["matches"] == ["a-1"]
    wrong = [*CHECK[:-1], "9999"]
    assert _cli(monkeypatch, ["bridge", "check", "--webhud-url", webhud.url, *wrong], env) == 1
    assert json.loads(capsys.readouterr().out)["mismatches"] == ["notional"]
    assert _cli(monkeypatch, ["bridge", "check", "--webhud-url", webhud.url, *CHECK]) == 2       # no token
    assert "bridge token" in capsys.readouterr().err
    (tmp_path / "tok").write_text(TOKEN + "\n")
    assert _cli(monkeypatch, ["bridge", "prompts", "--webhud-token-file", str(tmp_path / "tok")],
                {cli.WEBHUD_URL_ENV: webhud.url}) == 0
    assert json.loads(capsys.readouterr().out)["prompts"][0]["symbol"] == "XBTCAD"
    both = {cli.WEBHUD_TOKEN_ENV: TOKEN, cli.WEBHUD_TOKEN_FILE_ENV: str(tmp_path / "tok")}
    assert _cli(monkeypatch, ["bridge", "prompts", "--webhud-url", webhud.url], both) == 2
    assert _cli(monkeypatch, ["bridge", "prompts", "--webhud-url", "http://10.0.0.9:8787"], env) == 2


def test_serve_refuses_a_webhud_url_without_a_token(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="bridge token"):
        _cli(monkeypatch, ["serve", "--test-secret", "--state-dir", str(tmp_path), "--port", "0",
                           "--webhud-url", "http://127.0.0.1:8787"])
