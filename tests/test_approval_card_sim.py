"""WYSIWYS checks in the laptop card simulator (mirrors the firmware logic)."""
from __future__ import annotations

import contextlib
import importlib.util
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import respx

from trading_live_claude.brokers.models import OrderAction
from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore
from trading_live_claude.execution.router import OrderIntent

_SIM_PATH = Path(__file__).resolve().parent.parent / "scripts" / "approval_card_sim.py"
_spec = importlib.util.spec_from_file_location("approval_card_sim", _SIM_PATH)
assert _spec and _spec.loader
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)


@pytest.fixture
def prompt() -> dict:
    store = InMemoryApprovalStore(CardRegistry())
    intent = OrderIntent(
        symbol="XIC.TO", action=OrderAction.BUY, shares=10, entry=31.05,
        stop=30.5, target=32.0, strategy="test", risk_dollars=5.5,
        account_number="PAPER-001", symbolId=1,
    )
    return store.publish(intent, mode="paper", broker="ib", ttl_seconds=30).to_dict()


def test_genuine_prompt_parses_to_the_signed_fields(prompt: dict) -> None:
    signed = sim.parse_canonical(prompt)
    assert signed is not None
    assert signed["broker"] == "ib"
    assert signed["symbol"] == "XIC.TO"
    assert int(signed["shares"]) == 10
    assert signed["intent_id"] == prompt["intent_id"]
    assert signed["nonce"] == prompt["nonce"]


def test_display_comes_from_signed_bytes_not_json_fields(prompt: dict) -> None:
    signed = sim.parse_canonical(prompt)
    assert signed is not None
    spoofed = {**prompt, "symbol": "TSLA", "shares": 1, "notional_usd": 1.0, "broker": "kraken"}
    line = sim.render_prompt(spoofed, signed)
    assert "XIC.TO" in line and "[IB]" in line and "10sh" in line
    assert "TSLA" not in line and "KRAKEN" not in line


def test_fractional_crypto_quantity_is_displayed_as_signed() -> None:
    store = InMemoryApprovalStore(CardRegistry())
    intent = OrderIntent(
        symbol="BTC/USD", action=OrderAction.BUY, shares=0.05, entry=42000.0,  # type: ignore[arg-type]
        stop=41000.0, target=44000.0, strategy="macd", risk_dollars=50.0,
        account_number="K1", symbolId=1,
    )
    p = store.publish(intent, mode="paper", broker="kraken", ttl_seconds=30).to_dict()
    signed = sim.parse_canonical(p)
    assert signed is not None and signed["shares"] == "0.05"
    assert "0.05sh" in sim.render_prompt(p, signed)


def test_a_signed_limit_is_a_tenth_field_and_is_shown(prompt: dict) -> None:
    capped = {**prompt, "canonical": "ib|Buy|XIC.TO|10|31.0500|310.50|PAPER-001|iid|nonce|31.3600", "intent_id": "iid"}
    signed = sim.parse_canonical(capped)
    assert signed is not None and signed["limit"] == "31.3600"
    assert "LIMIT $31.3600" in sim.render_prompt({**capped, "expires_at": "2099-01-01T00:00:00+00:00",
                                                  "risk_dollars": 1.0, "strategy": "s"}, signed)


def test_canonical_bound_to_another_intent_is_refused(prompt: dict) -> None:
    assert sim.parse_canonical({**prompt, "intent_id": "some-other-intent"}) is None


@pytest.mark.parametrize("canonical", [
    "",
    "ib|Buy|XIC.TO|10",
    "ib|Buy|XIC.TO|10|31.0500|310.50|PAPER-001|iid|nonce|extra",       # a tenth field must be a price
    "ib|Buy|XIC.TO|10|31.0500|310.50|PAPER-001|iid|nonce|31.36|extra",
    "ib|Buy||10|31.0500|310.50|PAPER-001|iid|nonce",
])
def test_malformed_canonical_is_refused(prompt: dict, canonical: str) -> None:
    assert sim.parse_canonical({**prompt, "canonical": canonical, "intent_id": "iid"}) is None


# --- error-body decoding (2026-09-17) --------------------------------------
# The HTTP helpers did json.loads(e.read()) on the error path, so a WebHUD 500 — which uvicorn
# returns as text/plain "Internal Server Error" — raised JSONDecodeError and killed the whole card
# process, hiding the status code and making a server bug look like a client crash.

def test_decode_non_json_body_does_not_raise() -> None:
    assert sim._decode(b"Internal Server Error") == {"error": "Internal Server Error"}


def test_decode_empty_body() -> None:
    assert sim._decode(b"") == {}
    assert sim._decode(b"   \n") == {}


def test_decode_json_object_passes_through() -> None:
    assert sim._decode(b'{"detail": "nope"}') == {"detail": "nope"}


def test_decode_json_non_object_is_wrapped() -> None:
    assert sim._decode(b"[1, 2]") == {"data": [1, 2]}


def test_decode_truncates_a_huge_html_error_page() -> None:
    body = ("<html>" + "x" * 5000).encode()
    out = sim._decode(body)
    assert len(out["error"]) == 500


def test_decode_tolerates_invalid_utf8() -> None:
    assert "error" in sim._decode(b"\xff\xfe broken")


@pytest.fixture(autouse=True)
def _fresh_card_connection():
    """Each test starts and ends without the simulator's pooled keep-alive connection."""
    sim._drop_client()
    yield
    sim._drop_client()


@respx.mock
def test_helpers_return_status_zero_when_webhud_is_down() -> None:
    """A refused connection must be a reportable status, not an exception out of _get/_post."""
    respx.get("http://127.0.0.1:1/v1/intents/pending").mock(
        side_effect=httpx.ConnectError("[Errno 111] Connection refused"))
    respx.post("http://127.0.0.1:1/v1/card/register").mock(
        side_effect=httpx.ConnectError("[Errno 111] Connection refused"))
    status, body = sim._get("http://127.0.0.1:1/v1/intents/pending")
    assert status == 0 and "refused" in body["error"]
    status, body = sim._post("http://127.0.0.1:1/v1/card/register", {"a": 1})
    assert status == 0 and "refused" in body["error"]


@respx.mock
def test_error_status_surfaces_instead_of_crashing() -> None:
    """A 500 with a text/plain body comes back as (500, {"error": ...})."""
    respx.get("http://x/v1/intents/pending").mock(
        return_value=httpx.Response(500, text="Internal Server Error"))
    status, body = sim._get("http://x/v1/intents/pending")
    assert status == 500
    assert body == {"error": "Internal Server Error"}


def test_transport_error_covers_a_raw_connection_reset() -> None:
    """A reset mid-read is an OSError but NOT a URLError — it used to escape and kill the card."""
    label = sim._transport_error(ConnectionResetError(10054, "forcibly closed"))
    assert label.startswith("ConnectionResetError")


@respx.mock
def test_get_survives_a_connection_reset() -> None:
    respx.get("http://127.0.0.1:8787/v1/intents/pending").mock(
        side_effect=ConnectionResetError(10054, "forcibly closed by the remote host"))
    status, body = sim._get("http://127.0.0.1:8787/v1/intents/pending")
    assert status == 0
    assert "ConnectionResetError" in body["error"]


@respx.mock
def test_get_survives_a_reset_as_httpx_reports_it() -> None:
    respx.get("http://127.0.0.1:8787/v1/intents/pending").mock(
        side_effect=httpx.ReadError("[Errno 104] Connection reset by peer"))
    status, body = sim._get("http://127.0.0.1:8787/v1/intents/pending")
    assert status == 0
    assert body["error"].startswith("ReadError")


# --------------------------------------------------------------------------- #
# keep-alive: one connection for polls and responses                          #
# --------------------------------------------------------------------------- #

class _LocalWebHUD:
    """A loopback HTTP/1.1 server that records which client connection carried each request."""

    def __init__(self, *, port: int = 0, close_after_each: bool = False) -> None:
        self.peers: list[tuple[str, int]] = []
        self.conns: list[socket.socket] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                outer.conns.append(self.connection)

            def _reply(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                outer.peers.append(self.client_address)
                body = b'{"prompts": []}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if close_after_each:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            do_GET = _reply
            do_POST = _reply

            def log_message(self, *_a: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        for conn in self.conns:             # a restart drops the open keep-alive connections too
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)


def test_polls_and_responses_share_one_connection() -> None:
    webhud = _LocalWebHUD()
    try:
        for _ in range(3):
            assert sim._get(f"{webhud.url}/v1/intents/pending")[0] == 200
        assert sim._post(f"{webhud.url}/v1/intents/abc/response", {"decision": "ACCEPT"})[0] == 200
    finally:
        webhud.stop()
    assert len(webhud.peers) == 4
    assert len(set(webhud.peers)) == 1        # one TCP connection carried all four requests


def test_idle_limit_sits_under_the_webhuds_keep_alive_timeout() -> None:
    """The card must drop an idle connection before the WebHUD does, or a response sent after a long
    think could land on a connection the WebHUD has already closed."""
    import uvicorn

    webhud_timeout = uvicorn.Config(app=lambda *_a: None).timeout_keep_alive   # start_webhud_thread's
    assert 0 < sim.KEEPALIVE_IDLE_SECONDS < webhud_timeout


def test_an_idle_connection_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sim, "KEEPALIVE_IDLE_SECONDS", 0.05)
    webhud = _LocalWebHUD()
    try:
        assert sim._get(f"{webhud.url}/v1/intents/pending")[0] == 200
        time.sleep(0.2)                     # longer than the idle limit: the card thinking
        assert sim._post(f"{webhud.url}/v1/intents/abc/response", {"decision": "ACCEPT"})[0] == 200
    finally:
        webhud.stop()
    assert len(set(webhud.peers)) == 2


def test_a_webhud_that_closes_each_connection_is_ridden_out() -> None:
    webhud = _LocalWebHUD(close_after_each=True)
    try:
        assert sim._get(f"{webhud.url}/v1/intents/pending")[0] == 200
        assert sim._get(f"{webhud.url}/v1/intents/pending")[0] == 200
    finally:
        webhud.stop()
    assert len(set(webhud.peers)) == 2


def test_a_webhud_restart_is_ridden_out() -> None:
    """The pooled connection dies with the old WebHUD; the next poll reaches the new one."""
    first = _LocalWebHUD()
    assert sim._get(f"{first.url}/v1/intents/pending")[0] == 200
    first.stop()
    time.sleep(0.05)
    second = _LocalWebHUD(port=first.port)
    try:
        assert sim._get(f"{second.url}/v1/intents/pending")[0] == 200
    finally:
        second.stop()
    assert len(second.peers) == 1


def test_registration_does_not_claim_success_on_a_dead_webhud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Status 0 is a transport failure, not a server yes; the card must exit, not start polling."""
    monkeypatch.setattr(sim, "_post", lambda *_a, **_k: (0, {"error": "URLError: refused"}))
    monkeypatch.setattr(sim, "REGISTER_TIMEOUT_SECONDS", 0.0)
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    with pytest.raises(SystemExit):
        sim.run(webhud_url="http://127.0.0.1:1", card_id="c1",
                key=Ed25519PrivateKey.generate(), auto="accept", poll_interval=0.01)


# --------------------------------------------------------------------------- #
# poll cursor (SPEC 1.1): only what changed since the last poll               #
# --------------------------------------------------------------------------- #

class _StopCard(Exception):
    pass


def _drive(monkeypatch: pytest.MonkeyPatch, answers: list[tuple[int, dict]],
           posts: list[str] | None = None) -> tuple[list[str], list[float]]:
    """Run the card loop over scripted poll answers; return the URLs it polled and its sleeps.
    The last URL is the poll the script had no answer for, which stops the card."""
    import types

    urls: list[str] = []
    card_ids: list[str | None] = []
    _drive.card_ids = card_ids          # type: ignore[attr-defined]
    sleeps: list[float] = []
    script = iter(answers)

    def fake_get(url: str, card_id: str | None = None) -> tuple[int, dict]:
        urls.append(url)
        card_ids.append(card_id)
        try:
            return next(script)
        except StopIteration:
            raise _StopCard from None

    def fake_post(url: str, _body: dict) -> tuple[int, dict]:
        if posts is not None:
            posts.append(url)
        return 201, {}

    monkeypatch.setattr(sim, "_post", fake_post)
    monkeypatch.setattr(sim, "_get", fake_get)
    monkeypatch.setattr(sim, "time", types.SimpleNamespace(sleep=sleeps.append, monotonic=time.monotonic))
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    with pytest.raises(_StopCard):
        sim.run(webhud_url="http://shim", card_id="c1", key=Ed25519PrivateKey.generate(),
                auto="accept", poll_interval=1.0)
    return urls, sleeps


def test_card_sends_back_the_cursor_it_was_given(monkeypatch: pytest.MonkeyPatch) -> None:
    urls, _ = _drive(monkeypatch, [(200, {"prompts": [], "cursor": "ab12.3", "more": False})] * 2)
    assert urls[0] == "http://shim/v1/intents/pending"            # first poll: the whole queue
    assert urls[1] == "http://shim/v1/intents/pending?since=ab12.3"


def test_card_names_itself_on_every_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    """The WebHUD records INTENT_DISPLAYED only for a fetch that names a registered card (X-Card-Id)."""
    _drive(monkeypatch, [(200, {"prompts": [], "cursor": "ab12.3", "more": False})] * 2)
    ids = _drive.card_ids               # type: ignore[attr-defined]
    assert len(ids) >= 2 and all(isinstance(i, str) and i for i in ids)


def test_card_polls_the_whole_queue_from_a_1_0_webhud(monkeypatch: pytest.MonkeyPatch) -> None:
    urls, _ = _drive(monkeypatch, [(200, {"prompts": []})] * 3)
    assert set(urls) == {"http://shim/v1/intents/pending"}


def test_card_fetches_held_back_prompts_without_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    urls, sleeps = _drive(monkeypatch, [
        (200, {"prompts": [], "cursor": "ab12.16", "more": True}),
        (200, {"prompts": [], "cursor": "ab12.20", "more": False}),
    ])
    assert urls[1].endswith("?since=ab12.16")
    assert sleeps == [1.0]                 # one poll interval, after the last page only


def test_card_keeps_its_cursor_through_a_failed_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    urls, _ = _drive(monkeypatch, [
        (200, {"prompts": [], "cursor": "ab12.3", "more": False}),
        (0, {"error": "ConnectError: refused"}),
        (500, {"error": "Internal Server Error"}),
    ])
    assert urls[1].endswith("?since=ab12.3") and urls[2].endswith("?since=ab12.3")


@pytest.mark.parametrize("cursor", [3, "", "x" * 65, None])
def test_card_ignores_a_cursor_it_cannot_use(monkeypatch: pytest.MonkeyPatch, cursor: object) -> None:
    urls, _ = _drive(monkeypatch, [(200, {"prompts": [], "cursor": cursor})] * 2)
    assert urls[1] == "http://shim/v1/intents/pending"


def test_card_answers_a_prompt_and_moves_its_cursor_past_it(
    monkeypatch: pytest.MonkeyPatch, prompt: dict
) -> None:
    posts: list[str] = []
    urls, _ = _drive(monkeypatch, [(200, {"prompts": [prompt], "cursor": "ab12.1", "more": False}),
                                   (200, {"prompts": [], "cursor": "ab12.1", "more": False})], posts)
    assert posts == ["http://shim/v1/card/register",
                     f"http://shim/v1/intents/{prompt['intent_id']}/response"]
    assert urls[1].endswith("?since=ab12.1")
