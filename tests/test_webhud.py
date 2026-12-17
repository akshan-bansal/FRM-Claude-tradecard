"""HTTP-level tests for the WebHUD — pending, response, /intel/{ref}."""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trading_live_claude.execution.approval import (
    CardRegistry,
    InMemoryApprovalStore,
)
from trading_live_claude.execution.approval_server import start_webhud_thread


def _find_free_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads((e.read() or b"{}").decode())


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads((e.read() or b"{}").decode())


@pytest.fixture
def webhud(tmp_path, monkeypatch):
    from trading_live_claude.intel import vs_engine
    writeup_dir = tmp_path / "writeups"
    writeup_dir.mkdir()
    monkeypatch.setattr(vs_engine, "DEFAULT_WRITEUP_DIR", writeup_dir)
    import trading_live_claude.execution.approval_server as srv_mod
    monkeypatch.setattr(srv_mod, "DEFAULT_WRITEUP_DIR", writeup_dir)

    registry = CardRegistry()
    store = InMemoryApprovalStore(registry)
    port = _find_free_port()
    start_webhud_thread(store, registry, "127.0.0.1", port)
    import time
    for _ in range(50):
        try:
            _get(f"http://127.0.0.1:{port}/healthz")
            break
        except urllib.error.URLError:
            time.sleep(0.02)
    yield {"url": f"http://127.0.0.1:{port}", "store": store, "registry": registry,
           "writeup_dir": writeup_dir}


def test_intel_endpoint_returns_writeup(webhud):
    ref = "vs_test_abc"
    payload = {"intel_ref": ref, "thesis": "unit test", "warnings": []}
    (webhud["writeup_dir"] / f"{ref}.json").write_text(json.dumps(payload))
    status, body = _get(f"{webhud['url']}/v1/intel/{ref}")
    assert status == 200
    assert body["thesis"] == "unit test"


def test_intel_endpoint_404_for_unknown(webhud):
    status, _ = _get(f"{webhud['url']}/v1/intel/vs_nope")
    assert status == 404


@pytest.mark.parametrize("bad", ["..", "../etc", "a/b", "a\\b", ""])
def test_intel_endpoint_rejects_path_traversal(webhud, bad):
    import urllib.parse
    url = f"{webhud['url']}/v1/intel/{urllib.parse.quote(bad, safe='')}"
    status, _ = _get(url)
    assert status in (400, 404)


def test_publish_and_respond_flow(webhud):
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    status, _ = _post(f"{webhud['url']}/v1/card/register",
                      {"card_id": "c1", "pubkey_pem": pem.decode()})
    assert status == 201

    intent_body = {
        "symbol": "XIC.TO", "action": "Buy", "shares": 12, "entry": 31.05,
        "stop": 30.40, "target": 32.10, "strategy": "test",
        "risk_dollars": 7.80, "account_number": "paper-001",
        "broker": "ib", "ttl_seconds": 5,
    }
    status, prompt = _post(f"{webhud['url']}/v1/intents", intent_body)
    assert status == 201
    assert prompt["broker"] == "ib"
    assert "canonical" in prompt

    sig = key.sign(prompt["canonical"].encode())
    status, resp = _post(
        f"{webhud['url']}/v1/intents/{prompt['intent_id']}/response",
        {"decision": "ACCEPT", "card_id": "c1",
         "signature": base64.b64encode(sig).decode()},
    )
    assert status == 200
    assert resp["accepted"] is True


def test_revoke_card(webhud):
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    status, _ = _post(f"{webhud['url']}/v1/card/register",
                      {"card_id": "cX", "pubkey_pem": pem.decode()})
    assert status == 201
    assert "cX" in webhud["registry"].card_ids()

    req = urllib.request.Request(f"{webhud['url']}/v1/card/cX", method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = json.loads((e.read() or b"{}").decode())
    assert body["revoked"] is True
    assert "cX" not in webhud["registry"].card_ids()


@pytest.fixture
def webhud_auth(tmp_path, monkeypatch):
    from trading_live_claude.intel import vs_engine
    writeup_dir = tmp_path / "writeups"
    writeup_dir.mkdir()
    monkeypatch.setattr(vs_engine, "DEFAULT_WRITEUP_DIR", writeup_dir)
    import trading_live_claude.execution.approval_server as srv_mod
    monkeypatch.setattr(srv_mod, "DEFAULT_WRITEUP_DIR", writeup_dir)

    registry = CardRegistry()
    store = InMemoryApprovalStore(registry)
    port = _find_free_port()
    token = "s3cret-token-x"
    from trading_live_claude.execution.approval_server import start_webhud_thread
    start_webhud_thread(store, registry, "127.0.0.1", port, auth_token=token)
    import time
    for _ in range(50):
        try:
            _get(f"http://127.0.0.1:{port}/healthz")
            break
        except urllib.error.URLError:
            time.sleep(0.02)
    yield {"url": f"http://127.0.0.1:{port}", "token": token,
           "store": store, "registry": registry, "writeup_dir": writeup_dir}


def _post_auth(url, body, token):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {token}"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads((e.read() or b"{}").decode())


def _get_auth(url, token):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads((e.read() or b"{}").decode())


def test_auth_healthz_public_even_when_required(webhud_auth):
    status, body = _get(f"{webhud_auth['url']}/healthz")
    assert status == 200
    assert body["ok"] is True


def test_auth_rejects_missing_bearer(webhud_auth):
    status, _ = _get(f"{webhud_auth['url']}/v1/intents/pending")
    assert status == 401


def test_auth_rejects_wrong_bearer(webhud_auth):
    status, _ = _get_auth(f"{webhud_auth['url']}/v1/intents/pending", "not-the-token")
    assert status == 401


def test_auth_accepts_correct_bearer(webhud_auth):
    status, body = _get_auth(f"{webhud_auth['url']}/v1/intents/pending", webhud_auth["token"])
    assert status == 200
    assert body["prompts"] == []


# --------------------------------------------------------------------------- #
# passbook                                                                    #
# --------------------------------------------------------------------------- #

def _publish_and_respond(webhud, key, card_id, decision):
    intent_body = {
        "symbol": "AAA", "action": "Buy", "shares": 1, "entry": 10.0,
        "stop": 9.0, "target": 11.0, "strategy": "t",
        "risk_dollars": 0.5, "account_number": "p1",
        "broker": "ib", "ttl_seconds": 5,
    }
    _, prompt = _post(f"{webhud['url']}/v1/intents", intent_body)
    sig = key.sign(prompt["canonical"].encode())
    _post(
        f"{webhud['url']}/v1/intents/{prompt['intent_id']}/response",
        {"decision": decision, "card_id": card_id,
         "signature": base64.b64encode(sig).decode()},
    )
    return prompt["intent_id"]


def test_passbook_returns_resolved_prompts_newest_first(webhud):
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    _post(f"{webhud['url']}/v1/card/register",
          {"card_id": "cp", "pubkey_pem": pem.decode()})

    id_a = _publish_and_respond(webhud, key, "cp", "ACCEPT")
    id_b = _publish_and_respond(webhud, key, "cp", "DECLINE")

    status, body = _get(f"{webhud['url']}/v1/passbook")
    assert status == 200
    ids = [e["intent_id"] for e in body["entries"]]
    verdicts = [e["verdict"] for e in body["entries"]]
    assert ids == [id_b, id_a]                 # newest first
    assert verdicts == ["DECLINE", "ACCEPT"]
    # signer card_id round-trips
    for e in body["entries"]:
        assert e["card_id"] == "cp"


def test_passbook_pagination(webhud):
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    _post(f"{webhud['url']}/v1/card/register",
          {"card_id": "cp", "pubkey_pem": pem.decode()})
    ids = [_publish_and_respond(webhud, key, "cp", "ACCEPT") for _ in range(5)]

    status, body = _get(f"{webhud['url']}/v1/passbook?limit=2&offset=0")
    assert status == 200
    assert len(body["entries"]) == 2
    assert [e["intent_id"] for e in body["entries"]] == [ids[4], ids[3]]

    status, body = _get(f"{webhud['url']}/v1/passbook?limit=2&offset=2")
    assert [e["intent_id"] for e in body["entries"]] == [ids[2], ids[1]]


def test_passbook_rejects_bad_params(webhud):
    # FastAPI validates query params via pydantic and returns 422
    # (Unprocessable Entity) for a type mismatch. Either 4xx is fine — the
    # request is malformed and does not reach the store.
    status, _ = _get(f"{webhud['url']}/v1/passbook?limit=abc")
    assert status in (400, 422)


def test_passbook_requires_auth(webhud_auth):
    status, _ = _get(f"{webhud_auth['url']}/v1/passbook")
    assert status == 401
    status, body = _get_auth(f"{webhud_auth['url']}/v1/passbook", webhud_auth["token"])
    assert status == 200
    assert body["entries"] == []


# --------------------------------------------------------------------------- #
# OpenAPI                                                                     #
# --------------------------------------------------------------------------- #

_VALID_METHODS = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}


def _fetch_spec(url):
    req = urllib.request.Request(f"{url}/openapi.json")
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, r.headers, json.loads(r.read().decode())


def test_openapi_is_public(webhud_auth):
    # No bearer at all.
    status, headers, spec = _fetch_spec(webhud_auth["url"])
    assert status == 200
    assert headers.get("ETag")
    assert spec["openapi"].startswith("3.1")


def test_openapi_shape_looks_like_openapi(webhud):
    status, _, spec = _fetch_spec(webhud["url"])
    assert status == 200
    assert "info" in spec and "title" in spec["info"] and "version" in spec["info"]
    assert "paths" in spec and spec["paths"]
    assert "components" in spec and "schemas" in spec["components"]
    assert "BearerAuth" in spec["components"]["securitySchemes"]
    # Every path uses a valid HTTP method
    for path, ops in spec["paths"].items():
        assert path.startswith("/"), path
        for method in ops:
            assert method in _VALID_METHODS, (path, method)
    # Every $ref points at a component that exists
    ref_targets = _walk_refs(spec)
    for ref in ref_targets:
        assert ref.startswith("#/components/schemas/"), ref
        name = ref.split("/")[-1]
        assert name in spec["components"]["schemas"], name


def _walk_refs(node, acc=None):
    if acc is None:
        acc = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "$ref" and isinstance(v, str):
                acc.append(v)
            else:
                _walk_refs(v, acc)
    elif isinstance(node, list):
        for v in node:
            _walk_refs(v, acc)
    return acc


def test_openapi_covers_every_live_route(webhud):
    # Drift guard: every route the WebHUD actually serves must appear in the spec.
    # /healthz and /openapi.json stay unversioned (bootstrap surfaces); every
    # other route lives under /v1/….
    _, _, spec = _fetch_spec(webhud["url"])

    # /openapi.json is deliberately omitted from its own spec (self-
    # documentation is redundant); /healthz stays visible for tooling.
    live_routes = {
        ("GET",    "/healthz"),
        ("POST",   "/v1/card/register"),
        ("DELETE", "/v1/card/{card_id}"),
        ("POST",   "/v1/intents"),
        ("GET",    "/v1/intents/pending"),
        ("GET",    "/v1/intents/{intent_id}"),
        ("POST",   "/v1/intents/{intent_id}/response"),
        ("GET",    "/v1/intel/{ref}"),
        ("GET",    "/v1/passbook"),
        ("GET",    "/v1/stats"),
        ("GET",    "/v1/conviction-matrix"),
    }
    spec_routes = {(m.upper(), p) for p, ops in spec["paths"].items() for m in ops}
    missing = live_routes - spec_routes
    assert not missing, f"spec missing routes: {missing}"

    # Every non-public route the spec advertises MUST carry the /v1/ prefix.
    unversioned_leaks = [
        p for p in spec["paths"]
        if p not in {"/healthz", "/openapi.json"} and not p.startswith("/v1/")
    ]
    assert not unversioned_leaks, f"unversioned routes leaked: {unversioned_leaks}"


def test_legacy_unversioned_path_still_works(webhud):
    """Deprecation window — legacy callers get an answer, not a 404. When the
    window closes and legacy paths are removed, delete this test."""
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    status, _ = _post(f"{webhud['url']}/card/register",
                      {"card_id": "legacy1", "pubkey_pem": pem.decode()})
    assert status == 201
    # And the versioned path still resolves against the same in-process store.
    status, _ = _post(f"{webhud['url']}/v1/card/register",
                      {"card_id": "legacy1", "pubkey_pem": pem.decode()})
    assert status == 201


def test_openapi_version_is_10(webhud):
    _, _, spec = _fetch_spec(webhud["url"])
    assert spec["info"]["version"].startswith("1.")


def test_openapi_etag_304(webhud):
    _, headers, _ = _fetch_spec(webhud["url"])
    etag = headers.get("ETag")
    assert etag
    req = urllib.request.Request(f"{webhud['url']}/openapi.json",
                                 headers={"If-None-Match": etag})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
    assert status == 304


def test_passbook_captures_expired(webhud):
    # Publish an intent that will expire before a response comes.
    intent_body = {
        "symbol": "AAA", "action": "Buy", "shares": 1, "entry": 10.0,
        "stop": 9.0, "target": 11.0, "strategy": "t",
        "risk_dollars": 0.5, "account_number": "p1",
        "broker": "ib", "ttl_seconds": 0.05,
    }
    _post(f"{webhud['url']}/v1/intents", intent_body)
    import time
    time.sleep(0.2)
    # A pending() call sweeps expired; passbook() then returns the record.
    _get(f"{webhud['url']}/v1/intents/pending")
    status, body = _get(f"{webhud['url']}/v1/passbook")
    assert status == 200
    assert body["entries"]
    assert body["entries"][0]["verdict"] == "EXPIRED"
    assert body["entries"][0]["card_id"] is None


def test_publish_rejects_unknown_broker(webhud):
    # Unknown broker is now caught by pydantic's Literal validation and
    # returns 422 (Unprocessable Entity) instead of the old handler's 400.
    # Either 4xx is a client-side rejection before the store sees anything.
    status, body = _post(f"{webhud['url']}/v1/intents", {
        "symbol": "X", "action": "Buy", "shares": 1, "entry": 1.0,
        "stop": 0.9, "target": 1.1, "strategy": "t", "risk_dollars": 0.1,
        "account_number": "a", "broker": "robinhood",
    })
    assert status in (400, 422)
    # FastAPI returns {"detail": [...]} for validation errors; the legacy
    # handler returned {"error": "..."}. Both contain the offending broker.
    payload = json.dumps(body)
    assert "robinhood" in payload or "broker" in payload


# --------------------------------------------------------------------------- #
# Metrics endpoints                                                           #
# --------------------------------------------------------------------------- #

def test_stats_endpoint_returns_valid_shape(webhud):
    """GET /v1/stats returns equity, approval, and gate metrics."""
    status, body = _get(f"{webhud['url']}/v1/stats")
    assert status == 200
    # Check required fields
    assert "session_id" in body
    assert "starting_equity" in body
    assert "session_equity" in body
    assert "peak_equity" in body
    assert "max_drawdown_pct" in body
    assert "acceptance_rate" in body
    assert "intents_total" in body
    assert "intents_approved" in body
    assert "intents_declined" in body
    assert "avg_ttl_response" in body
    assert "gate_rejections" in body
    assert "last_gate_reason" in body
    assert "overlay_scalar" in body
    assert "overlay_risk_zone" in body
    # Validate types
    assert body["starting_equity"] is None or isinstance(body["starting_equity"], (int, float))
    assert body["session_equity"] is None or isinstance(body["session_equity"], (int, float))
    assert isinstance(body["acceptance_rate"], (int, float))
    assert 0.0 <= body["acceptance_rate"] <= 1.0
    assert isinstance(body["intents_total"], int)


def test_stats_reports_no_equity_when_it_has_no_journal(webhud):
    """A WebHUD with no journal has no equity to report, so it must not invent one.

    This test used to assert starting_equity == 100_000: a plausible default that a dashboard could
    not distinguish from a measurement. The endpoint reports those fields as null and names them in
    `placeholders`, while the verdict counts, which the store really does know, stay real.
    """
    status, body = _get(f"{webhud['url']}/v1/stats")
    assert status == 200
    assert body["starting_equity"] is None and body["session_equity"] is None
    assert body["overlay_scalar"] is None and body["session_id"] is None
    for field in ("starting_equity", "session_equity", "max_drawdown_pct", "overlay_scalar"):
        assert field in body["placeholders"], field
    assert body["intents_total"] == 0        # measured, not placeheld


def test_conviction_matrix_returns_valid_shape(webhud):
    """Sparse grid of walk-forward scores: one value per validated pair, null elsewhere."""
    status, body = _get(f"{webhud['url']}/v1/conviction-matrix")
    assert status == 200
    assert "symbols" in body
    assert "strategies" in body
    assert "matrix" in body
    assert "updated_at" in body
    # Validate structure
    symbols = body["symbols"]
    strategies = body["strategies"]
    matrix = body["matrix"]
    assert isinstance(symbols, list)
    assert isinstance(strategies, list)
    assert isinstance(matrix, list)
    # Validate dimensions match
    assert len(matrix) == len(symbols), "Matrix rows must match symbol count"
    for row in matrix:
        assert len(row) == len(strategies), "Matrix columns must match strategy count"
    # Values are out-of-sample scores — an unbounded ratio, not a 0-1 conviction. They were
    # previously clamped into [0, 1], which hid that every validated symbol saturated at 1.0.
    for row in matrix:
        assert any(v is not None for v in row), "a listed symbol must have one measured pair"
        for score in row:
            assert score is None or score > 0.0, f"unexpected score: {score}"
    assert body["available"] is True
    assert "unbounded" in body["metric"]


def test_conviction_matrix_lists_only_walk_forward_validated_symbols(webhud):
    """It used to list SPY and BTC/USD, neither of which has ever been walk-forward validated."""
    from trading_live_claude.analysis.universe import WALK_FORWARD_VALIDATED

    status, body = _get(f"{webhud['url']}/v1/conviction-matrix")
    assert status == 200
    symbols = body["symbols"]
    assert symbols, "the registry ships validated names, so this should not be empty"
    assert set(symbols) <= set(WALK_FORWARD_VALIDATED)
    assert "XIC.TO" in symbols          # measured
    assert "SPY" not in symbols         # never validated; was previously fabricated
    assert "BTC/USD" not in symbols


def test_stats_metrics_reflect_passbook(webhud):
    """Stats endpoint should reflect decisions in passbook."""
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    _post(f"{webhud['url']}/v1/card/register",
          {"card_id": "cm", "pubkey_pem": pem.decode()})

    # Publish and accept 2 intents
    for _ in range(2):
        _publish_and_respond(webhud, key, "cm", "ACCEPT")

    # Publish and decline 1 intent
    _publish_and_respond(webhud, key, "cm", "DECLINE")

    # Check stats reflect the decisions
    status, body = _get(f"{webhud['url']}/v1/stats")
    assert status == 200
    assert body["intents_total"] == 3
    assert body["intents_approved"] == 2
    assert body["intents_declined"] == 1
    assert body["acceptance_rate"] == 2.0 / 3.0  # 2 out of 3 decided (non-expired)


# --- venue-vocabulary regression (2026-09-17) -------------------------------
# The response schema's ``Broker`` Literal listed only ib / kraken / questrade, so every prompt
# from a PaperBroker-wrapped feed — i.e. every paper session, the only mode we run — failed
# RESPONSE validation on GET /v1/intents/pending with a 500. The card never saw the prompt and it
# expired unapproved. These tests fail if a venue tag is dropped from the Literal again.

@pytest.mark.parametrize("venue", ["ib", "ib_web", "kraken", "questrade", "paper", "global"])
def test_pending_serializes_every_venue_tag(webhud, venue):
    body = {
        "symbol": "XIC.TO", "action": "Buy", "shares": 12, "entry": 31.05,
        "stop": 30.40, "target": 32.10, "strategy": "test",
        "risk_dollars": 7.80, "account_number": "paper-001",
        "broker": venue, "ttl_seconds": 30,
    }
    status, prompt = _post(f"{webhud['url']}/v1/intents", body)
    assert status == 201, prompt
    assert prompt["broker"] == venue
    # The 500 was on the *read* side, so the publish passing is not enough.
    status, pending = _get(f"{webhud['url']}/v1/intents/pending")
    assert status == 200, pending
    assert venue in [p["broker"] for p in pending["prompts"]]
    # ...and the canonical the card signs carries the same tag in field 0.
    signed = next(p for p in pending["prompts"] if p["broker"] == venue)
    assert signed["canonical"].split("|")[0] == venue


def test_broker_literal_covers_every_declared_broker_venue() -> None:
    """Drift guard: every adapter's ``.venue`` must be accepted by the wire schema."""
    from typing import get_args

    from trading_live_claude.brokers.ib import IBBroker
    from trading_live_claude.brokers.ib_web import IBWebBroker
    from trading_live_claude.brokers.kraken import KrakenBroker
    from trading_live_claude.brokers.paper import PaperBroker
    from trading_live_claude.brokers.routed import VenueRoutedFeed
    from trading_live_claude.execution.approval_asgi import Broker

    accepted = set(get_args(Broker))
    for cls in (IBBroker, IBWebBroker, KrakenBroker, PaperBroker,
                VenueRoutedFeed):
        assert cls.venue in accepted, f"{cls.__name__}.venue={cls.venue!r} not in Broker literal"


def _card_pem() -> str:
    key = Ed25519PrivateKey.generate()
    return key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def test_pairing_and_revoking_a_card_are_ledgered_on_the_control_stream(tmp_path):
    from starlette.testclient import TestClient

    from trading_live_claude.audit.ledger import read_stream
    from trading_live_claude.audit.paths import ledger_dir_for
    from trading_live_claude.execution.approval_asgi import create_app
    registry = CardRegistry()
    app = create_app(InMemoryApprovalStore(registry), registry, state_dir=tmp_path, auth_token=None)
    c = TestClient(app)
    pem = _card_pem()
    assert c.post("/v1/card/register", json={"card_id": "card-1", "pubkey_pem": pem}).status_code == 201
    assert c.delete("/v1/card/card-1").status_code == 200
    assert c.delete("/v1/card/card-1").status_code == 404                # second revoke: nothing happened
    assert c.post("/v1/card/register", json={"card_id": "bad", "pubkey_pem": "nope"}).status_code == 400
    rows = [r for f in sorted(ledger_dir_for(tmp_path).glob("*.control.jsonl")) for r in read_stream(f)]
    events = [(r["event"], r["payload"]["card_id"]) for r in rows]
    assert events == [("CARD_REGISTERED", "card-1"), ("CARD_REVOKED", "card-1")]
    import hashlib
    assert rows[0]["payload"]["pubkey_sha256"] == hashlib.sha256(pem.encode()).hexdigest()


def test_a_shim_with_no_state_dir_still_pairs_a_card():
    from starlette.testclient import TestClient

    from trading_live_claude.execution.approval_asgi import create_app
    registry = CardRegistry()
    c = TestClient(create_app(InMemoryApprovalStore(registry), registry, auth_token=None))
    assert c.post("/v1/card/register", json={"card_id": "c", "pubkey_pem": _card_pem()}).status_code == 201
    assert registry.card_ids() == ["c"]
