"""INTENT_DISPLAYED: the card's first fetch of a prompt, recorded without trusting the desk panel.

The desk panel and the card share ``GET /v1/intents/pending`` and one bearer token, so a bare fetch
proves nothing about the card. A card says who it is with ``X-Card-Id``; only a registered id counts.
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from tests.test_router import _intent, _StubBroker
from trading_live_claude.audit import Ledger
from trading_live_claude.execution.approval import (
    ApprovalRouter,
    CardRegistry,
    InMemoryApprovalStore,
)
from trading_live_claude.execution.approval_asgi import create_app
from trading_live_claude.execution.approval_sqlite import SqliteApprovalStore, SqliteCardRegistry
from trading_live_claude.execution.router import Router


def _key() -> tuple[Ed25519PrivateKey, bytes]:
    key = Ed25519PrivateKey.generate()
    return key, key.public_key().public_bytes(encoding=serialization.Encoding.PEM,
                                              format=serialization.PublicFormat.SubjectPublicKeyInfo)


@pytest.fixture(params=["memory", "sqlite"])
def stores(request: pytest.FixtureRequest, tmp_path: Path):  # type: ignore[no-untyped-def]
    key, pem = _key()
    if request.param == "memory":
        reg = CardRegistry()
        reg.register("c1", pem)
        return key, reg, InMemoryApprovalStore(reg)
    reg2 = SqliteCardRegistry(tmp_path / "a.db")
    reg2.register("c1", pem)
    return key, reg2, SqliteApprovalStore(reg2, tmp_path / "a.db")


def test_only_the_first_fetch_is_kept(stores) -> None:  # type: ignore[no-untyped-def]
    _, _, store = stores
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    assert store.audit_record(p.intent_id)["first_displayed_at"] is None
    assert store.mark_displayed([p.intent_id], "c1") == 1
    first = store.audit_record(p.intent_id)
    assert store.mark_displayed([p.intent_id], "c1") == 0            # a second poll changes nothing
    again = store.audit_record(p.intent_id)
    assert first["first_displayed_at"] == again["first_displayed_at"] and again["displayed_by"] == "c1"


def test_a_resolved_or_unknown_prompt_is_not_marked(stores) -> None:  # type: ignore[no-untyped-def]
    key, _, store = stores
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    assert store.respond(p.intent_id, decision="ACCEPT", card_id="c1", signature=key.sign(p.canonical.encode()))
    assert store.mark_displayed([p.intent_id, "no-such-intent"], "c1") == 0
    assert store.audit_record(p.intent_id)["first_displayed_at"] is None


def _client(store, reg) -> TestClient:  # type: ignore[no-untyped-def]
    return TestClient(create_app(store, reg, auth_token=None))


def test_a_poll_naming_a_registered_card_is_recorded(stores) -> None:  # type: ignore[no-untyped-def]
    _, reg, store = stores
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    r = _client(store, reg).get("/v1/intents/pending", headers={"X-Card-Id": "c1"})
    assert r.status_code == 200 and [x["intent_id"] for x in r.json()["prompts"]] == [p.intent_id]
    assert store.audit_record(p.intent_id)["displayed_by"] == "c1"


def test_the_desk_panel_and_an_unregistered_claim_record_nothing(stores) -> None:  # type: ignore[no-untyped-def]
    _, reg, store = stores
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    client = _client(store, reg)
    assert client.get("/v1/intents/pending").status_code == 200                              # the panel: no header
    assert client.get("/v1/intents/pending", headers={"X-Card-Id": "ghost"}).status_code == 200   # not registered
    assert store.audit_record(p.intent_id)["first_displayed_at"] is None


def test_fetching_one_prompt_by_id_counts_too(stores) -> None:  # type: ignore[no-untyped-def]
    _, reg, store = stores
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    assert _client(store, reg).get(f"/v1/intents/{p.intent_id}", headers={"X-Card-Id": "c1"}).status_code == 200
    assert store.audit_record(p.intent_id)["displayed_by"] == "c1"


def test_a_revoked_card_no_longer_counts(tmp_path: Path) -> None:
    _, pem = _key()
    reg = SqliteCardRegistry(tmp_path / "a.db")
    reg.register("c1", pem)
    store = SqliteApprovalStore(reg, tmp_path / "a.db")
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    reg.revoke("c1")
    assert _client(store, reg).get("/v1/intents/pending", headers={"X-Card-Id": "c1"}).status_code == 200
    assert store.audit_record(p.intent_id)["first_displayed_at"] is None


def test_a_failing_store_never_fails_the_fetch(stores) -> None:  # type: ignore[no-untyped-def]
    _, reg, store = stores
    store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)

    def boom(*_a: object, **_k: object) -> int:
        raise RuntimeError("disk full")
    store.mark_displayed = boom                                       # type: ignore[method-assign]
    assert _client(store, reg).get("/v1/intents/pending", headers={"X-Card-Id": "c1"}).status_code == 200


def test_an_existing_database_gains_the_display_columns(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
        CREATE TABLE cards (card_id TEXT PRIMARY KEY, pubkey_pem TEXT NOT NULL,
                            created_at TEXT NOT NULL, revoked_at TEXT);
        CREATE TABLE intents (
            intent_id TEXT PRIMARY KEY, issued_at TEXT NOT NULL, expires_at TEXT NOT NULL,
            resolved_at TEXT, verdict TEXT, consumed INTEGER NOT NULL DEFAULT 0,
            broker TEXT NOT NULL, symbol TEXT NOT NULL, action TEXT NOT NULL,
            shares REAL NOT NULL, entry REAL NOT NULL, stop REAL NOT NULL, target REAL,
            notional_usd REAL NOT NULL, risk_dollars REAL NOT NULL, strategy TEXT NOT NULL,
            account TEXT NOT NULL, mode TEXT NOT NULL, thesis TEXT NOT NULL DEFAULT '',
            intel_ref TEXT NOT NULL DEFAULT '', nonce TEXT NOT NULL, canonical TEXT NOT NULL,
            signer_card_id TEXT, signature TEXT, signature_alg TEXT);
    """)
    conn.close()
    reg = SqliteCardRegistry(db)                                   # opening runs the migration
    store = SqliteApprovalStore(reg, db)
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    assert store.mark_displayed([p.intent_id], "c1") == 1


def test_the_first_fetch_survives_a_restart(tmp_path: Path) -> None:
    _, pem = _key()
    reg = SqliteCardRegistry(tmp_path / "a.db")
    reg.register("c1", pem)
    store = SqliteApprovalStore(reg, tmp_path / "a.db")
    p = store.publish(_intent(), mode="paper", broker="ib", ttl_seconds=30)
    store.mark_displayed([p.intent_id], "c1")
    store.close()
    reopened = SqliteApprovalStore(SqliteCardRegistry(tmp_path / "a.db"), tmp_path / "a.db")
    assert reopened.audit_record(p.intent_id)["displayed_by"] == "c1"


# --- the ledger ---------------------------------------------------------------------------------

def _run_card(store, key, *, fetch: bool, decision: str = "ACCEPT") -> threading.Thread:  # type: ignore[no-untyped-def]
    def card() -> None:
        for _ in range(300):
            pending = store.pending()
            if pending:
                p = pending[0]
                if fetch:
                    store.mark_displayed([p.intent_id], "c1")
                store.respond(p.intent_id, decision=decision, card_id="c1",
                              signature=key.sign(p.canonical.encode()))
                return
            threading.Event().wait(0.01)
    t = threading.Thread(target=card)
    t.start()
    return t


def _events(led: Ledger) -> list[str]:
    return [r["event"] for r in led.rows()]


@pytest.mark.parametrize("fetch", [True, False])
def test_the_ledger_records_the_display_before_the_verdict_and_only_when_it_happened(
        tmp_path: Path, fetch: bool) -> None:
    key, pem = _key()
    reg = SqliteCardRegistry(tmp_path / "a.db")
    reg.register("c1", pem)
    store = SqliteApprovalStore(reg, tmp_path / "a.db")
    led = Ledger(tmp_path / "ledger", stream="disp", session_id="s1")
    inner = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path, ledger=led)
    router = ApprovalRouter(inner=inner, store=store, ttl_seconds=5)
    t = _run_card(store, key, fetch=fetch)
    router.submit(_intent(), equity=100_000.0, existing_risk=0.0, open_positions=0)
    t.join(5)
    ev = _events(led)
    if not fetch:
        assert "INTENT_DISPLAYED" not in ev and "APPROVED" in ev       # nothing is claimed that was not seen
        return
    assert ev.index("INTENT_SENT") < ev.index("INTENT_DISPLAYED") < ev.index("APPROVED") < ev.index("SIGNED")
    row = next(r for r in led.rows() if r["event"] == "INTENT_DISPLAYED")
    sent = next(r for r in led.rows() if r["event"] == "INTENT_SENT")
    assert row["payload"]["card_id"] == "c1" and row["payload"]["displayed_at"]
    assert row["payload"]["fingerprint"] == sent["payload"]["fingerprint"]      # the same prompt the card was shown
    assert "registered card" in row["payload"]["evidence"]


def test_the_card_simulator_names_itself_on_its_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "approval_card_sim", Path(__file__).resolve().parent.parent / "scripts" / "approval_card_sim.py")
    assert spec and spec.loader
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    seen: list[dict[str, str]] = []

    class _Resp:
        status = 200

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"prompts": []}'

    def fake_urlopen(req, timeout=0):  # type: ignore[no-untyped-def]
        seen.append(dict(req.header_items()))
        return _Resp()

    monkeypatch.setattr(sim.urllib.request, "urlopen", fake_urlopen)
    sim._get("http://shim/v1/intents/pending", "card-sim-001")
    sim._get("http://shim/v1/card/x")
    assert seen[0]["X-card-id"] == "card-sim-001" and "X-card-id" not in seen[1]
