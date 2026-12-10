"""Poll cursors on GET /v1/intents/pending (SPEC 1.1): a card is sent only what changed.

Before 1.1 every poll carried the whole queue, about 0.57 KB per waiting prompt, resent until each
was resolved; 29 waiting prompts overflowed the firmware's 16 KB receive buffer. These tests pin the
cursor contract on both stores and on the route: nothing is skipped, nothing seen comes back, a
cursor from another store reads the whole queue, and a client that sends no cursor is served as 1.0.
"""
from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from trading_live_claude.brokers.models import OrderAction
from trading_live_claude.execution.approval import (
    CardRegistry,
    InMemoryApprovalStore,
    Prompt,
    parse_cursor,
)
from trading_live_claude.execution.approval_asgi import SPEC_VERSION, create_app
from trading_live_claude.execution.approval_sqlite import SqliteApprovalStore, SqliteCardRegistry
from trading_live_claude.execution.router import OrderIntent

CARD = "card-cursor"


def _intent(i: int = 0) -> OrderIntent:
    return OrderIntent(symbol=f"SYM{i}", action=OrderAction.BUY, shares=10, entry=31.05,
                       stop=30.5, target=32.0, strategy="test", risk_dollars=5.5,
                       account_number="PAPER-001", symbolId=1)


class _Kit:
    def __init__(self, store, registry, key: Ed25519PrivateKey) -> None:
        self.store, self.registry, self.key = store, registry, key

    def publish(self, n: int = 1, ttl: float = 90.0) -> list[Prompt]:
        return [self.store.publish(_intent(i), mode="paper", broker="kraken", ttl_seconds=ttl)
                for i in range(n)]

    def resolve(self, prompt: Prompt, decision: str = "DECLINE") -> None:
        sig = self.key.sign(prompt.canonical.encode())
        assert self.store.respond(prompt.intent_id, decision=decision, card_id=CARD, signature=sig)


def _key_pem() -> tuple[Ed25519PrivateKey, bytes]:
    key = Ed25519PrivateKey.generate()
    pem = key.public_key().public_bytes(serialization.Encoding.PEM,
                                        serialization.PublicFormat.SubjectPublicKeyInfo)
    return key, pem


@pytest.fixture(params=["memory", "sqlite"])
def kit(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_Kit]:
    key, pem = _key_pem()
    if request.param == "memory":
        registry: CardRegistry | SqliteCardRegistry = CardRegistry()
        store: InMemoryApprovalStore | SqliteApprovalStore = InMemoryApprovalStore(registry)
    else:
        registry = SqliteCardRegistry(tmp_path / "approval.db")
        store = SqliteApprovalStore(registry, tmp_path / "approval.db")
    registry.register(CARD, pem)
    yield _Kit(store, registry, key)
    if request.param == "sqlite":
        store.close()
        registry.close()


def _ids(prompts: list[Prompt]) -> list[str]:
    return [p.intent_id for p in prompts]


# --------------------------------------------------------------------------- stores

def test_no_cursor_is_the_whole_queue_with_a_cursor_to_go_on(kit: _Kit) -> None:
    published = kit.publish(3)
    page = kit.store.pending_page()
    assert _ids(page.prompts) == _ids(published) == _ids(kit.store.pending())
    assert page.cursor and not page.more


def test_a_cursor_returns_only_what_was_published_since(kit: _Kit) -> None:
    kit.publish(3)
    cursor = kit.store.pending_page().cursor
    assert kit.store.pending_page(since=cursor).prompts == []          # nothing new: nothing sent
    fresh = kit.publish(2)
    page = kit.store.pending_page(since=cursor)
    assert _ids(page.prompts) == _ids(fresh)
    assert kit.store.pending_page(since=page.cursor).prompts == []


def test_resolved_prompts_are_not_sent(kit: _Kit) -> None:
    cursor = kit.store.pending_page().cursor
    a, b = kit.publish(2)
    kit.resolve(a)
    assert _ids(kit.store.pending_page(since=cursor).prompts) == [b.intent_id]


def test_limit_pages_through_the_queue_without_gaps_or_repeats(kit: _Kit) -> None:
    published = kit.publish(7)
    got, cursor, pages = [], None, 0
    for _ in range(10):                   # bounded: a cursor that never advances fails, not hangs
        page = kit.store.pending_page(since=cursor, limit=3)
        got += _ids(page.prompts)
        cursor, pages = page.cursor, pages + 1
        if not page.more:
            break
    assert got == _ids(published)
    assert pages == 3                     # 3 + 3 + 1
    assert kit.store.pending_page(since=cursor, limit=3).prompts == []


def test_limit_without_more_when_the_page_holds_everything(kit: _Kit) -> None:
    kit.publish(3)
    page = kit.store.pending_page(limit=3)
    assert len(page.prompts) == 3 and not page.more


@pytest.mark.parametrize("bad", ["", "nonsense", "deadbeef", "deadbeef.x", "deadbeef.-1",
                                 "deadbeef.1.2", "x" * 64, "0" * 40 + ".1"])
def test_a_cursor_this_store_did_not_mint_reads_the_whole_queue(kit: _Kit, bad: str) -> None:
    published = kit.publish(2)
    assert _ids(kit.store.pending_page(since=bad).prompts) == _ids(published)


def test_a_cursor_past_the_newest_prompt_reads_the_whole_queue(kit: _Kit) -> None:
    published = kit.publish(2)
    epoch = kit.store.pending_page().cursor.split(".")[0]
    assert _ids(kit.store.pending_page(since=f"{epoch}.999").prompts) == _ids(published)


def test_a_restarted_in_memory_store_does_not_honour_old_cursors() -> None:
    """The card keeps running while the paper loop restarts: its cursor must not skip anything."""
    first = InMemoryApprovalStore(CardRegistry())
    for i in range(5):
        first.publish(_intent(i), mode="paper", broker="kraken", ttl_seconds=90)
    stale = first.pending_page().cursor                 # epoch.5
    second = InMemoryApprovalStore(CardRegistry())      # the restart: numbering starts again
    for i in range(7):
        second.publish(_intent(i), mode="paper", broker="kraken", ttl_seconds=90)
    assert len(second.pending_page(since=stale).prompts) == 7


def test_parse_cursor() -> None:
    assert parse_cursor("ab12.7", "ab12") == 7
    assert parse_cursor("ab12.7", "cd34") is None
    assert parse_cursor(None, "ab12") is None
    assert parse_cursor("ab12." + "9" * 19, "ab12") is None


# --------------------------------------------------------------------------- sqlite specifics

def test_sqlite_cursor_survives_a_webhud_restart(tmp_path: Path) -> None:
    db = tmp_path / "approval.db"
    store = SqliteApprovalStore(SqliteCardRegistry(db), db)
    store.publish(_intent(0), mode="paper", broker="kraken", ttl_seconds=90)
    cursor = store.pending_page().cursor
    store.close()
    reopened = SqliteApprovalStore(SqliteCardRegistry(db), db)
    fresh = reopened.publish(_intent(1), mode="paper", broker="kraken", ttl_seconds=90)
    assert _ids(reopened.pending_page(since=cursor).prompts) == [fresh.intent_id]
    reopened.close()


def test_sqlite_two_handles_on_one_file_share_numbering(tmp_path: Path) -> None:
    """--card-attach: trading loops publish through their own handles, the WebHUD reads through its."""
    db = tmp_path / "approval.db"
    loop_a = SqliteApprovalStore(SqliteCardRegistry(db), db)
    loop_b = SqliteApprovalStore(SqliteCardRegistry(db), db)
    webhud = SqliteApprovalStore(SqliteCardRegistry(db), db)
    cursor = webhud.pending_page().cursor
    published = []
    threads = [threading.Thread(target=lambda s=s, i=i: published.append(
        s.publish(_intent(i), mode="paper", broker="kraken", ttl_seconds=90)))
        for i, s in enumerate([loop_a, loop_b] * 10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    got = []
    for _ in range(10):                   # bounded: 20 prompts are 5 pages of 4
        page = webhud.pending_page(since=cursor, limit=4)
        got += _ids(page.prompts)
        cursor = page.cursor
        if not page.more:
            break
    assert sorted(got) == sorted(_ids(published)) and len(got) == len(set(got)) == 20
    seqs = [r[0] for r in sqlite3.connect(db).execute("SELECT seq FROM intents ORDER BY seq")]
    assert seqs == list(range(1, 21))
    for s in (loop_a, loop_b, webhud):
        s.close()


def test_sqlite_rows_from_before_seq_are_served_whole_queue_only(tmp_path: Path) -> None:
    """A pending prompt written before the seq column existed has no number: a whole-queue poll
    shows it, a cursor cannot count past it, and the migration never rewrites it."""
    db = tmp_path / "approval.db"
    store = SqliteApprovalStore(SqliteCardRegistry(db), db)
    old = store.publish(_intent(0), mode="paper", broker="kraken", ttl_seconds=90)
    con = sqlite3.connect(db)
    con.execute("UPDATE intents SET seq = NULL WHERE intent_id = ?", (old.intent_id,))
    con.commit()
    con.close()
    page = store.pending_page()
    assert _ids(page.prompts) == [old.intent_id]
    new = store.publish(_intent(1), mode="paper", broker="kraken", ttl_seconds=90)
    assert _ids(store.pending_page(since=page.cursor).prompts) == [new.intent_id]
    store.close()


def test_sqlite_migration_adds_seq_and_epoch_to_an_older_file(tmp_path: Path) -> None:
    db = tmp_path / "approval.db"
    SqliteApprovalStore(SqliteCardRegistry(db), db).close()
    con = sqlite3.connect(db)                    # make it look like a file from before 1.1
    con.execute("DROP INDEX idx_intents_seq")
    con.execute("ALTER TABLE intents DROP COLUMN seq")
    con.execute("DROP TABLE approval_meta")
    con.commit()
    con.close()
    store = SqliteApprovalStore(SqliteCardRegistry(db), db)
    cursor = store.pending_page().cursor
    p = store.publish(_intent(0), mode="paper", broker="kraken", ttl_seconds=90)
    assert _ids(store.pending_page(since=cursor).prompts) == [p.intent_id]
    store.close()


# --------------------------------------------------------------------------- route

@pytest.fixture
def app_kit() -> Iterator[tuple[TestClient, InMemoryApprovalStore]]:
    registry = CardRegistry()
    store = InMemoryApprovalStore(registry)
    yield TestClient(create_app(store, registry, auth_token=None)), store


def test_route_without_parameters_is_served_as_1_0_plus_a_cursor(app_kit) -> None:
    client, store = app_kit
    p = store.publish(_intent(), mode="paper", broker="kraken", ttl_seconds=90)
    body = client.get("/v1/intents/pending").json()
    assert [r["intent_id"] for r in body["prompts"]] == [p.intent_id]
    assert body["cursor"] and body["more"] is False


def test_route_since_and_limit(app_kit) -> None:
    client, store = app_kit
    for i in range(5):
        store.publish(_intent(i), mode="paper", broker="kraken", ttl_seconds=90)
    first = client.get("/v1/intents/pending", params={"limit": 2}).json()
    assert len(first["prompts"]) == 2 and first["more"] is True
    rest = client.get("/v1/intents/pending", params={"since": first["cursor"]}).json()
    assert len(rest["prompts"]) == 3 and rest["more"] is False
    idle = client.get("/v1/intents/pending", params={"since": rest["cursor"]}).json()
    assert idle["prompts"] == []


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 501}, {"since": "x" * 65}])
def test_route_rejects_out_of_range_parameters(app_kit, params: dict) -> None:
    client, _ = app_kit
    assert client.get("/v1/intents/pending", params=params).status_code == 422


def test_an_idle_poll_stays_small_however_long_the_queue(app_kit) -> None:
    """The point of the cursor: once the card has seen the queue, a poll is a few dozen bytes,
    not 0.57 KB for every prompt still waiting."""
    client, store = app_kit
    for i in range(40):
        store.publish(_intent(i), mode="paper", broker="kraken", ttl_seconds=90)
    whole = client.get("/v1/intents/pending")
    assert len(whole.content) > 40 * 400
    idle = client.get("/v1/intents/pending", params={"since": whole.json()["cursor"]})
    assert idle.json()["prompts"] == [] and len(idle.content) < 80


def test_a_store_without_cursors_is_still_served(app_kit) -> None:
    """A store that predates pending_page (a test double, an older backend) gets the 1.0 answer."""
    registry = CardRegistry()
    inner = InMemoryApprovalStore(registry)

    class OneDotOh:
        def __getattr__(self, name: str):
            if name == "pending_page":
                raise AttributeError(name)
            return getattr(inner, name)

    p = inner.publish(_intent(), mode="paper", broker="kraken", ttl_seconds=90)
    body = TestClient(create_app(OneDotOh(), registry, auth_token=None)).get(
        "/v1/intents/pending", params={"since": "ab.1", "limit": 5}).json()
    assert [r["intent_id"] for r in body["prompts"]] == [p.intent_id]
    assert body["cursor"] is None and body["more"] is False


def test_spec_version_names_the_cursor_contract() -> None:
    # The cursor contract arrived in 1.1.0; later minor versions only add to it.
    major, minor, _ = (int(x) for x in SPEC_VERSION.split("."))
    assert major == 1 and minor >= 1
