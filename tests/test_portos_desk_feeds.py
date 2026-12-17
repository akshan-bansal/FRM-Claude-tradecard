"""Desk panel feeds: what ``/v1/intents/pending``, ``/v1/passbook``, ``/v1/books`` and ``/v1/stats`` serve.

The panel is read-only, so the feeds are the whole contract: order, paging, what is counted and what is left
unread rather than shown as zero. Offline and in-process (a test client, an in-memory or temp SQLite store, a
locally generated Ed25519 key standing in for the card).
"""
from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from trading_live_claude.brokers.models import OrderAction
from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore
from trading_live_claude.execution.approval_asgi import BookRef, create_app
from trading_live_claude.execution.approval_sqlite import SqliteApprovalStore, SqliteCardRegistry
from trading_live_claude.execution.desk_feed import session_stats
from trading_live_claude.execution.router import OrderIntent

CARD = "card-test-001"
KEY = Ed25519PrivateKey.generate()
PEM = KEY.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)


def _intent(n: int) -> OrderIntent:
    return OrderIntent(symbol=f"SYM{n}/USD", action=OrderAction.BUY, shares=1 + n, entry=100.0, stop=95.0,
                       target=120.0, strategy="bollinger", risk_dollars=5.0, account_number="PAPER-001")


def _memory(n: int, decided: int = 0) -> tuple[InMemoryApprovalStore, CardRegistry, list[str]]:
    registry = CardRegistry()
    registry.register(CARD, PEM)
    store = InMemoryApprovalStore(registry)
    ids: list[str] = []
    for i in range(n):
        p = store.publish(_intent(i), broker="kraken", mode="paper", ttl_seconds=300.0)
        ids.append(p.intent_id)
        if i < decided:
            assert store.respond(p.intent_id, decision="ACCEPT" if i % 2 == 0 else "DECLINE", card_id=CARD,
                                 signature=KEY.sign(p.canonical.encode("utf-8")))
    return store, registry, ids


def _client(store: InMemoryApprovalStore, registry: CardRegistry, **kw: object) -> TestClient:
    return TestClient(create_app(store, registry, auth_token=None, **kw))  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------ pending feed

@pytest.mark.parametrize("queued", range(0, 11))
@pytest.mark.parametrize("limit", [1, 2, 3, 5, 10, 11, 50, 500])
def test_the_pending_feed_is_oldest_first_and_says_when_it_held_prompts_back(queued: int, limit: int) -> None:
    store, registry, ids = _memory(queued)
    body = _client(store, registry).get("/v1/intents/pending", params={"limit": limit}).json()
    assert [p["intent_id"] for p in body["prompts"]] == ids[:limit]
    assert body["more"] is (queued > limit)


@pytest.mark.parametrize("queued", range(0, 13))
@pytest.mark.parametrize("limit", [1, 2, 3, 4, 7])
def test_polling_with_the_cursor_returns_every_prompt_once_and_in_order(queued: int, limit: int) -> None:
    store, registry, ids = _memory(queued)
    client, seen, cursor = _client(store, registry), [], None
    for _ in range(queued + 2):
        body = client.get("/v1/intents/pending", params={"limit": limit, **({"since": cursor} if cursor else {})}).json()
        seen += [p["intent_id"] for p in body["prompts"]]
        cursor = body["cursor"]
        if not body["more"]:
            break
    assert seen == ids


@pytest.mark.parametrize("limit", [0, -1, 501, 10_000])
def test_a_limit_outside_one_to_500_is_refused_not_clamped(limit: int) -> None:
    store, registry, _ = _memory(2)
    assert _client(store, registry).get("/v1/intents/pending", params={"limit": limit}).status_code == 422


@pytest.mark.parametrize(("queued", "decided"), [(q, d) for q in range(0, 8) for d in range(0, q + 1)])
def test_a_decided_prompt_leaves_the_pending_feed(queued: int, decided: int) -> None:
    store, registry, ids = _memory(queued, decided)
    got = [p["intent_id"] for p in _client(store, registry).get("/v1/intents/pending").json()["prompts"]]
    assert got == ids[decided:]


@pytest.mark.parametrize("queued", range(1, 7))
def test_every_pending_prompt_carries_the_fingerprint_it_will_be_signed_against(queued: int) -> None:
    store, registry, _ = _memory(queued)
    for row in _client(store, registry).get("/v1/intents/pending").json()["prompts"]:
        assert len(row["fingerprint"]) >= 8 and row["intent_id"] and row["mode"] == "paper"


# ------------------------------------------------------------------------------------------ passbook

@pytest.mark.parametrize("decided", range(0, 9))
@pytest.mark.parametrize("limit", [-1, 0, 1, 2, 5, 9, 501, 1000])
@pytest.mark.parametrize("offset", [-3, 0, 1, 4, 8, 20])
def test_the_passbook_is_newest_first_and_pages_by_limit_and_offset(decided: int, limit: int, offset: int) -> None:
    store, registry, ids = _memory(decided, decided)
    body = _client(store, registry).get("/v1/passbook", params={"limit": limit, "offset": offset}).json()
    newest_first = ids[::-1]
    want_limit, want_offset = min(max(limit, 0), 500), max(offset, 0)
    assert [e["intent_id"] for e in body["entries"]] == newest_first[want_offset: want_offset + want_limit]
    assert (body["limit"], body["offset"]) == (want_limit, want_offset)


@pytest.mark.parametrize("decided", range(1, 9))
def test_the_passbook_records_each_verdict_as_signed(decided: int) -> None:
    store, registry, ids = _memory(decided, decided)
    entries = _client(store, registry).get("/v1/passbook").json()["entries"]
    verdicts = {e["intent_id"]: e["verdict"] for e in entries}
    assert verdicts == {iid: ("ACCEPT" if i % 2 == 0 else "DECLINE") for i, iid in enumerate(ids)}


# ------------------------------------------------------------------------------------------ books

DEFAULT_CLASS = {"questrade": "equity", "kraken": "crypto", "ib": "multi", "mystery": "unknown"}


@pytest.mark.parametrize("venue", sorted(DEFAULT_CLASS))
@pytest.mark.parametrize("currency", ["USD", "CAD", "GBP", "AUD"])
@pytest.mark.parametrize("asset_class", [None, "equity", "crypto", "derivatives", "multi"])
def test_a_book_is_served_in_its_own_venue_class_and_currency_never_summed(
    tmp_path: Path, venue: str, currency: str, asset_class: str | None
) -> None:
    store, registry, _ = _memory(0)
    book = BookRef(venue, "sess-1", currency, asset_class) if asset_class else BookRef(venue, "sess-1", currency)
    body = _client(store, registry, state_dir=tmp_path, books=[book]).get("/v1/books").json()
    (row,) = body["books"]
    assert (row["venue"], row["currency"]) == (venue, currency)
    assert row["asset_class"] == (asset_class or DEFAULT_CLASS[venue])
    assert "aggregate" not in body and "readings" in row["meters"]


@pytest.mark.parametrize("n_books", range(1, 7))
def test_books_keep_their_order_and_none_is_merged(tmp_path: Path, n_books: int) -> None:
    store, registry, _ = _memory(0)
    books = [BookRef("kraken" if i % 2 else "ib", f"s{i}", "USD" if i % 2 else "CAD") for i in range(n_books)]
    rows = _client(store, registry, state_dir=tmp_path, books=books).get("/v1/books").json()["books"]
    assert [r["session_id"] for r in rows] == [f"s{i}" for i in range(n_books)]


@pytest.mark.parametrize("venue", sorted(DEFAULT_CLASS))
def test_a_book_with_no_journal_is_unread_not_zero(tmp_path: Path, venue: str) -> None:
    store, registry, _ = _memory(0)
    row = _client(store, registry, state_dir=tmp_path, books=[BookRef(venue, "never")]).get("/v1/books").json()["books"][0]
    assert row["meters"]["readings"] == {} or "equity" not in str(row["meters"]["readings"]).lower()
    assert any("unread, not zero" in n for n in row["meters"]["notes"])


# ------------------------------------------------------------------------------------------ stats

def _sqlite(tmp: Path) -> tuple[SqliteApprovalStore, SqliteCardRegistry]:
    registry = SqliteCardRegistry(tmp / "approval.db")
    registry.register(CARD, PEM)
    return SqliteApprovalStore(registry, tmp / "approval.db"), registry


@pytest.mark.parametrize("accepted", range(0, 4))
@pytest.mark.parametrize("declined", range(0, 4))
@pytest.mark.parametrize("expired", range(0, 3))
@pytest.mark.parametrize("pending", range(0, 3))
def test_stats_count_each_verdict_once_and_the_rate_ignores_expiry_and_pending(
    tmp_path: Path, accepted: int, declined: int, expired: int, pending: int
) -> None:
    store, _ = _sqlite(tmp_path)
    n = 0
    for decision, count in (("ACCEPT", accepted), ("DECLINE", declined)):
        for _ in range(count):
            p = store.publish(_intent(n), broker="kraken", mode="paper", ttl_seconds=300.0)
            n += 1
            assert store.respond(p.intent_id, decision=decision, card_id=CARD,  # type: ignore[arg-type]
                                 signature=KEY.sign(p.canonical.encode("utf-8")))
    for _ in range(expired):
        store.publish(_intent(n), broker="kraken", mode="paper", ttl_seconds=0.01)
        n += 1
    for _ in range(pending):
        store.publish(_intent(n), broker="kraken", mode="paper", ttl_seconds=300.0)
        n += 1
    if expired:
        time.sleep(0.05)
    store.pending()                                    # sweeps expired prompts
    s = session_stats(store, tmp_path, "sess", started_at=datetime.now(UTC) - timedelta(hours=1))
    assert (s["intents_approved"], s["intents_declined"], s["intents_expired"]) == (accepted, declined, expired)
    assert s["intents_pending"] == pending
    decided = accepted + declined
    assert s["acceptance_rate"] == (accepted / decided if decided else 0.0)
    assert s["session_equity"] is None and s["starting_equity"] is None, "no journal: unread, not zero"
