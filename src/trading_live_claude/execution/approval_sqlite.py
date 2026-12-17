"""SQLite-backed persistence for the approval store + card registry.

Same interfaces as :class:`~.approval.CardRegistry` and
:class:`~.approval.InMemoryApprovalStore`; different backing store. Enables:

  * Prompts survive a WebHUD restart. Unresolved rows re-appear in
    ``pending()`` on boot; their ``threading.Event`` is recreated empty
    (nothing is waiting on it after a restart, but the card can still
    resolve them via the same wire).
  * The passbook becomes ``SELECT … ORDER BY resolved_at DESC LIMIT`` on
    an indexed column — the ``passbook_max`` cap moves from a
    ``deque(maxlen=N)`` in memory to a query ``LIMIT``.
  * Card pubkeys and revocations persist across boots.

Single-schema, single-owner. Multi-tenant (owners + per-owner bearer
tokens) is a coordinator concept and the zero-vendor-infra decision
(NEXT_SESSION.md §11) took it off the near-term plan.

Concurrency model: one ``sqlite3.Connection`` per store guarded by a
``threading.RLock``. WAL journal, ``isolation_level=None`` for
autocommit — every write is its own transaction. Fine at the scale of
one card + a handful of paper-loop polls per second; if that pressure
ever changes, revisit before scaling up.
"""
from __future__ import annotations

import contextlib
import secrets
import sqlite3
import threading
import time
from base64 import b64encode
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Self, cast

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from ..logging_setup import get_logger
from .approval import (
    PassbookEntry,
    PendingPage,
    Prompt,
    Verdict,
    canonical_bytes,
    fingerprint,
    page_of,
    parse_cursor,
)
from .router import OrderIntent

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# schema                                                                      #
# --------------------------------------------------------------------------- #

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    card_id     TEXT PRIMARY KEY,
    pubkey_pem  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    revoked_at  TEXT
);

CREATE TABLE IF NOT EXISTS intents (
    intent_id       TEXT PRIMARY KEY,
    issued_at       TEXT NOT NULL,
    expires_at      TEXT NOT NULL,
    resolved_at     TEXT,
    verdict         TEXT,               -- NULL = pending
    consumed        INTEGER NOT NULL DEFAULT 0,
    broker          TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    action          TEXT NOT NULL,
    -- REAL, not INTEGER: the crypto sleeve sizes fractionally (sizing v2 routinely
    -- produces e.g. 4.18347861 PAXG). 2026-09-17: this column was INTEGER and both
    -- decoders cast with int(), so every rehydrated prompt and every passbook row
    -- truncated the quantity — the audit record disagreed with the fill, and a prompt
    -- reloaded after a restart would have DISPLAYED a size the card never signed.
    shares          REAL NOT NULL,
    entry           REAL NOT NULL,
    stop            REAL NOT NULL,
    target          REAL,
    notional_usd    REAL NOT NULL,
    risk_dollars    REAL NOT NULL,
    strategy        TEXT NOT NULL,
    account         TEXT NOT NULL,
    mode            TEXT NOT NULL,
    thesis          TEXT NOT NULL DEFAULT '',
    intel_ref       TEXT NOT NULL DEFAULT '',
    nonce           TEXT NOT NULL,
    canonical       TEXT NOT NULL,
    signer_card_id  TEXT,
    -- Audit evidence (2026-10-31). The card's signature used to be verified and then dropped, so
    -- an approval could not be re-verified later. NULL for an EXPIRED prompt (nothing signed it)
    -- and for every row written before this column existed: that evidence cannot be backfilled.
    signature       TEXT,
    signature_alg   TEXT,
    -- Publish order, for poll cursors (2026-12-04). Set inside the INSERT as MAX(seq) + 1, so two
    -- processes publishing into one file get distinct, increasing numbers. NULL for every row written
    -- before this column existed: those are served on a whole-queue poll, never by a cursor.
    seq             INTEGER,
    -- When a registered card FIRST fetched this prompt (2026-12-07), and which one said it was
    -- fetching. NULL = never fetched by a card that named itself, and for every earlier row.
    displayed_at    TEXT,
    displayed_by    TEXT
);

-- One row per database: the epoch half of every poll cursor, minted when the file is first opened.
-- A recreated file gets a new one, so a card's cursor for the old file reads the whole queue.
CREATE TABLE IF NOT EXISTS approval_meta (
    key     TEXT PRIMARY KEY,
    value   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_intents_resolved_at
    ON intents(resolved_at DESC);
CREATE INDEX IF NOT EXISTS idx_intents_pending
    ON intents(verdict) WHERE verdict IS NULL;
"""


def _open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(path),
        check_same_thread=False,   # we serialize with our own lock
        isolation_level=None,      # autocommit; every statement its own tx
        timeout=5.0,
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_SCHEMA)
    _migrate(conn)
    return conn


_SIG_ALG = "ed25519"


def _migrate(conn: sqlite3.Connection) -> None:
    """Additive column migrations for a database created before a column existed.

    Only ever ADD COLUMN (and indexes and the meta row beside it): no existing row is rewritten. A
    NULL signature is the honest record for an approval taken before signatures were stored, and a
    NULL seq for a prompt published before poll cursors existed.
    """
    have = {r[1] for r in conn.execute("PRAGMA table_info(intents)")}
    for column, ddl in (("signature", "signature TEXT"), ("signature_alg", "signature_alg TEXT"),
                        ("seq", "seq INTEGER"),
                        ("displayed_at", "displayed_at TEXT"), ("displayed_by", "displayed_by TEXT")):
        if column not in have:
            conn.execute(f"ALTER TABLE intents ADD COLUMN {ddl}")
            log.info("approval.db.migrated", added=column)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_intents_seq ON intents(seq)")
    conn.execute("INSERT OR IGNORE INTO approval_meta(key, value) VALUES ('epoch', ?)",
                 (secrets.token_hex(4),))


def _epoch(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT value FROM approval_meta WHERE key = 'epoch'").fetchone()
    return str(row[0])


# --------------------------------------------------------------------------- #
# registry                                                                    #
# --------------------------------------------------------------------------- #

class SqliteCardRegistry:
    """Persistent card pubkey registry. Same interface as ``CardRegistry``."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._conn = _open_db(self.db_path)
        self._lock = threading.RLock()
        self._cache: dict[str, Ed25519PublicKey] = {}
        self._reload_cache()


    # -- lifecycle ---------------------------------------------------------- #
    # These classes hold a sqlite connection for the life of the process, which is right for a
    # long-running WebHUD but left every short-lived instance to be reclaimed by the GC with its
    # connection still open — 45 ResourceWarnings across a test run, and on Windows an open handle
    # can also keep the .db file locked against a later rmtree. close() is explicit, the context
    # manager covers scoped use, and __del__ is the backstop for callers that do neither.

    def close(self) -> None:
        """Close the underlying connection. Safe to call twice."""
        conn = getattr(self, "_conn", None)
        self._conn = None  # type: ignore[assignment]
        if conn is not None:
            with contextlib.suppress(Exception):       # best-effort teardown
                conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:                         # pragma: no cover - GC timing
        self.close()

    def _reload_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            rows = self._conn.execute(
                "SELECT card_id, pubkey_pem FROM cards WHERE revoked_at IS NULL"
            ).fetchall()
            for card_id, pem in rows:
                try:
                    key = load_pem_public_key(pem.encode("utf-8"))
                    if isinstance(key, Ed25519PublicKey):
                        self._cache[card_id] = key
                except Exception as e:  # pragma: no cover — corrupt row
                    log.warning("approval.sqlite.bad_pubkey_row",
                                card_id=card_id, error=str(e))

    def register(self, card_id: str, pubkey_pem: bytes) -> None:
        key = load_pem_public_key(pubkey_pem)
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError("card pubkey must be Ed25519")
        now = datetime.now(UTC).isoformat()
        with self._lock:
            # Upsert — a re-register with a new pubkey replaces the old one.
            # revoked_at cleared so a previously-revoked card can be re-paired.
            self._conn.execute(
                "INSERT INTO cards(card_id, pubkey_pem, created_at, revoked_at) "
                "VALUES (?, ?, ?, NULL) "
                "ON CONFLICT(card_id) DO UPDATE SET "
                "  pubkey_pem = excluded.pubkey_pem, "
                "  revoked_at = NULL",
                (card_id, pubkey_pem.decode("utf-8"), now),
            )
            self._cache[card_id] = key
        log.info("approval.card_registered", card_id=card_id)

    def revoke(self, card_id: str) -> bool:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE cards SET revoked_at = ? "
                "WHERE card_id = ? AND revoked_at IS NULL",
                (now, card_id),
            )
            existed = cur.rowcount > 0
            self._cache.pop(card_id, None)
        if existed:
            log.info("approval.card_revoked", card_id=card_id)
        return existed

    def pubkey_pem(self, card_id: str) -> str | None:
        """The card's stored public key, revoked or not; None if it was never registered."""
        with self._lock:
            row = self._conn.execute(
                "SELECT pubkey_pem FROM cards WHERE card_id = ?", (card_id,)).fetchone()
        return row[0] if row else None

    def card_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._cache.keys())

    def verify(self, card_id: str, canonical: bytes, signature: bytes) -> bool:
        with self._lock:
            key = self._cache.get(card_id)
        if key is None:
            log.warning("approval.unknown_card", card_id=card_id)
            return False
        try:
            key.verify(signature, canonical)
            return True
        except InvalidSignature:
            log.warning("approval.bad_signature", card_id=card_id)
            return False


# --------------------------------------------------------------------------- #
# store                                                                       #
# --------------------------------------------------------------------------- #

_SIG_ALG = "ed25519"
# How often a waiter re-reads its row for an answer another process wrote to the same file.
WAIT_POLL_SECONDS = 0.5


_INTENT_COLS = (
    "intent_id, issued_at, expires_at, broker, symbol, action, shares, entry, "
    "stop, target, notional_usd, risk_dollars, strategy, account, mode, thesis, "
    "intel_ref, nonce, canonical"
)


def _row_to_prompt(row: tuple[Any, ...]) -> Prompt:
    return Prompt(
        intent_id=row[0],
        issued_at=datetime.fromisoformat(row[1]),
        expires_at=datetime.fromisoformat(row[2]),
        broker=row[3],
        symbol=row[4],
        action=row[5],
        shares=float(row[6]),   # never int(): fractional crypto sizes
        entry=float(row[7]),
        stop=float(row[8]),
        target=(float(row[9]) if row[9] is not None else None),
        notional_usd=float(row[10]),
        risk_dollars=float(row[11]),
        strategy=row[12],
        account=row[13],
        mode=row[14],
        thesis=row[15],
        intel_ref=row[16],
        nonce=row[17],
        canonical=row[18],
    )


class SqliteApprovalStore:
    """Persistent, thread-safe. Satisfies :class:`~.approval.ApprovalStore`."""

    def __init__(
        self,
        registry: SqliteCardRegistry,
        db_path: Path,
        *,
        passbook_max: int = 500,
    ) -> None:
        self._registry = registry
        self._conn = _open_db(Path(db_path))
        self._epoch = _epoch(self._conn)
        self._lock = threading.RLock()
        self._events: dict[str, threading.Event] = {}
        self._passbook_max = passbook_max
        # Rehydrate: any unresolved intent from a previous run gets a fresh
        # (unset) Event so `wait()` can still be called on it. Nothing was
        # actually blocked when we crashed, so this loses no state.
        self._rehydrate_pending_events()


    # -- lifecycle ---------------------------------------------------------- #
    # These classes hold a sqlite connection for the life of the process, which is right for a
    # long-running WebHUD but left every short-lived instance to be reclaimed by the GC with its
    # connection still open — 45 ResourceWarnings across a test run, and on Windows an open handle
    # can also keep the .db file locked against a later rmtree. close() is explicit, the context
    # manager covers scoped use, and __del__ is the backstop for callers that do neither.

    def close(self) -> None:
        """Close the underlying connection. Safe to call twice."""
        conn = getattr(self, "_conn", None)
        self._conn = None  # type: ignore[assignment]
        if conn is not None:
            with contextlib.suppress(Exception):       # best-effort teardown
                conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:                         # pragma: no cover - GC timing
        self.close()

    def _rehydrate_pending_events(self) -> None:
        with self._lock:
            for row in self._conn.execute(
                "SELECT intent_id FROM intents WHERE verdict IS NULL"
            ):
                self._events[row[0]] = threading.Event()

    # -- helpers ---------------------------------------------------------- #

    @staticmethod
    def _mint_intent_id() -> str:
        return f"{int(time.time_ns()):016x}-{secrets.token_hex(6)}"

    def _intent_id_for(self, intent: OrderIntent) -> str:
        """The router-minted intent id, so the prompt and every other record share one identity.

        An intent published a second time (re-prompted after an expiry) gets a fresh id: the
        table keys on it, and a second prompt is a second thing the card is asked to sign.
        """
        wanted = getattr(intent, "intent_id", "") or ""
        if wanted:
            with self._lock:
                taken = self._conn.execute(
                    "SELECT 1 FROM intents WHERE intent_id = ?", (wanted,)).fetchone()
            if not taken:
                return wanted
        return self._mint_intent_id()

    def _sweep_expired(self) -> None:
        """Move any past-TTL, still-unresolved intents to EXPIRED."""
        now = datetime.now(UTC).isoformat()
        with self._lock:
            expired = self._conn.execute(
                "UPDATE intents SET verdict = 'EXPIRED', resolved_at = ? "
                "WHERE verdict IS NULL AND expires_at <= ? "
                "RETURNING intent_id",
                (now, now),
            ).fetchall()
            for (intent_id,) in expired:
                ev = self._events.pop(intent_id, None)
                if ev is not None:
                    ev.set()

    # -- ApprovalStore ---------------------------------------------------- #

    def publish(
        self,
        intent: OrderIntent,
        *,
        mode: str,
        broker: str,
        ttl_seconds: float,
        thesis: str = "",
        intel_ref: str = "",
    ) -> Prompt:
        now = datetime.now(UTC)
        intent_id = self._intent_id_for(intent)
        nonce = secrets.token_hex(16)
        notional = float(intent.shares) * float(intent.entry)
        canonical = canonical_bytes(
            broker=broker,
            action=intent.action.value,
            symbol=intent.symbol,
            shares=intent.shares,
            entry=intent.entry,
            notional_usd=notional,
            account=intent.account_number,
            intent_id=intent_id,
            nonce=nonce,
            limit=getattr(intent, "limit_price", None),
        ).decode("utf-8")
        prompt = Prompt(
            intent_id=intent_id,
            issued_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
            broker=broker,
            symbol=intent.symbol,
            action=intent.action.value,
            shares=intent.shares,
            entry=intent.entry,
            stop=intent.stop,
            target=intent.target,
            notional_usd=notional,
            risk_dollars=intent.risk_dollars,
            strategy=intent.strategy,
            account=intent.account_number,
            mode=mode,
            thesis=thesis[:140],
            intel_ref=intel_ref,
            nonce=nonce,
            canonical=canonical,
        )
        with self._lock:
            self._sweep_expired()
            self._conn.execute(
                # seq inside the INSERT: one statement, one write lock, so two processes on one
                # file can never take the same number or commit a lower one after a higher one.
                f"INSERT INTO intents({_INTENT_COLS}, seq) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "(SELECT COALESCE(MAX(seq), 0) + 1 FROM intents))",
                (
                    prompt.intent_id, prompt.issued_at.isoformat(),
                    prompt.expires_at.isoformat(), prompt.broker, prompt.symbol,
                    prompt.action, prompt.shares, prompt.entry, prompt.stop,
                    prompt.target, prompt.notional_usd, prompt.risk_dollars,
                    prompt.strategy, prompt.account, prompt.mode, prompt.thesis,
                    prompt.intel_ref, prompt.nonce, prompt.canonical,
                ),
            )
            self._events[intent_id] = threading.Event()
        log.info("approval.published", intent_id=intent_id, symbol=intent.symbol,
                 shares=intent.shares, ttl=ttl_seconds)
        return prompt

    def wait(self, intent_id: str, *, timeout: float | None = None) -> Verdict:
        with self._lock:
            row = self._conn.execute(
                "SELECT verdict, expires_at FROM intents WHERE intent_id = ?",
                (intent_id,),
            ).fetchone()
            if row is None:
                raise KeyError(intent_id)
            verdict, expires_at_iso = row
            if verdict is not None:
                return cast(Verdict, verdict)
            ev = self._events.get(intent_id)
            if ev is None:
                ev = threading.Event()
                self._events[intent_id] = ev

        expires_at = datetime.fromisoformat(expires_at_iso)
        remaining = (expires_at - datetime.now(UTC)).total_seconds()
        wait_for = remaining if timeout is None else min(remaining, timeout)
        deadline = time.monotonic() + max(wait_for, 0.0)
        # The event wakes a waiter at once when this process recorded the answer. An answer written by
        # another process sharing the file (a standalone WebHUD, `--card-attach`) sets no event here, so
        # the row is re-read every WAIT_POLL_SECONDS; otherwise an ACCEPT would sit unseen until expiry.
        while (left := deadline - time.monotonic()) > 0:
            if ev.wait(timeout=min(left, WAIT_POLL_SECONDS)):
                break
            with self._lock:
                row = self._conn.execute(
                    "SELECT verdict FROM intents WHERE intent_id = ?", (intent_id,),
                ).fetchone()
            if row is not None and row[0] is not None:
                break

        with self._lock:
            row = self._conn.execute(
                "SELECT verdict FROM intents WHERE intent_id = ?", (intent_id,),
            ).fetchone()
            if row is None or row[0] is None:
                # No response before the caller's timeout. Surface as EXPIRED
                # so the router journals and drops. (Same shape as the
                # in-memory store's caller-timeout handling.)
                self._conn.execute(
                    "UPDATE intents SET verdict = 'EXPIRED', resolved_at = ? "
                    "WHERE intent_id = ? AND verdict IS NULL",
                    (datetime.now(UTC).isoformat(), intent_id),
                )
                self._events.pop(intent_id, None)
                return "EXPIRED"
            return cast(Verdict, row[0])

    def pending(self) -> list[Prompt]:
        with self._lock:
            self._sweep_expired()
            rows = self._conn.execute(
                f"SELECT {_INTENT_COLS} FROM intents WHERE verdict IS NULL "
                "ORDER BY issued_at ASC"
            ).fetchall()
        return [_row_to_prompt(r) for r in rows]

    def pending_page(self, *, since: str | None = None, limit: int | None = None) -> PendingPage:
        with self._lock:
            self._sweep_expired()
            # top first, then rows no newer than it: a prompt another process publishes in between
            # numbers above top and comes on the next poll, so the cursor can never pass it by.
            top = int(self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM intents").fetchone()[0])
            after = parse_cursor(since, self._epoch)
            fetch = -1 if limit is None else limit + 1        # one past the limit says `more`
            if after is None or after > top:
                # the whole queue, rows from before seq existed included
                rows = self._conn.execute(
                    f"SELECT {_INTENT_COLS}, seq FROM intents WHERE verdict IS NULL "
                    "AND (seq IS NULL OR seq <= ?) ORDER BY COALESCE(seq, 0), issued_at LIMIT ?",
                    (top, fetch)).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT {_INTENT_COLS}, seq FROM intents WHERE verdict IS NULL "
                    "AND seq > ? AND seq <= ? ORDER BY seq LIMIT ?",
                    (after, top, fetch)).fetchall()
        return page_of([(_row_to_prompt(r[:-1]), r[-1]) for r in rows],
                       top=top, epoch=self._epoch, limit=limit)

    def mark_displayed(self, intent_ids: Iterable[str], card_id: str) -> int:
        """Record that a registered card has been served these still-pending prompts. Only the first
        fetch of each is kept. Returns how many prompts were newly marked."""
        now, n = datetime.now(UTC).isoformat(), 0
        with self._lock:
            for iid in intent_ids:
                cur = self._conn.execute(
                    "UPDATE intents SET displayed_at = ?, displayed_by = ? "
                    "WHERE intent_id = ? AND verdict IS NULL AND displayed_at IS NULL", (now, card_id, iid))
                n += cur.rowcount
        return n

    def respond(
        self,
        intent_id: str,
        *,
        decision: Literal["ACCEPT", "DECLINE"],
        card_id: str,
        signature: bytes,
    ) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT verdict, consumed, expires_at, canonical "
                "FROM intents WHERE intent_id = ?",
                (intent_id,),
            ).fetchone()
            if row is None:
                log.warning("approval.response_unknown_intent", intent_id=intent_id)
                return False
            verdict, consumed, expires_at_iso, canonical = row
            if consumed or verdict is not None:
                log.warning("approval.response_replay", intent_id=intent_id,
                            prior_verdict=verdict)
                return False
            if datetime.fromisoformat(expires_at_iso) <= datetime.now(UTC):
                self._conn.execute(
                    "UPDATE intents SET verdict = 'EXPIRED', resolved_at = ? "
                    "WHERE intent_id = ? AND verdict IS NULL",
                    (datetime.now(UTC).isoformat(), intent_id),
                )
                ev = self._events.pop(intent_id, None)
                if ev is not None:
                    ev.set()
                return False

        if not self._registry.verify(card_id, canonical.encode("utf-8"), signature):
            # Do NOT consume; a real card can still respond within TTL.
            return False

        with self._lock:
            now = datetime.now(UTC).isoformat()
            cur = self._conn.execute(
                "UPDATE intents SET verdict = ?, consumed = 1, "
                "resolved_at = ?, signer_card_id = ?, signature = ?, signature_alg = ? "
                "WHERE intent_id = ? AND verdict IS NULL",
                (decision, now, card_id, b64encode(signature).decode("ascii"), _SIG_ALG,
                 intent_id),
            )
            if cur.rowcount != 1:
                log.warning("approval.response_replay", intent_id=intent_id)
                return False
            ev = self._events.pop(intent_id, None)
            if ev is not None:
                ev.set()
        log.info("approval.response", intent_id=intent_id, decision=decision,
                 card_id=card_id)
        return True

    def audit_record(self, intent_id: str) -> dict[str, object] | None:
        """Everything needed to re-verify one approval offline, with no WebHUD running.

        The canonical bytes that were signed, the signature, the signing card, and that card's
        public key even if it has since been revoked (``revoked_at`` says so). ``signature`` is
        None for an EXPIRED prompt and for approvals taken before signatures were stored.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT i.intent_id, i.verdict, i.issued_at, i.resolved_at, i.canonical,"
                "       i.signature, i.signature_alg, i.signer_card_id, c.pubkey_pem, c.revoked_at,"
                "       i.displayed_at, i.displayed_by "
                "FROM intents i LEFT JOIN cards c ON c.card_id = i.signer_card_id "
                "WHERE i.intent_id = ?", (intent_id,)).fetchone()
        if row is None:
            return None
        keys = ("intent_id", "verdict", "issued_at", "resolved_at", "canonical", "signature",
                "signature_alg", "signer_card_id", "pubkey_pem", "revoked_at",
                "first_displayed_at", "displayed_by")
        rec = dict(zip(keys, row, strict=True))
        rec["card_revoked_at"] = rec["revoked_at"]  # the name the other approval records use
        return rec

    def passbook(self, *, limit: int = 50, offset: int = 0) -> list[PassbookEntry]:
        if limit <= 0:
            return []
        limit = min(limit, self._passbook_max)
        offset = max(offset, 0)
        with self._lock:
            rows = self._conn.execute(
                "SELECT intent_id, resolved_at, verdict, broker, symbol, action, "
                "  shares, notional_usd, strategy, thesis, intel_ref, "
                "  signer_card_id, canonical, issued_at "
                "FROM intents WHERE verdict IS NOT NULL "
                "ORDER BY resolved_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [
            PassbookEntry(
                intent_id=r[0],
                resolved_at=datetime.fromisoformat(r[1]),
                verdict=r[2],
                broker=r[3],
                symbol=r[4],
                action=r[5],
                shares=float(r[6]),     # never int(): fractional crypto sizes
                notional_usd=float(r[7]),
                strategy=r[8],
                thesis=r[9],
                intel_ref=r[10],
                card_id=r[11],
                # Phase 6: derived from the stored canonical bytes, so the history view shows the
                # same value the card displayed when it signed.
                fingerprint=fingerprint(str(r[12]).encode("utf-8")) if r[12] else "",
                issued_at=datetime.fromisoformat(r[13]) if r[13] else None,
            )
            for r in rows
        ]
