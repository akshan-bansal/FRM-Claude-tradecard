"""Card-approval layer that wraps :class:`Router`.

Convenience helper :func:`wire_card_approval` builds the store, registry, VS
engine and background WebHUD thread in one shot — used by the paper-trading
scripts under the ``--require-card`` flag.


An ``ApprovalRouter`` publishes each risk-passed intent to an
:class:`ApprovalStore`, waits for a card-signed ACCEPT / DECLINE / expiry,
and only then forwards the intent to the underlying router.

The engine here is the server-side counterpart of an ESP32-hosted approval
card. The ESP32:

  1. long-polls (or subscribes over BLE via a phone bridge) for pending
     prompts,
  2. renders the compact prompt on its e-ink display,
  3. reads a user tap on ACCEPT / DECLINE,
  4. signs the intent's ``canonical`` byte string with an Ed25519 key held
     in its secure element,
  5. POSTs the signed response back.

The router NEVER trusts a response whose signature does not verify against
the pubkey the card registered at pairing time, and never trusts a
response for an intent that has expired or already been consumed.
"""
from __future__ import annotations

import hashlib
import secrets
import threading
import time
from base64 import b64decode, b64encode
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from .approval_asgi import BookRef
    from .approval_sqlite import SqliteApprovalStore, SqliteCardRegistry

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from ..brokers.models import Order, plain_decimal
from ..logging_setup import get_logger
from .router import OrderIntent, Router

log = get_logger(__name__)

THESIS_MAX = 140   # the VS engine's limit; the card pans what does not fit


def gap_clause(decision: object) -> str:
    """The card's line for a gap-risk trim, or "" when the gate left the size alone.

    The trimmed size is already in the signed bytes. This only says why it is smaller, as unsigned context."""
    for trim in getattr(decision, "trims", None) or []:
        if trim.get("cap") == "gap_risk":
            loss = (getattr(decision, "observed", {}) or {}).get("gap_risk", {}).get("loss_fraction")
            gap = f" for {loss:.1%} gap" if isinstance(loss, (int, float)) else ""
            return f"gap-trim {trim['from_shares']:g}>{trim['to_shares']:g}{gap}"
    return ""


def with_risk_clause(clause: str, thesis: str) -> str:
    """Put a risk clause first, so truncation to ``THESIS_MAX`` drops the narrative, never the risk.

    ``~`` marks the cut, as the card's ``fit`` does: its 5x7 font is ASCII."""
    if not clause:
        return thesis
    joined = f"{clause}; {thesis}" if thesis else clause
    return joined if len(joined) <= THESIS_MAX else joined[: THESIS_MAX - 1] + "~"

Verdict = Literal["ACCEPT", "DECLINE", "EXPIRED"]


# --------------------------------------------------------------------------- #
# canonical string                                                            #
# --------------------------------------------------------------------------- #

def canonical_bytes(
    *,
    broker: str,
    action: str,
    symbol: str,
    shares: float,
    entry: float,
    notional_usd: float,
    account: str,
    intent_id: str,
    nonce: str,
    limit: float | None = None,
) -> bytes:
    """Bytes the card must sign. WYSIWYS: every field a user cares about is in here.

    ``broker`` is included so a MITM cannot silently redirect an approved
    intent from (say) IB to Kraken and back — the destination brokerage is
    part of what the user is approving.

    ``limit`` is the worst price the order may fill at, present only for a ``marketable_limit`` entry (user's call,
    2026-12-06). It is appended as a tenth field, so every market order's bytes, and every deployed card's signature
    over them, are unchanged. Firmware that reads nine fields refuses a ten-field prompt, the safe failure.
    """
    parts = [
        broker,
        action,
        symbol,
        # Whole quantities keep the historical "12" form, so deployed-card
        # signatures are unchanged; fractional crypto must not truncate to 0.
        plain_decimal(shares),
        f"{float(entry):.4f}",
        f"{float(notional_usd):.2f}",
        account,
        intent_id,
        nonce,
    ]
    if limit is not None:
        parts.append(f"{float(limit):.4f}")
    return "|".join(parts).encode("utf-8")


def fingerprint(canonical: bytes, *, chars: int = 8) -> str:
    """Human-comparable digest of the exact bytes signed: ``7F3A...91C2``.

    ``chars`` hex characters of the SHA-256 digest are shown, split evenly between head and tail.
    It is for eyeballing that the desk panel and the card screen refer to the same intent;
    verification always uses the full signature over the full canonical bytes, never this.

    Derive it from the stored record the card was served, not by recomputing the fields from a
    separate source, or the display and the signature can drift apart.
    """
    if chars < 2 or chars % 2:
        raise ValueError(f"chars must be an even number >= 2, got {chars}")
    d = hashlib.sha256(canonical).hexdigest().upper()
    return f"{d[: chars // 2]}...{d[-(chars // 2):]}"


# --------------------------------------------------------------------------- #
# data classes                                                                #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Prompt:
    """The payload rendered on the card and delivered by ``GET /intents/pending``."""

    intent_id: str
    issued_at: datetime
    expires_at: datetime
    broker: str            # "ib" | "kraken" | "questrade" — destination brokerage
    symbol: str
    action: str
    shares: float
    entry: float
    stop: float
    target: float | None
    notional_usd: float
    risk_dollars: float
    strategy: str
    account: str
    mode: str
    thesis: str            # short natural-language reason for the trade (<=140 chars)
    intel_ref: str         # opaque id for full VS investment-engine writeup
    nonce: str
    canonical: str

    @property
    def fingerprint(self) -> str:
        """``7F3A...91C2`` over the exact bytes the card signs (see ``fingerprint()``)."""
        return fingerprint(self.canonical.encode("utf-8"))

    def to_dict(self) -> dict[str, object]:
        return {
            "intent_id": self.intent_id,
            "issued_at": self.issued_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "broker": self.broker,
            "symbol": self.symbol,
            "action": self.action,
            "shares": self.shares,
            "entry": self.entry,
            "stop": self.stop,
            "target": self.target,
            "notional_usd": self.notional_usd,
            "risk_dollars": self.risk_dollars,
            "strategy": self.strategy,
            "account": self.account,
            "mode": self.mode,
            "thesis": self.thesis,
            "intel_ref": self.intel_ref,
            "nonce": self.nonce,
            "canonical": self.canonical,
            "fingerprint": self.fingerprint,
        }


@dataclass
class _PendingEntry:
    prompt: Prompt
    event: threading.Event = field(default_factory=threading.Event)
    verdict: Verdict | None = None
    consumed: bool = False
    signature: bytes | None = None
    signer_card_id: str | None = None
    seq: int = 0                       # publish order; what a poll cursor counts
    displayed_at: datetime | None = None      # first fetch by a registered card (``mark_displayed``)
    displayed_by: str | None = None


@dataclass(frozen=True)
class PendingPage:
    """One poll's share of the queue.

    A poll used to carry every pending prompt, every time: about 0.57 KB per prompt, resent until
    each one is resolved, so the bytes a card took in over a backlog's life grew with the square of
    its size, and 29 prompts overflowed the firmware's 16 KB receive buffer. A card now sends back
    the ``cursor`` it was given and gets only the prompts published since; ``more`` says a ``limit``
    held some back, to be fetched at once with the new cursor.
    """

    prompts: list[Prompt]
    cursor: str
    more: bool = False


def parse_cursor(cursor: str | None, epoch: str) -> int | None:
    """The sequence number in an ``<epoch>.<seq>`` cursor, or None to send the whole queue.

    None when the cursor is absent, malformed, or minted by another store: an in-memory store that
    restarted, or a database that was recreated. Its numbers mean nothing here, and honouring them
    could skip a prompt for good; the whole queue costs one large poll and nothing else.
    """
    if not cursor:
        return None
    ep, _, seq = cursor.partition(".")
    if ep != epoch or not seq.isdigit() or len(seq) > 18:
        return None
    return int(seq)


def page_of(rows: list[tuple[Prompt, int | None]], *, top: int, epoch: str,
            limit: int | None) -> PendingPage:
    """Cut ``rows`` (pending, in publish order, none past ``top``) to ``limit`` and set the cursor.

    The cursor is ``top`` when the page holds everything, so a later poll starts after every prompt
    this one could have seen; it is the last prompt served when ``limit`` cut the page short.
    """
    more = limit is not None and len(rows) > limit
    if more:
        rows = rows[:limit]
        last = next((seq for _, seq in reversed(rows) if seq is not None), 0)
        return PendingPage([p for p, _ in rows], f"{epoch}.{last}", True)
    return PendingPage([p for p, _ in rows], f"{epoch}.{top}", False)


@dataclass(frozen=True)
class PassbookEntry:
    """A resolved prompt — mirrors what the on-device passbook stores, but
    server-side and with more detail (thesis, notional, signer's card_id)."""

    intent_id: str
    resolved_at: datetime
    verdict: Verdict
    broker: str
    symbol: str
    action: str
    shares: float
    notional_usd: float
    strategy: str
    thesis: str
    intel_ref: str
    card_id: str | None       # who signed the ACCEPT / DECLINE; None for EXPIRED
    # Phase 6: the fingerprint of the canonical bytes this verdict covered. Empty only for a row
    # recorded before the canonical string was kept alongside the passbook entry.
    fingerprint: str = ""
    # When the prompt was put in front of the card. Carried so response time is computable from a
    # passbook row alone: without it a reader can only see when a verdict landed, not how long the
    # holder took, and the metric that needed it was returning a constant instead.
    issued_at: datetime | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "intent_id": self.intent_id,
            "resolved_at": self.resolved_at.isoformat(),
            "verdict": self.verdict,
            "broker": self.broker,
            "symbol": self.symbol,
            "action": self.action,
            "shares": self.shares,
            "notional_usd": self.notional_usd,
            "strategy": self.strategy,
            "thesis": self.thesis,
            "intel_ref": self.intel_ref,
            "card_id": self.card_id,
            "fingerprint": self.fingerprint,
        }


# --------------------------------------------------------------------------- #
# signature verification                                                      #
# --------------------------------------------------------------------------- #

class CardRegistry:
    """Maps card_id → Ed25519 public key. Populated at pairing time."""

    def __init__(self) -> None:
        self._keys: dict[str, Ed25519PublicKey] = {}
        self._lock = threading.Lock()

    def register(self, card_id: str, pubkey_pem: bytes) -> None:
        key = load_pem_public_key(pubkey_pem)
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError("card pubkey must be Ed25519")
        with self._lock:
            self._keys[card_id] = key
        log.info("approval.card_registered", card_id=card_id)

    def revoke(self, card_id: str) -> bool:
        """Remove a card's pubkey. Returns True if it was registered."""
        with self._lock:
            existed = self._keys.pop(card_id, None) is not None
        if existed:
            log.info("approval.card_revoked", card_id=card_id)
        return existed

    def card_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._keys.keys())

    def pubkey_pem(self, card_id: str) -> str | None:
        """The card's public key as PEM, for an audit record; None if the card is unknown."""
        with self._lock:
            key = self._keys.get(card_id)
        if key is None:
            return None
        return key.public_bytes(serialization.Encoding.PEM,
                                serialization.PublicFormat.SubjectPublicKeyInfo).decode("ascii")

    def verify(self, card_id: str, canonical: bytes, signature: bytes) -> bool:
        with self._lock:
            key = self._keys.get(card_id)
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

class ApprovalStore(Protocol):
    def publish(
        self,
        intent: OrderIntent,
        *,
        mode: str,
        broker: str,
        ttl_seconds: float,
        thesis: str = ...,
        intel_ref: str = ...,
    ) -> Prompt: ...
    def wait(self, intent_id: str, *, timeout: float | None = None) -> Verdict: ...
    def pending(self) -> list[Prompt]: ...
    def pending_page(self, *, since: str | None = None,
                     limit: int | None = None) -> PendingPage: ...

    def mark_displayed(self, intent_ids: Iterable[str], card_id: str) -> int: ...
    def respond(
        self,
        intent_id: str,
        *,
        decision: Literal["ACCEPT", "DECLINE"],
        card_id: str,
        signature: bytes,
    ) -> bool: ...
    def passbook(self, *, limit: int = 50, offset: int = 0) -> list[PassbookEntry]: ...


class InMemoryApprovalStore:
    """Thread-safe, single-process store. Fine for a laptop WebHUD + one card.

    Keeps a bounded FIFO ``passbook`` of resolved prompts (ACCEPT / DECLINE
    / EXPIRED) capped at ``passbook_max`` entries. Exposed by the WebHUD as
    ``GET /passbook`` for a companion dashboard or an off-card history view.
    """

    def __init__(self, registry: CardRegistry, *, passbook_max: int = 500) -> None:
        self._registry = registry
        self._entries: dict[str, _PendingEntry] = {}
        self._lock = threading.Lock()
        self._passbook: deque[PassbookEntry] = deque(maxlen=passbook_max)
        self._seq = 0
        self._epoch = secrets.token_hex(4)    # new per process: a restart invalidates old cursors

    # -- helpers ---------------------------------------------------------- #

    @staticmethod
    def _mint_intent_id() -> str:
        # Time-prefixed hex so pending lists sort naturally on the card.
        return f"{int(time.time_ns()):016x}-{secrets.token_hex(6)}"

    def _sweep_expired(self, now: datetime) -> None:
        for entry in list(self._entries.values()):
            if entry.verdict is None and entry.prompt.expires_at <= now:
                entry.verdict = "EXPIRED"
                self._passbook.append(self._entry_to_passbook(entry, card_id=None, at=now))
                entry.event.set()

    @staticmethod
    def _entry_to_passbook(
        entry: _PendingEntry, *, card_id: str | None, at: datetime,
    ) -> PassbookEntry:
        p = entry.prompt
        assert entry.verdict is not None
        return PassbookEntry(
            intent_id=p.intent_id,
            resolved_at=at,
            verdict=entry.verdict,
            broker=p.broker,
            symbol=p.symbol,
            action=p.action,
            shares=p.shares,
            notional_usd=p.notional_usd,
            strategy=p.strategy,
            thesis=p.thesis,
            intel_ref=p.intel_ref,
            card_id=card_id,
            fingerprint=p.fingerprint,
            issued_at=p.issued_at,
        )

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
        wanted = getattr(intent, "intent_id", "") or ""
        with self._lock:     # reuse the router's id unless this intent was already prompted
            intent_id = wanted if wanted and wanted not in self._entries else self._mint_intent_id()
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
            self._sweep_expired(now)
            self._seq += 1                    # under the lock that inserts: dict order == seq order
            self._entries[intent_id] = _PendingEntry(prompt=prompt, seq=self._seq)
        log.info("approval.published", intent_id=intent_id, symbol=intent.symbol,
                 shares=intent.shares, ttl=ttl_seconds)
        return prompt

    def wait(self, intent_id: str, *, timeout: float | None = None) -> Verdict:
        with self._lock:
            entry = self._entries.get(intent_id)
        if entry is None:
            raise KeyError(intent_id)

        remaining = (entry.prompt.expires_at - datetime.now(UTC)).total_seconds()
        wait_for = remaining if timeout is None else min(remaining, timeout)
        wait_for = max(wait_for, 0.0)
        entry.event.wait(timeout=wait_for)

        with self._lock:
            if entry.verdict is None:
                # Timed out; treat as expired if the prompt is past its window.
                if entry.prompt.expires_at <= datetime.now(UTC):
                    entry.verdict = "EXPIRED"
                else:
                    # Caller's own timeout, prompt still live — surface as EXPIRED
                    # to the router (it will journal and drop the intent).
                    entry.verdict = "EXPIRED"
                entry.event.set()
            return entry.verdict

    def pending(self) -> list[Prompt]:
        now = datetime.now(UTC)
        with self._lock:
            self._sweep_expired(now)
            return [e.prompt for e in self._entries.values() if e.verdict is None]

    def pending_page(self, *, since: str | None = None, limit: int | None = None) -> PendingPage:
        now = datetime.now(UTC)
        with self._lock:
            self._sweep_expired(now)
            top = self._seq
            after = parse_cursor(since, self._epoch)
            if after is None or after > top:     # no cursor, or not one this store could have issued
                after = 0
            rows: list[tuple[Prompt, int | None]] = [
                (e.prompt, e.seq) for e in self._entries.values()
                if e.verdict is None and e.seq > after]
        return page_of(rows, top=top, epoch=self._epoch, limit=limit)

    def mark_displayed(self, intent_ids: Iterable[str], card_id: str) -> int:
        """Record that a registered card has been served these still-pending prompts. Only the first
        fetch of each is kept. Returns how many prompts were newly marked."""
        now, n = datetime.now(UTC), 0
        with self._lock:
            for iid in intent_ids:
                entry = self._entries.get(iid)
                if entry is not None and entry.verdict is None and entry.displayed_at is None:
                    entry.displayed_at, entry.displayed_by = now, card_id
                    n += 1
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
            entry = self._entries.get(intent_id)
            if entry is None:
                log.warning("approval.response_unknown_intent", intent_id=intent_id)
                return False
            if entry.consumed or entry.verdict is not None:
                log.warning("approval.response_replay", intent_id=intent_id,
                            prior_verdict=entry.verdict)
                return False
            if entry.prompt.expires_at <= datetime.now(UTC):
                entry.verdict = "EXPIRED"
                entry.event.set()
                return False

        canonical = entry.prompt.canonical.encode("utf-8")
        if not self._registry.verify(card_id, canonical, signature):
            # Do NOT consume the entry; a genuine card can still respond.
            return False

        with self._lock:
            # Re-check: the lock was released during verify, so a concurrent
            # response may have resolved this prompt in the meantime.
            if entry.consumed or entry.verdict is not None:
                log.warning("approval.response_replay", intent_id=intent_id,
                            prior_verdict=entry.verdict)
                return False
            entry.consumed = True
            entry.verdict = decision
            entry.signature = signature
            entry.signer_card_id = card_id
            self._passbook.append(
                self._entry_to_passbook(entry, card_id=card_id, at=datetime.now(UTC))
            )
            entry.event.set()
        log.info("approval.response", intent_id=intent_id, decision=decision, card_id=card_id)
        return True

    def audit_record(self, intent_id: str) -> dict[str, object] | None:
        """The same evidence ``SqliteApprovalStore.audit_record`` returns, from memory."""
        with self._lock:
            entry = self._entries.get(intent_id)
        if entry is None:
            return None
        sig = entry.signature
        return {"intent_id": intent_id, "verdict": entry.verdict,
                "issued_at": entry.prompt.issued_at.isoformat(), "resolved_at": None,
                "canonical": entry.prompt.canonical,
                "signature": b64encode(sig).decode("ascii") if sig else None,
                "signature_alg": "ed25519" if sig else None,
                "signer_card_id": entry.signer_card_id,
                "first_displayed_at": entry.displayed_at.isoformat() if entry.displayed_at else None,
                "displayed_by": entry.displayed_by,
                "pubkey_pem": self._registry.pubkey_pem(entry.signer_card_id)
                if entry.signer_card_id else None, "revoked_at": None}

    def passbook(self, *, limit: int = 50, offset: int = 0) -> list[PassbookEntry]:
        """Newest-first view of resolved prompts. ``limit`` capped at 500."""
        if limit <= 0:
            return []
        limit = min(limit, 500)
        offset = max(offset, 0)
        with self._lock:
            snapshot = list(self._passbook)
        # Newest-first
        snapshot.reverse()
        return snapshot[offset : offset + limit]


# --------------------------------------------------------------------------- #
# router wrapper                                                              #
# --------------------------------------------------------------------------- #

ThesisFn = "Callable[[OrderIntent, str], tuple[str, str]]"  # (intent, broker) -> (thesis, intel_ref)

# The brokers a card prompt can name: the WebHUD's ``Broker`` literal, which is also in the signed bytes.
_CARD_BROKERS = {"ib": "ib", "ib_web": "ib", "kraken": "kraken", "questrade": "questrade",
                 "paper": "paper", "global": "global"}


def card_broker(broker: object) -> str:
    """The broker a card prompt names and the card signs. A paper broker names the venue it fills against
    (``kraken``); the prompt's ``mode`` is what says paper. Raises for a broker the protocol cannot name,
    so a session fails at start instead of publishing prompts the WebHUD cannot serve (2026-10-31: a
    paper Kraken session published ``broker="paper"`` and every ``GET /v1/intents/pending`` was a 500)."""
    for key in (getattr(broker, "venue", None), getattr(broker, "name", None)):
        if isinstance(key, str) and key in _CARD_BROKERS:
            return _CARD_BROKERS[key]
    raise ValueError(f"card approval cannot name broker {getattr(broker, 'name', broker)!r}: "
                     f"its venue must be one of {sorted(_CARD_BROKERS)}")


class ApprovalRouter:
    """Wraps a :class:`Router` and requires a card-signed ACCEPT before dispatch.

    Ordering matters: risk gates run FIRST. We never prompt the user for
    something the router would reject anyway.

    If ``thesis_fn`` is supplied, it is called after the gates pass and
    before the prompt is published. It should return ``(thesis, intel_ref)``
    — see :mod:`trading_live_claude.intel.vs_engine` for the default
    implementation. Any exception raised by ``thesis_fn`` is swallowed and
    the prompt is published with empty intel fields; the trading loop
    should not fail because the narrator is unavailable.
    """

    def __init__(
        self,
        inner: Router,
        *,
        store: ApprovalStore,
        ttl_seconds: float = 90.0,
        thesis_fn: object | None = None,
    ) -> None:
        if inner.mode == "autonomous":
            # Autonomous == no human loop. Card approval is incompatible.
            raise ValueError(
                "ApprovalRouter cannot wrap an autonomous Router; pick one loop."
            )
        self.inner = inner
        self.store = store
        self.ttl_seconds = ttl_seconds
        self.thesis_fn = thesis_fn
        # One signed venue per route, named at start so an unnameable broker fails here, not on the
        # first prompt. The prompt names the route the intent will actually go out on.
        self.card_venues = {route: card_broker(b) for route, b in inner.brokers.items()}
        self.card_venue = self.card_venues[inner.default_broker]

    def submit(
        self,
        intent: OrderIntent,
        *,
        equity: float,
        existing_risk: float,
        open_positions: int,
        current_open_notional: float = 0.0,
    ) -> Order | None:
        self.inner.announce_intent(intent)
        requested_shares = intent.shares
        decision = self.inner._gate(
            intent,
            equity=equity,
            existing_risk=existing_risk,
            open_positions=open_positions,
            current_open_notional=current_open_notional,
        )
        # The pre-prompt gate is a decision in its own right: without this row the chain would
        # begin at INTENT_SENT, and a rejection here would leave no gate record at all.
        self.inner.record_gate(intent, decision, requested_shares=requested_shares, equity=equity,
                               existing_risk=existing_risk, open_positions=open_positions,
                               current_open_notional=current_open_notional, via="approval-router")
        if not decision.accepted:
            self.inner.journal.order_intent(
                {
                    "intent_id": intent.intent_id,
                    "mode": self.inner.mode,
                    "strategy": intent.strategy,
                    "symbol": intent.symbol,
                    "action": intent.action.value,
                    "shares": intent.shares,
                    "entry": intent.entry,
                    "stop": intent.stop,
                    "target": intent.target,
                    "risk_dollars": intent.risk_dollars,
                    "accepted": False,
                    "rejected_reasons": decision.rejected_reasons,
                    "via": "approval-router",
                }
            )
            self.inner.journal.rejected(
                {"intent_id": intent.intent_id, "symbol": intent.symbol,
                 "reasons": decision.rejected_reasons}
            )
            log.warning("approval_router.rejected_pre_prompt",
                        symbol=intent.symbol, reasons=decision.rejected_reasons)
            return None

        venue = self.card_venues[self.inner.route(intent)]
        thesis, intel_ref = "", ""
        if self.thesis_fn is not None:
            try:
                thesis, intel_ref = self.thesis_fn(intent, venue)  # type: ignore[operator]
            except Exception as e:  # narrator failure must not break the loop
                log.warning("approval_router.thesis_fn_failed",
                            symbol=intent.symbol, error=str(e))
        thesis = with_risk_clause(gap_clause(decision), thesis)
        prompt = self.store.publish(
            intent,
            mode=self.inner.mode,
            broker=venue,
            ttl_seconds=self.ttl_seconds,
            thesis=thesis,
            intel_ref=intel_ref,
        )
        self.inner._ledger_event("INTENT_SENT", {
            "prompt_id": prompt.intent_id, "broker": prompt.broker, "mode": prompt.mode,
            "fingerprint": prompt.fingerprint, "canonical": prompt.canonical,
            "ttl_seconds": self.ttl_seconds, "expires_at": prompt.expires_at.isoformat(),
            "thesis": prompt.thesis, "intel_ref": prompt.intel_ref,
        }, intent=intent)
        verdict = self.store.wait(prompt.intent_id)
        self._record_verdict(intent, prompt, verdict)
        if verdict != "ACCEPT":
            self.inner.journal.rejected(
                {"intent_id": intent.intent_id, "symbol": intent.symbol,
                 "reasons": [f"card:{verdict.lower()}"]}
            )
            log.info("approval_router.not_accepted",
                     symbol=intent.symbol, verdict=verdict, intent_id=prompt.intent_id)
            return None

        # Re-runs gates cheaply; guards against races (heat changed while user
        # was thinking, kill-switch tripped, etc.). If it now fails, the
        # underlying router journals the rejection.
        return self.inner.submit(
            intent,
            equity=equity,
            existing_risk=existing_risk,
            open_positions=open_positions,
            current_open_notional=current_open_notional,
        )

    def _record_verdict(self, intent: OrderIntent, prompt: Prompt, verdict: str) -> None:
        """APPROVED / REJECTED / EXPIRED, then SIGNED carrying the signature and signing key.

        The signature goes into the ledger row itself, so an approval can be re-verified from the
        ledger alone, without the WebHUD or ``approval.db``.
        """
        ledger = self.inner.ledger
        if ledger is None:
            return
        audit = getattr(self.store, "audit_record", None)
        rec = audit(prompt.intent_id) if callable(audit) else None
        rec = rec or {}
        if rec.get("first_displayed_at"):
            # Written before the verdict row so the chain reads in the order it happened. The time is the
            # shim's own record of the first fetch. It is evidence the prompt was SERVED to a registered card
            # that named itself, not proof the card drew it on screen; the signature is the proof of that.
            self.inner._ledger_event("INTENT_DISPLAYED", {
                "prompt_id": prompt.intent_id, "fingerprint": prompt.fingerprint,
                "card_id": rec.get("displayed_by"), "displayed_at": rec["first_displayed_at"],
                "evidence": "served to a registered card that named itself (X-Card-Id)",
            }, intent=intent)
        event = {"ACCEPT": "APPROVED", "DECLINE": "REJECTED"}.get(verdict, "EXPIRED")
        self.inner._ledger_event(event, {
            "verdict": verdict, "prompt_id": prompt.intent_id,
            "signer_card_id": rec.get("signer_card_id"), "fingerprint": prompt.fingerprint,
        }, intent=intent)
        if rec.get("signature"):
            ledger.append("SIGNED", {
                "prompt_id": prompt.intent_id, "canonical": prompt.canonical,
                "fingerprint": prompt.fingerprint, "verdict": verdict,
                "signature_alg": rec.get("signature_alg"), "pubkey_pem": rec.get("pubkey_pem"),
            }, intent_id=intent.intent_id, signature=str(rec["signature"]),
                signing_key_id=str(rec.get("signer_card_id") or ""),
                strategy_id=intent.strategy,
                risk_check_version=self.inner.risk_check_version())


def verify_audit_record(record: Mapping[str, object]) -> tuple[bool, str]:
    """Re-verify an approval offline from an ``audit_record`` (or a SIGNED ledger row's payload).

    Never reports missing evidence as a pass: no signature, no key or no canonical bytes is a
    failure with the reason named.
    """
    canonical, sig, pem = record.get("canonical"), record.get("signature"), record.get("pubkey_pem")
    if record.get("verdict") == "EXPIRED":
        return False, "nothing signed it (verdict=EXPIRED)"
    if not sig:
        return False, "no signature recorded (the approval predates signature storage, or was never signed)"
    if not pem:
        return False, "signing card's public key not on record"
    if not canonical:
        return False, "canonical bytes not on record"
    alg = record.get("signature_alg") or "ed25519"
    if alg != "ed25519":
        return False, f"unsupported signature algorithm {alg!r}"
    try:
        key = load_pem_public_key(str(pem).encode("utf-8"))
        if not isinstance(key, Ed25519PublicKey):
            return False, "signing key is not Ed25519"
        key.verify(b64decode(str(sig)), str(canonical).encode("utf-8"))
    except InvalidSignature:
        return False, "signature does not verify over the canonical bytes"
    except (ValueError, TypeError) as e:
        return False, f"evidence does not parse: {e}"
    return True, "ok"


# --------------------------------------------------------------------------- #
# convenience wiring for paper/live scripts                                   #
# --------------------------------------------------------------------------- #

@dataclass
class CardWiring:
    """The pieces the paper scripts need to hold onto when --require-card is on."""

    router: ApprovalRouter
    store: InMemoryApprovalStore
    registry: CardRegistry
    webhud_thread: threading.Thread | None
    webhud_url: str
    auth_token: str | None = None

    @property
    def desk_url(self) -> str:
        """The QuantPort.io desk panel, served by this WebHUD (``GET /desk``)."""
        return self.webhud_url + "/desk"

    # Names from before 2026-12-10, when the approval shim was renamed WebHUD.
    @property
    def shim_url(self) -> str:
        return self.webhud_url

    @property
    def shim_thread(self) -> threading.Thread | None:
        return self.webhud_thread


def wire_card_approval(
    inner: Router,
    *,
    webhud_host: str = "127.0.0.1",
    webhud_port: int = 8787,
    ttl_seconds: float = 90.0,
    start_webhud: bool = True,
    thesis_fn: object | None = None,
    auth_token: str | None = "auto",
    db_path: "Path | None" = None,
    desk_page: "Path | None" = None,
    state_dir: "Path | None" = None,
    session_id: str | None = None,
    account_currency: str = "USD",
    books: "list[BookRef] | None" = None,
    shim_host: str | None = None,     # old names (before 2026-12-10) of webhud_host,
    shim_port: int | None = None,     # webhud_port and start_webhud; a value given here wins
    start_shim: bool | None = None,
) -> CardWiring:
    """Build the card-approval layer around ``inner`` and (optionally) spin the WebHUD.

    When ``start_webhud`` is True, an HTTP server (from
    :mod:`.approval_server`) is launched in a daemon thread so callers get
    the wire surface for free. Pass ``start_webhud=False`` for tests or when
    the store is being exposed some other way.

    ``auth_token``:
      * ``"auto"`` (default) — a fresh token is minted; callers should surface
        it so the card / simulator can be paired with it.
      * ``None`` — the WebHUD runs open. Only safe on strict loopback.
      * any string — that literal token is used as-is.

    ``db_path`` — when set, the store and registry are SQLite-backed and
    prompts + pubkeys survive a restart. When ``None`` (default), the
    in-memory implementations are used — fine for tests and for a paper
    loop that treats every session as fresh.

    ``state_dir`` / ``session_id`` tell the WebHUD which journals and which book it reports on, so the
    desk panel's live strip, basket tab and atlas readings describe this session. Without them those
    routes answer with what they cannot source rather than guessing a book.
    **One port, several brokers.** Every loop points ``db_path`` at the same
    ``state/approval.db``, so the store is already shared: one card approves the QT, Kraken and IB
    books alike. What collided was the HTTP surface — all three loops default to port 8787 and each
    minted its own token. Pass ``start_webhud=False`` (the loops expose it as ``--card-attach``) to
    wrap the router without binding a port, and run one WebHUD yourself
    (``scripts/webhud.py --db state/approval.db --book ...``). ``books`` declares which books
    a WebHUD reports on for ``/v1/books``; it is ignored when ``start_webhud`` is False, because the
    process that owns the port owns that declaration.
    """
    registry: CardRegistry | SqliteCardRegistry
    store: InMemoryApprovalStore | SqliteApprovalStore
    if db_path is not None:
        # Local import so the sqlite module isn't loaded when not asked for.
        from .approval_sqlite import SqliteApprovalStore, SqliteCardRegistry
        registry = SqliteCardRegistry(db_path)
        store = SqliteApprovalStore(registry, db_path)
    else:
        registry = CardRegistry()
        store = InMemoryApprovalStore(registry)
    router = ApprovalRouter(inner, store=store, ttl_seconds=ttl_seconds, thesis_fn=thesis_fn)

    resolved_token: str | None
    if auth_token == "auto":
        from .approval_server import mint_auth_token
        resolved_token = mint_auth_token()
    else:
        resolved_token = auth_token

    if shim_host is not None:
        webhud_host = shim_host
    if shim_port is not None:
        webhud_port = shim_port
    if start_shim is not None:
        start_webhud = start_shim
    webhud_thread: threading.Thread | None = None
    if start_webhud:
        # Local import so ``execution.approval`` stays importable in contexts
        # (mypy runs, docs) where the HTTP layer isn't needed.
        from .approval_server import start_webhud_thread
        webhud_thread = start_webhud_thread(
            store, registry, webhud_host, webhud_port, auth_token=resolved_token,
            desk_page=desk_page, state_dir=state_dir, session_id=session_id,
            session_started_at=datetime.now(UTC) if session_id else None,
            account_currency=account_currency, books=books,
            journal=inner.journal, router=inner,
        )

    return CardWiring(
        router=router,
        store=store,
        registry=registry,
        webhud_thread=webhud_thread,
        webhud_url=f"http://{webhud_host}:{webhud_port}",
        auth_token=resolved_token,
    )
