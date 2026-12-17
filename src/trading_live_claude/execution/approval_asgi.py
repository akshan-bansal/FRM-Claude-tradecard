"""FastAPI app for the TradeCard WebHUD.

Same wire surface as the previous stdlib handler, same OpenAPI 3.1 shape,
plus native async plumbing for the SSE/WebSocket push path that a later
commit will add. Pydantic models carry the sharp-edge descriptions (byte
format of ``canonical``, base64-of-raw-64 encoding of ``signature``, etc.)
so the auto-generated ``/openapi.json`` is the single source of truth.

Route surface (same as before this port):
  Public bootstrap (unversioned):
    GET  /healthz
    GET  /openapi.json
  Versioned (auth-required when ``auth_token`` is set):
    POST   /v1/card/register
    DELETE /v1/card/{card_id}
    POST   /v1/intents
    GET    /v1/intents/pending  (card: send X-Card-Id; the first fetch by a registered card is INTENT_DISPLAYED)
    GET    /v1/intents/{intent_id}
    POST   /v1/intents/{intent_id}/response
    GET    /v1/intel/{ref}
    GET    /v1/passbook
    GET    /v1/stats            (desk: live session strip; equity, approval rate, gate rejections)
    GET    /v1/conviction-matrix (desk: conviction heatmap)
    GET    /v1/books            (desk: per-book readings, never summed)
    GET    /v1/basket           (desk: card-signed baskets and pending proposals)
    POST   /v1/basket/analyze   (desk: run the engines over typed symbols)
    POST   /v1/basket/propose   (desk: queue a basket for the card; approves nothing)
    GET    /v1/ib/access        (desk: which IB ports answer right now)
    GET    /v1/meters/snapshot  (desk: atlas readings from the journals)
    GET    /v1/atlas/bindings   (desk: each meter's chart kind and BI function)
    GET    /v1/atlas/meters/{meter_id} (desk: one meter's journal series and BI figures)
    GET    /v1/atlas/query      (desk: a plain-words chart request; 422 with candidates when unread)
    GET    /v1/desk/page        (desk: the built QuantPort.io page)
    GET    /v1/device           (HUD: this host's CPU, memory, storage, temperature, links; read scope)
    GET    /v1/hud/page         (HUD: the Port.os page; read scope)
    GET    /v1/bridge/prompts   (Port.os bridge: the queue as the card shows it; bridge scope)
  Scrape target (unversioned by Prometheus convention; read scope):
    GET    /metrics
  Public shells (unversioned, carry no data):
    GET    /desk
    GET    /hud

Three scopes when ``auth_token`` is set. The full token opens every route. The optional
``metrics_token`` opens only the read scope (/metrics, /v1/device, /v1/hud/page): what Prometheus and
a wall-mounted HUD hold, so neither carries a token that can register a card or answer a prompt.
The optional ``bridge_token`` opens only /v1/bridge/prompts: what the Port.os device agent holds to show
the queue beside the card (contracts/portos_bridge.v1.json). Neither narrow token opens the other's routes.

Legacy (unversioned) callers of the /v1 routes still resolve during the
deprecation window; a middleware rewrites the scope path and logs a
warning per hit. Delete the middleware when the window closes.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from ..brokers.models import OrderAction
from ..intel.vs_engine import DEFAULT_WRITEUP_DIR
from ..logging_setup import get_logger
from .portos_bridge import PromptViews, prompt_views
from .router import OrderIntent

log = get_logger(__name__)

# 1.1.0 (2026-12-04): GET /v1/intents/pending takes optional `since` and `limit` and answers with
# `cursor` and `more` beside `prompts`. Additive: a 1.0 client sends neither and is served as before.
# 1.2.0 (2026-12-09): GET /v1/bridge/prompts, the read-only queue view for the Port.os agent, behind its own
# bridge token (contracts/portos_bridge.v1.json). Additive: no existing route or body changes.
# 1.3.0 (2026-12-09): GET /v1/atlas/bindings, /v1/atlas/meters/{meter_id} and /v1/atlas/query, the ATLAS
# tab's per-meter charts and BI and its plain-words chart query. Additive and read-only.
SPEC_VERSION = "1.3.0"
# 1.1.0 also added an optional tenth canonical field, the limit of a marketable_limit entry.
DEFAULT_DESK_PAGE = Path(__file__).resolve().parents[3] / "pwa" / "desk.html"
DEFAULT_HUD_PAGE = Path(__file__).resolve().parents[3] / "OS-InvestmentIntelligenceDashboard" / "Port.os Desktop.html"

# Destination tags a prompt can carry. These are broker ``.venue`` values, NOT ``.name`` values
# (IBBroker.name is "interactive-brokers", IBWebBroker.name is "interactive-brokers-web").
# 2026-09-17: "paper", "ib_web" and "global" were missing, so every prompt from a PaperBroker-wrapped
# feed — i.e. every paper session, the only mode we run — failed RESPONSE validation on
# GET /v1/intents/pending with a 500, the card never saw the prompt, and it expired unapproved.
# "paper" is the honest value: in paper mode the destination really is the local simulator, and the
# card signs ``broker`` as part of the WYSIWYS canonical, so it must not imply a real venue.
# Note canonical_bytes() types broker as a plain str, so signing was never the constraint.
Broker = Literal["ib", "ib_web", "kraken", "questrade", "paper", "global"]

# Default asset class per venue, used when a caller does not say. IB carries equities AND
# derivatives, so its default is the honest "multi" rather than a guess — a loop that knows which
# sleeve it is running passes ``asset_class`` explicitly.
_VENUE_ASSET_CLASS = {"questrade": "equity", "kraken": "crypto", "ib": "multi", "ib_web": "multi",
                      "paper": "paper", "global": "multi"}


@dataclass(frozen=True)
class BookRef:
    """One book a WebHUD reports on: which venue, which journal session, in which currency.

    A single WebHUD can serve several (one port, three brokers). Books are never summed: see
    ``/v1/books``.
    """

    venue: str
    session_id: str
    currency: str = "USD"
    asset_class: str = ""        # blank -> derived from the venue

    @property
    def resolved_asset_class(self) -> str:
        return self.asset_class or _VENUE_ASSET_CLASS.get(self.venue.lower(), "unknown")


Verdict = Literal["ACCEPT", "DECLINE", "EXPIRED"]
Mode = Literal["paper", "dry-run", "live", "autonomous"]
Decision = Literal["ACCEPT", "DECLINE"]

# --------------------------------------------------------------------------- #
# request / response models — carry the sharp-edge descriptions               #
# --------------------------------------------------------------------------- #

class ErrorBody(BaseModel):
    error: str


class HealthzBody(BaseModel):
    ok: bool
    pending: int = Field(ge=0, description="Count of unresolved prompts.")


class CardRegisterBody(BaseModel):
    card_id: str = Field(description="Stable identifier the card presents on every "
                                     "request. Registering the same id again "
                                     "replaces the prior pubkey.")
    pubkey_pem: str = Field(description="Ed25519 SubjectPublicKeyInfo PEM. Anything "
                                        "else (RSA, raw, DER) is rejected.")


class CardRegisterResult(BaseModel):
    card_id: str


class CardRevokeResult(BaseModel):
    card_id: str
    revoked: bool = Field(description="True if the card was registered before this call.")


class OrderIntentBody(BaseModel):
    """Body of POST /v1/intents — the trading engine publishes an intent."""
    model_config = ConfigDict(extra="ignore")

    symbol: str
    action: Literal["Buy", "Sell", "BTC", "SShort"]
    shares: float = Field(gt=0)
    entry: float
    stop: float
    target: float | None = None
    strategy: str
    risk_dollars: float
    account_number: str
    symbolId: int | None = None
    broker: Broker
    mode: Mode = "paper"
    ttl_seconds: float = Field(
        default=90.0,
        description="Prompt lifetime; the server auto-EXPIREs it after this "
                    "window without a signed response.",
    )
    thesis: str = Field(default="", max_length=140,
                        description="Optional VS-engine narration; rendered on the card.")
    intel_ref: str = Field(default="", description="Optional writeup key; "
                                                    "GET /v1/intel/{ref} returns the full text.")


class PromptOut(BaseModel):
    """Mirrors :class:`~.approval.Prompt.to_dict()`."""
    intent_id: str = Field(description="Opaque; do not parse. The mint format "
                                        "is an implementation detail.")
    issued_at: datetime
    expires_at: datetime
    broker: Broker
    symbol: str
    action: str
    shares: float
    entry: float
    stop: float
    target: float | None = None
    notional_usd: float
    risk_dollars: float
    strategy: str
    account: str
    mode: Mode
    thesis: str
    intel_ref: str
    nonce: str = Field(description="Server-minted per prompt. Included in the "
                                    "canonical bytes so signatures are single-use.")
    canonical: str = Field(
        description=(
            "Exact string the card must sign. Wire format is "
            "`broker|action|symbol|shares|entry|notional|account|intent_id|nonce`. "
            "Sign these bytes as UTF-8; do NOT re-serialize the Prompt JSON, "
            "and do NOT alter any field before signing. This byte-level "
            "contract is not enforceable by OpenAPI — a codegen client MUST "
            "treat `canonical` as opaque and pass it straight into the signer."
        ),
    )
    fingerprint: str = Field(
        description=("Truncated SHA-256 of `canonical`, as `7F3A...91C2`. A HUMAN comparison value: show it beside the intent so a viewer can check the dashboard, the device screen and the audit ledger all refer to the same bytes. Verification always uses the full signature over the full `canonical` string — never this abbreviation. Derive it from THIS record; recomputing it from the other fields defeats the purpose."),
    )


class PromptsList(BaseModel):
    prompts: list[PromptOut]
    cursor: str | None = Field(default=None, description=(
        "Send back as `since` on the next poll to receive only prompts published after this one. "
        "Opaque; a cursor from a restarted or recreated store is answered with the whole queue."))
    more: bool = Field(default=False, description=(
        "`limit` held prompts back: poll again at once with the new cursor."))


class ResponseBody(BaseModel):
    decision: Decision
    card_id: str
    signature: str = Field(description=(
        "base64 of the RAW 64-byte Ed25519 signature — no PEM wrapper, no DER, "
        "no hex. The bytes signed are the Prompt's `canonical` field encoded "
        "as UTF-8."
    ))


class RespondResult(BaseModel):
    accepted: bool = Field(description="True iff the signature verified AND "
                                        "the intent was still live AND not "
                                        "previously consumed.")
    intent_id: str


class PassbookEntryOut(BaseModel):
    intent_id: str
    resolved_at: datetime
    verdict: Verdict
    broker: Broker
    symbol: str
    action: str
    shares: float
    notional_usd: float
    strategy: str
    thesis: str
    intel_ref: str
    card_id: str | None = Field(default=None,
                                 description="Signer for ACCEPT / DECLINE; "
                                             "null for EXPIRED.")
    fingerprint: str = Field(default="", description=("Truncated SHA-256 of `canonical`, as `7F3A...91C2`. A HUMAN comparison value: show it beside the intent so a viewer can check the dashboard, the device screen and the audit ledger all refer to the same bytes. Verification always uses the full signature over the full `canonical` string — never this abbreviation. Derive it from THIS record; recomputing it from the other fields defeats the purpose."))


class PassbookPage(BaseModel):
    entries: list[PassbookEntryOut]
    limit: int
    offset: int


class StatsBody(BaseModel):
    """Real-time operational intelligence for the BI dashboard."""
    session_id: str | None = Field(
        default=None,
        description="Trader session identifier. Null when the WebHUD has no session context — see "
                    "`placeholders`.")
    starting_equity: float | None = Field(
        default=None,
        description="Session opening capital, from the journal's peak for this session. Null when "
                    "the WebHUD cannot identify the session or it has not marked yet.")
    session_equity: float | None = Field(
        default=None,
        description="Equity at the session's latest journalled mark, read from "
                    "state/paper_equity.csv — never recomputed here. Null when unread.")
    peak_equity: float | None = Field(default=None, description="Journalled peak for this session.")
    max_drawdown_pct: float | None = Field(
        default=None,
        description="Drawdown at that mark, as the journal recorded it. Null when unread; a client "
                    "must render null as unknown and never as a flat book.")
    prompt_scope: str = Field(default="", description="What the prompt counts cover: this session, or the whole store.")
    acceptance_rate: float = Field(ge=0, le=1, description="Fraction of intents approved")
    intents_total: int = Field(ge=0, description="Total intents submitted")
    intents_approved: int = Field(ge=0, description="Intents accepted by card")
    intents_declined: int = Field(ge=0, description="Intents declined by card")
    intents_expired: int = Field(default=0, ge=0, description="Prompts that expired unanswered")
    intents_pending: int = Field(default=0, ge=0, description="Prompts awaiting a verdict right now")
    avg_ttl_response: float | None = Field(
        default=None, ge=0,
        description="Median seconds between a prompt being issued and the card answering it, "
                    "over decided prompts only (EXPIRED excluded — its resolved_at is when the "
                    "sweep noticed it). Null when nothing has been decided yet; a client must "
                    "render null as unknown and never as a fast response.")
    gate_rejections: int = Field(ge=0, description="Orders rejected by risk gates (pre-prompt)")
    gate_scope: str = Field(default="", description="What the gate-rejection count covers.")
    last_gate_reason: str = Field(default="", description="Most recent gate rejection reason")
    overlay_scalar: float | None = Field(
        default=None, ge=0, le=1,
        description="Current risk overlay scalar (0-1). NULL when the WebHUD has no live overlay "
                    "feed — it is never a stand-in value, so a client must render null as unknown "
                    "rather than as low risk.")
    overlay_risk_zone: str | None = Field(default=None, description="Asset class risk zone, or null.")
    placeholders: list[str] = Field(
        default_factory=list,
        description="Fields this response could not populate from a live source. Anything named "
                    "here is null by design, not missing by accident.")


class ConvictionMatrixBody(BaseModel):
    """Walk-forward scores per (symbol, strategy) pair — a deliberately sparse grid."""
    symbols: list[str] = Field(description="Walk-forward validated symbols, best score first")
    strategies: list[str] = Field(description="The strategies those symbols were validated on")
    matrix: list[list[float | None]] = Field(
        description="2D array: [symbol_idx][strategy_idx] = out-of-sample score for that pair, or "
                    "NULL where the pair was never validated. Null means no evidence, NOT zero "
                    "conviction, and the values are an unbounded ratio — do not render them as a "
                    "0-1 scale.")
    available: bool = Field(default=True, description="False when no validated pair exists to report.")
    source: str = Field(default="", description="Where the numbers come from.")
    metric: str = Field(default="", description="What the numbers are, including their range.")
    note: str = Field(default="", description="How to read the nulls.")
    tiers: dict[str, str] = Field(default_factory=dict,
                                   description="Per-symbol walk-forward tier (robust / watch).")
    updated_at: datetime = Field(description="Timestamp of last update")


class BasketAsk(BaseModel):
    """A venue and the symbols a human typed for it."""
    model_config = ConfigDict(extra="forbid")
    venue: Literal["kraken", "ib"]
    symbols: list[str] = Field(min_length=1, max_length=60)


# --------------------------------------------------------------------------- #
# app factory                                                                 #
# --------------------------------------------------------------------------- #

def _card_ledger(state_dir: Path | None, event: str, payload: dict[str, str]) -> None:
    """A card pairing or revocation, on the shared ``control`` stream (the shim has no session of its own).

    Skipped, with a log line, when the shim was started without a ``state_dir``: the pairing still happens,
    so a missing row means "no ledger configured", not "nothing happened". Never fails the request."""
    if state_dir is None:
        log.info("approval.card_event_not_ledgered", ledger_event=event, card_id=payload.get("card_id"))
        return
    try:
        from ..audit.ledger import Ledger
        from ..audit.paths import ledger_dir_for
        Ledger(ledger_dir_for(Path(state_dir)), stream="control", shared=True).append(event, payload)
    except Exception as e:                       # the audit path must not undo a pairing
        log.warning("approval.card_ledger_failed", ledger_event=event, error=str(e))


def create_app(
    store: Any,                  # InMemoryApprovalStore | SqliteApprovalStore
    registry: Any,               # CardRegistry | SqliteCardRegistry
    *,
    writeup_dir: Path = DEFAULT_WRITEUP_DIR,
    auth_token: str | None = None,
    desk_page: Path | None = None,    # built desk panel; None -> DEFAULT_DESK_PAGE
    state_dir: Path | None = None,    # journals the desk routes read
    session_id: str | None = None,    # the book this WebHUD is attached to
    session_started_at: datetime | None = None,   # scopes the live strip's prompt counts
    account_currency: str = "USD",
    books: list[BookRef] | None = None,   # every book this WebHUD reports on (one port, N brokers)
    journal: Any = None,                # Optional OrderJournal for metrics
    router: Any = None,                 # Optional Router for metrics
    metrics_token: str | None = None,   # read scope only: /metrics, /v1/device, /v1/hud/page
    hud_page: Path | None = None,       # Port.os page; None -> DEFAULT_HUD_PAGE
    bridge_token: str | None = None,    # bridge scope only: /v1/bridge/prompts
    app_store=None,                     # WebAppStore: prefs, layouts, onboarding (no trading fact)
    web_app_dir: Path | None = None,    # built web app; None -> webhud/dist or TRADECARD_WEB_APP
) -> FastAPI:
    """Build the FastAPI app. Store + registry are injected so tests (and
    the ``wire_card_approval`` helper) can swap in the SQLite variants."""

    import time as _time

    from ..monitor.device import DeviceReader
    started_at = _time.time()
    device_reader = DeviceReader(storage_path=Path(state_dir) if state_dir is not None else Path("/"))

    app = FastAPI(
        title="TradeCard WebHUD",
        version=SPEC_VERSION,
        description=(
            "REST wire between the trading engine's ApprovalRouter and a "
            "physical (or simulated) Ed25519 approval card. The card signs "
            "the Prompt.canonical bytes; the WebHUD verifies against a pubkey "
            "registered under card_id. See NEXT_SESSION.md §11 for sequencing."
        ),
        openapi_url=None,        # served by our custom handler for ETag caching
        docs_url=None,
        redoc_url=None,
    )

    # ------------------------------------------------------------------ #
    # auth                                                               #
    # ------------------------------------------------------------------ #

    _PUBLIC_PATHS = {"/healthz", "/openapi.json", "/desk", "/hud", "/v1/app/whoami"}
    _UNVERSIONED_PATHS = {"/metrics"}     # not public (read scope), but never rewritten to /v1
    # The web app's pages (contracts/webhud_routes.v1.json) and its hashed assets: static, public, never
    # rewritten. They carry no journal data; every figure they show comes from a /v1 route behind auth.
    from .webhud_app import app_paths as _app_paths
    _APP_PATHS = _app_paths()
    _APP_ASSETS = "/assets/"
    _VERSIONED_PREFIX = "/v1"

    def require_auth(
        authorization: Annotated[str | None, Header()] = None,
        request: Request = None,       # type: ignore[assignment]
    ) -> None:
        if auth_token is None:
            return
        if request is not None and request.url.path in _PUBLIC_PATHS:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "auth required")
        presented = authorization[len("Bearer "):].strip()
        if not hmac.compare_digest(presented, auth_token):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "auth required")

    Auth = Depends(require_auth)

    def require_read(authorization: Annotated[str | None, Header()] = None) -> None:
        """Read scope: the full token, or the metrics token. Never the other way round."""
        if auth_token is None:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "auth required")
        presented = authorization[len("Bearer "):].strip()
        full = hmac.compare_digest(presented, auth_token)
        read = metrics_token is not None and hmac.compare_digest(presented, metrics_token)
        if not (full or read):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "auth required")

    ReadAuth = Depends(require_read)

    def require_bridge(authorization: Annotated[str | None, Header()] = None) -> None:
        """Bridge scope: the full token, or the bridge token. The bridge token opens nothing else."""
        if auth_token is None:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "auth required")
        presented = authorization[len("Bearer "):].strip()
        full = hmac.compare_digest(presented, auth_token)
        bridge = bridge_token is not None and hmac.compare_digest(presented, bridge_token)
        if not (full or bridge):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "auth required")

    BridgeAuth = Depends(require_bridge)

    def _note_displayed(prompts: list[Any], card_id: str | None) -> None:
        """Record the first fetch of each prompt by a registered card that named itself.

        The desk panel and the card share this route and one token, so a bare fetch proves nothing
        about the card. A card says who it is with ``X-Card-Id``; only a registered, unrevoked id
        counts. The header is a claim by whoever holds the token, so this is evidence the prompt was
        served to a card, not that the card drew it: the Ed25519 signature remains the proof.
        """
        if not card_id or not prompts or card_id not in registry.card_ids():
            return
        try:
            n = store.mark_displayed([p.intent_id for p in prompts], card_id)
        except Exception as e:                    # recording a fetch must never fail the fetch
            log.warning("approval.mark_displayed_failed", card_id=card_id, error=str(e))
            return
        if n:
            log.info("approval.displayed", card_id=card_id, prompts=n)

    # ------------------------------------------------------------------ #
    # legacy-path rewrite (deprecation window)                           #
    # ------------------------------------------------------------------ #

    @app.middleware("http")
    async def normalize_legacy_paths(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if path in _PUBLIC_PATHS or path in _UNVERSIONED_PATHS or path in _APP_PATHS \
                or path.startswith(_APP_ASSETS):
            return await call_next(request)
        if path.startswith(_VERSIONED_PREFIX + "/") or path == _VERSIONED_PREFIX:
            return await call_next(request)
        # Legacy — rewrite scope path, log deprecation.
        sys.stderr.write(
            f"[webhud] DEPRECATED path {path} — clients should use "
            f"{_VERSIONED_PREFIX}{path} (SPEC_VERSION {SPEC_VERSION}); "
            "legacy paths will be removed in a future release.\n"
        )
        request.scope["path"] = _VERSIONED_PREFIX + path
        request.scope["raw_path"] = (_VERSIONED_PREFIX + path).encode("ascii")
        return await call_next(request)

    # ------------------------------------------------------------------ #
    # bootstrap surfaces (unversioned)                                   #
    # ------------------------------------------------------------------ #

    @app.get("/healthz", response_model=HealthzBody, tags=["health"])
    def healthz() -> Any:
        return {"ok": True, "pending": len(store.pending())}

    # ETag-cached spec. Auto-generated by FastAPI from the pydantic models.
    _spec_cache: dict[str, object] = {}

    @app.get("/openapi.json", include_in_schema=False)
    def openapi_spec(request: Request) -> Any:
        if not _spec_cache:
            spec = app.openapi()
            body = json.dumps(spec, separators=(",", ":")).encode("utf-8")
            etag = '"' + hashlib.sha256(body).hexdigest()[:16] + '"'
            _spec_cache["body"] = body
            _spec_cache["etag"] = etag
        etag = str(_spec_cache["etag"])
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers={"ETag": etag})
        accept = request.headers.get("accept", "")
        media = ("application/vnd.oai.openapi+json;version=3.1"
                 if "vnd.oai.openapi" in accept else "application/json")
        return Response(
            content=_spec_cache["body"],
            media_type=media,
            headers={"ETag": etag,
                     "Cache-Control": "public, max-age=300"},
        )

    # ------------------------------------------------------------------ #
    # cards                                                              #
    # ------------------------------------------------------------------ #

    @app.post("/v1/card/register", status_code=201,
              response_model=CardRegisterResult,
              responses={400: {"model": ErrorBody}, 401: {"model": ErrorBody}},
              dependencies=[Auth], tags=["cards"])
    def register_card(body: CardRegisterBody) -> Any:
        try:
            registry.register(body.card_id, body.pubkey_pem.encode("utf-8"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        _card_ledger(state_dir, "CARD_REGISTERED", {
            "card_id": body.card_id,
            "pubkey_sha256": hashlib.sha256(body.pubkey_pem.encode("utf-8")).hexdigest()})
        return CardRegisterResult(card_id=body.card_id)

    @app.delete("/v1/card/{card_id}", response_model=CardRevokeResult,
                responses={404: {"model": CardRevokeResult},
                           401: {"model": ErrorBody}},
                dependencies=[Auth], tags=["cards"])
    def revoke_card(card_id: str) -> Any:
        if not card_id:
            raise HTTPException(400, "missing card_id")
        revoked = registry.revoke(card_id)
        if revoked:
            _card_ledger(state_dir, "CARD_REVOKED", {"card_id": card_id})
        return JSONResponse(
            status_code=200 if revoked else 404,
            content={"card_id": card_id, "revoked": revoked},
        )

    # ------------------------------------------------------------------ #
    # intents                                                            #
    # ------------------------------------------------------------------ #

    @app.post("/v1/intents", status_code=201, response_model=PromptOut,
              responses={400: {"model": ErrorBody}, 401: {"model": ErrorBody}},
              dependencies=[Auth], tags=["intents"])
    def publish_intent(body: OrderIntentBody) -> Any:
        try:
            intent = OrderIntent(
                symbol=body.symbol,
                action=OrderAction(body.action),
                shares=body.shares,
                entry=body.entry,
                stop=body.stop,
                target=body.target,
                strategy=body.strategy,
                risk_dollars=body.risk_dollars,
                account_number=body.account_number,
                symbolId=body.symbolId,
            )
            prompt = store.publish(
                intent, mode=body.mode, broker=body.broker,
                ttl_seconds=body.ttl_seconds,
                thesis=body.thesis, intel_ref=body.intel_ref,
            )
            return prompt.to_dict()
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/v1/intents/pending", response_model=PromptsList,
             responses={401: {"model": ErrorBody}}, dependencies=[Auth],
             tags=["intents"])
    def list_pending(
        since: str | None = Query(default=None, max_length=64, description=(
            "The `cursor` from the previous poll: only prompts published since come back.")),
        limit: int | None = Query(default=None, ge=1, le=500, description=(
            "At most this many prompts, oldest first; `more` says whether others wait.")),
        x_card_id: Annotated[str | None, Header(
            description="A card names itself here when it polls. A fetch that names a registered card is "
                        "recorded as INTENT_DISPLAYED; the desk panel sends none, so it records nothing.",
        )] = None,
    ):
        paged = getattr(store, "pending_page", None)
        if paged is None:                 # a store without cursors: the whole queue, as in 1.0
            prompts = store.pending()
            _note_displayed(prompts, x_card_id)
            return {"prompts": [p.to_dict() for p in prompts]}
        page = paged(since=since, limit=limit)
        _note_displayed(page.prompts, x_card_id)
        return {"prompts": [p.to_dict() for p in page.prompts], "cursor": page.cursor,
                "more": page.more}

    @app.get("/v1/bridge/prompts", response_model=PromptViews,
             responses={401: {"model": ErrorBody}}, dependencies=[BridgeAuth],
             tags=["bridge"])
    def bridge_prompts(
        since: str | None = Query(default=None, max_length=64, description=(
            "The `cursor` from the previous poll: only prompts published since come back.")),
        limit: int | None = Query(default=None, ge=1, le=500, description=(
            "At most this many prompts, oldest first; `more` says whether others wait.")),
    ) -> PromptViews:
        """What the card is being asked to sign, cut from the signed bytes, for a screen beside the card.

        Read-only: no canonical string, no nonce, no thesis or risk figures (contracts/portos_bridge.v1.json).
        """
        paged = getattr(store, "pending_page", None)
        if paged is None:
            return prompt_views(store.pending())
        page = paged(since=since, limit=limit)
        return prompt_views(page.prompts, cursor=page.cursor, more=page.more)

    @app.get("/v1/intents/{intent_id}", response_model=PromptOut,
             responses={404: {"model": ErrorBody}, 401: {"model": ErrorBody}},
             dependencies=[Auth], tags=["intents"])
    def get_intent(intent_id: str, x_card_id: Annotated[str | None, Header()] = None) -> Any:
        for p in store.pending():
            if p.intent_id == intent_id:
                _note_displayed([p], x_card_id)
                return p.to_dict()
        raise HTTPException(404, "unknown or resolved intent")

    @app.post("/v1/intents/{intent_id}/response",
              response_model=RespondResult,
              responses={400: {"model": ErrorBody},
                         401: {"model": RespondResult}},
              dependencies=[Auth], tags=["intents"])
    def respond_intent(intent_id: str, body: ResponseBody) -> Any:
        try:
            signature = base64.b64decode(body.signature)
        except (ValueError, base64.binascii.Error) as e:   # type: ignore[attr-defined]
            raise HTTPException(400, f"bad signature encoding: {e}") from e
        ok = store.respond(intent_id, decision=body.decision,
                           card_id=body.card_id, signature=signature)
        return JSONResponse(
            status_code=200 if ok else 401,
            content={"accepted": ok, "intent_id": intent_id},
        )

    # ------------------------------------------------------------------ #
    # intel                                                              #
    # ------------------------------------------------------------------ #

    @app.get("/v1/intel/{ref}", dependencies=[Auth], tags=["intel"],
             responses={400: {"model": ErrorBody}, 404: {"model": ErrorBody},
                        401: {"model": ErrorBody}})
    def get_intel(ref: str) -> Any:
        if not ref or "/" in ref or "\\" in ref or ".." in ref:
            raise HTTPException(400, "bad intel_ref")
        path = writeup_dir / f"{ref}.json"
        try:
            resolved = path.resolve()
            resolved.relative_to(writeup_dir.resolve())
        except (OSError, ValueError) as e:
            raise HTTPException(400, "bad intel_ref") from e
        if not resolved.exists():
            raise HTTPException(404, "no writeup")
        try:
            return json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise HTTPException(500, f"unreadable writeup: {e}") from e

    # ------------------------------------------------------------------ #
    # operational intelligence (BI dashboard)                            #
    # ------------------------------------------------------------------ #

    @app.get("/v1/stats", response_model=StatsBody,
             responses={401: {"model": ErrorBody}},
             dependencies=[Auth], tags=["intelligence"])
    def get_stats() -> Any:
        """Live operational metrics for the BI dashboard.

        Returns equity, approval rate, gate rejections, overlay risk scalar,
        and average card response time. Data is computed from passbook state
        and (when available) the router's journal and allocator.
        """
        # session_stats scopes to the session and the page reads it. ApprovalMetrics serves a caller
        # holding a journal but no state directory.
        if journal is not None and state_dir is None:
            from .approval_metrics import ApprovalMetrics
            metrics = ApprovalMetrics(store, journal, router, state_dir=state_dir,
                                      session_id=session_id,
                                      account_currency=account_currency)
            return metrics.get_stats()
        from .desk_feed import session_stats
        return session_stats(store, state_dir, session_id, session_started_at)

    @app.get("/v1/conviction-matrix", response_model=ConvictionMatrixBody,
             responses={401: {"model": ErrorBody}},
             dependencies=[Auth], tags=["intelligence"])
    def get_conviction_matrix() -> Any:
        """Conviction heatmap: symbols × strategies.

        Returns the 2D conviction matrix for rendering as a heatmap on the
        BI dashboard. Conviction is computed by the allocator as the
        weighted average across all strategies for each symbol.
        """
        # Use ApprovalMetrics if available; otherwise return demo matrix
        if journal is not None:
            from .approval_metrics import ApprovalMetrics
            metrics = ApprovalMetrics(store, journal, router)
            return metrics.get_conviction_matrix()

        # No journal: the walk-forward registry is still readable, so serve that rather than a
        # hard-coded grid. This block used to return a 13x5 demo matrix including SPY and BTC/USD,
        # neither of which has ever been walk-forward validated.
        import tempfile as _tmp

        from .approval_metrics import ApprovalMetrics
        from .journal import OrderJournal as _J
        return ApprovalMetrics(store, _J(Path(_tmp.gettempdir()) / "frm-webhud-nojournal"),
                               router).get_conviction_matrix()


    # ------------------------------------------------------------------ #
    # passbook                                                           #
    # ------------------------------------------------------------------ #

    @app.get("/v1/passbook", response_model=PassbookPage,
             responses={400: {"model": ErrorBody}, 401: {"model": ErrorBody}},
             dependencies=[Auth], tags=["passbook"])
    def get_passbook(limit: int = 50, offset: int = 0) -> Any:
        entries = [e.to_dict() for e in store.passbook(limit=limit, offset=offset)]
        return {"entries": entries,
                "limit": min(max(limit, 0), 500),
                "offset": max(offset, 0)}

    # ------------------------------------------------------------------ #
    # QuantPort.io desk panel: live strip, baskets, IB probe, atlas      #
    # ------------------------------------------------------------------ #

    def _basket_files() -> tuple[Path, Path]:
        if state_dir is None:
            raise HTTPException(503, "this WebHUD has no state dir, so it cannot read or write baskets")
        return Path(state_dir) / "baskets.jsonl", Path(state_dir) / "basket_proposals.jsonl"

    @app.get("/v1/basket", dependencies=[Auth], tags=["desk"])
    def get_baskets() -> Any:
        from .basket import BasketBook, pending_proposals, registry_verifier
        bpath, ppath = _basket_files()
        book = BasketBook(bpath, registry_verifier(Path(state_dir) / "approval.db"))  # type: ignore[arg-type]
        venues = {}
        for v in ("kraken", "ib"):
            ap = book.approved(v)
            venues[v] = None if ap is None else {
                "symbols": sorted(ap.symbols), "issued_at": ap.issued_at, "signed_at": ap.signed_at,
                "card_id": ap.card_id, "analysis_hash": ap.analysis_hash}
        return {"venues": venues, "rejected_rows": book.rejected_rows,
                "proposals": [{k: p[k] for k in ("id", "venue", "symbols", "issued_at", "fingerprint",
                                                  "analysis_hash")} for p in pending_proposals(ppath)]}

    @app.post("/v1/basket/analyze", dependencies=[Auth], tags=["desk"])
    def post_basket_analyze(ask: BasketAsk) -> Any:
        from .desk_feed import analyse_basket
        _basket_files()
        return analyse_basket(ask.venue, ask.symbols, Path(state_dir))  # type: ignore[arg-type]

    @app.post("/v1/basket/propose", dependencies=[Auth], tags=["desk"])
    def post_basket_propose(ask: BasketAsk) -> Any:
        """Analyse, then queue the basket for the card. Nothing is approved by this call: the card
        must sign the fingerprint returned here (scripts/basket.py on the simulated card)."""
        from .basket import append_proposal, make_proposal
        from .desk_feed import analyse_basket
        _, ppath = _basket_files()
        rep = analyse_basket(ask.venue, ask.symbols, Path(state_dir))  # type: ignore[arg-type]
        refused = [r["symbol"] for r in rep["rows"] if r["policy_refusal"]]
        if refused:
            raise HTTPException(422, f"venue policy refuses: {', '.join(refused)}")
        prop = make_proposal(venue=ask.venue, symbols=ask.symbols, analysis=rep)
        append_proposal(prop, ppath)
        return {k: prop[k] for k in ("id", "venue", "symbols", "issued_at", "fingerprint", "analysis_hash")}

    @app.get("/v1/ib/access", dependencies=[Auth], tags=["desk"])
    def get_ib_access() -> Any:
        from .desk_feed import ib_access
        return ib_access()

    @app.get("/v1/meters/snapshot", include_in_schema=False, dependencies=[Auth])
    def meters_snapshot() -> Any:
        """Atlas readings from the journals, in the same schema an uploaded snapshot uses."""
        if state_dir is None:
            return JSONResponse({"schema_version": 1, "mode": "NO STATE DIR", "readings": {},
                                 "notes": ["This WebHUD was started without a state directory, so it "
                                           "has no journals to read readings from."]})
        from .desk_feed import meters_snapshot as _snapshot
        try:
            return JSONResponse(_snapshot(Path(state_dir), session_id=session_id,
                                          currency=account_currency if session_id else None))
        except Exception as exc:       # a contradictory journal is reported, not rounded off
            return JSONResponse({"schema_version": 1, "mode": "UNREADABLE", "readings": {},
                                 "notes": [f"{type(exc).__name__}: {exc}"]}, status_code=409)

    # Each meter's bound chart and BI function, and the plain-words chart query, over the same journals.
    # Read-only like the snapshot: they read state/ and approval.db (read-only URI) and write nothing.
    def _journals() -> Path | None:
        return Path(state_dir) if state_dir is not None else None

    @app.get("/v1/atlas/bindings", dependencies=[Auth], tags=["desk"])
    def atlas_bindings():
        from .desk_feed import meter_bindings
        cat_id, _, binds = meter_bindings()
        return {"catalog": cat_id, "bindings": [b.to_dict() for b in binds.values()]}

    @app.get("/v1/atlas/meters/{meter_id}", dependencies=[Auth], tags=["desk"])
    def atlas_meter(meter_id: str, since: str | None = None,
                    window_s: Annotated[float | None, Query(gt=0, le=366 * 86400)] = None):
        """One meter's chart series (every point carries its journal row) and its BI figures."""
        from ..atlas.meter_bi import JournalError
        from .desk_feed import meter_chart
        now = datetime.now(UTC)
        start = None
        if since is not None:
            try:
                start = datetime.fromisoformat(since.replace("Z", "+00:00"))
            except ValueError:
                raise HTTPException(422, "since is not an ISO time") from None
            start = start.replace(tzinfo=UTC) if start.tzinfo is None else start
            if start > now:
                raise HTTPException(422, "since is in the future")
        elif window_s is not None:
            start = now - timedelta(seconds=window_s)
        try:
            out = meter_chart(_journals(), meter_id, session_id=session_id, since=start, now=now)
        except JournalError as exc:
            return JSONResponse({"meter": meter_id, "status": "UNREADABLE", "reason": str(exc)}, status_code=409)
        if out is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"the atlas has no meter {meter_id!r}")
        return out

    @app.get("/v1/atlas/query", dependencies=[Auth], tags=["desk"])
    def atlas_query(q: Annotated[str, Query(min_length=1, max_length=300)]):
        """A plain-words chart request. Refused with candidates (422) rather than guessed."""
        from ..atlas.chart_query import QueryRefused
        from ..atlas.meter_bi import JournalError
        from .desk_feed import chart_query
        try:
            return chart_query(_journals(), q, session_id=session_id)
        except QueryRefused as exc:
            return JSONResponse(exc.to_dict(), status_code=422)
        except JournalError as exc:
            return JSONResponse({"refused": f"a journal could not be read: {exc}", "candidates": []},
                                status_code=409)

    # Serving the built panel from the WebHUD is what makes it live: its fetches become same-origin,
    # so no CORS hole is opened and the token never travels in a URL. The split is deliberate:
    #
    #   GET /desk            public, carries no data: a shell that asks for the token if needed
    #   GET /v1/desk/page    the built page, behind the same auth as every other /v1 route
    #
    # The page is journal-derived (equity, fills, P&L), so reaching the port must not be enough to
    # read it. The shell keeps the token in sessionStorage and writes the page into the document.

    # The shell's look follows the page it opens: QuantPort's carbon and cyan for the desk, Port.os's
    # steel greys (light, with its own dark variant) for the HUD. One interactive colour each.
    shell_themes = {
        "quantport": (
            ":root{color-scheme:dark;--bg:#111318;--surface:#1A202B;--field:#222B3A;--line:#2B3547;"
            "--ink:#F9FAFB;--ink-2:#B4BED0;--accent:#22D3EE;--on-accent:#111318;--err:#FF7A70;"
            "--display:'Sora','IBM Plex Sans',system-ui,sans-serif}"
        ),
        "portos": (
            ":root{color-scheme:light dark;--bg:#E9EBEE;--surface:#F6F7F8;--field:#FFFFFF;--line:#B3B8BF;"
            "--ink:#1E2227;--ink-2:#4A525C;--accent:#1F5FA8;--on-accent:#FFFFFF;--err:#C2362F;"
            "--display:'IBM Plex Sans',system-ui,sans-serif}"
            "@media (prefers-color-scheme:dark){:root{--bg:#111316;--surface:#1A1D21;--field:#22262B;"
            "--line:#2A2E34;--ink:#E3E6EA;--ink-2:#9AA2AD;--accent:#5B9BE6;--on-accent:#0B0D10;--err:#F0857E}}"
        ),
    }
    shell_css = (
        "[hidden]{display:none!important}*{box-sizing:border-box}"
        "body{margin:0;min-height:100vh;min-height:100dvh;display:grid;place-items:center;background:var(--bg);"
        "color:var(--ink);font:400 16px/1.5 'IBM Plex Sans',system-ui,-apple-system,sans-serif;"
        "padding:24px max(16px,env(safe-area-inset-right,0px)) 24px max(16px,env(safe-area-inset-left,0px))}"
        "main{width:min(400px,100%);display:grid;gap:12px}"
        ".card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:24px;display:grid;gap:16px}"
        ".mark{font:600 20px/1.2 var(--display);letter-spacing:-.02em}.mark span{color:var(--accent)}"
        ".mark em{font-style:normal;color:var(--ink-2)}"
        "h1{margin:0;font-size:16px;font-weight:600;line-height:1.25}"
        "#msg{margin:0;color:var(--ink-2);min-height:24px}#msg[data-kind=err]{color:var(--ink)}"
        "form{display:grid;gap:8px}label{font-size:14px;font-weight:500}"
        "input,textarea{font:inherit;color:var(--ink);background:var(--field);border:1px solid var(--line);"
        "border-radius:8px;min-height:44px;padding:8px 12px;width:100%}"
        "input[aria-invalid=true]{border-color:var(--err)}"
        "textarea{font:400 14px/1.5 'IBM Plex Mono',ui-monospace,Menlo,monospace;min-height:96px}"
        ".help{margin:0;font-size:14px;color:var(--ink-2)}.err{margin:0;font-size:14px;color:var(--err)}"
        "button{font:600 16px/1.2 'IBM Plex Sans',system-ui,sans-serif;min-height:44px;padding:0 16px;border-radius:10px;"
        "cursor:pointer;border:1px solid var(--accent);background:var(--accent);color:var(--on-accent)}"
        "button.quiet{background:transparent;color:var(--ink);border-color:var(--line)}"
        "form button{margin-top:8px}#acts{display:flex;gap:8px;flex-wrap:wrap}"
        ":focus-visible{outline:2px solid var(--accent);outline-offset:2px}"
        ".foot{margin:0;font-size:12px;color:var(--ink-2);text-align:center}"
    )
    # Scoped: document.write hands the document to the built page but keeps this Window, so a name
    # declared here would still be declared when the page's own script runs, and two `const $` in
    # one scope is a SyntaxError that kills the whole page. Copy follows the house rules: say what
    # happened and the next step, never blame the reader, and keep the raw status behind a button.
    shell_js = (
        "<script>(function(){\n"
        "const CFG=__CFG__;const KEY='tc.webhud.token';const PAGE=__PAGE__;const NEED=__NEED__;\n"
        "const $=(i)=>document.getElementById(i);\n"
        "let held=null,detail='';\n"
        "const getTok=()=>{try{return sessionStorage.getItem(KEY)||sessionStorage.getItem('tc.shim.token');}catch(e){return held;}};\n"
        "const setTok=(v)=>{held=v;try{v?sessionStorage.setItem(KEY,v):sessionStorage.removeItem(KEY);}catch(e){}};\n"
        "function say(text,kind){const m=$('msg');m.textContent=text;m.dataset.kind=kind||'';}\n"
        "function fieldError(text){$('te').textContent=text;$('te').hidden=!text;"
        "$('t').setAttribute('aria-invalid',text?'true':'false');}\n"
        "function trouble(text,info){detail=info;say(text,'err');$('acts').hidden=false;$('dt').hidden=true;"
        "$('copy').textContent='Copy error details';$('retry').focus();}\n"
        "async function load(busy){\n"
        "  $('acts').hidden=true;$('dt').hidden=true;\n"
        "  const tok=getTok();\n"
        "  const wait=setTimeout(()=>say(busy),150);\n"
        "  let r;\n"
        "  try{ r=await fetch(PAGE,{headers:tok?{Authorization:'Bearer '+tok}:{},cache:'no-store'}); }\n"
        "  catch(e){ clearTimeout(wait); trouble('The WebHUD is not answering. Check that the session is still"
        " running, then try again.','GET '+PAGE+' failed: '+e.message); return; }\n"
        "  clearTimeout(wait);\n"
        "  if(r.status===401){ setTok(null); $('f').hidden=false; $('t').value='';\n"
        "    say(tok?'The WebHUD did not accept that token. Paste the token the session printed at launch.':NEED);\n"
        "    $('t').focus(); return; }\n"
        "  if(!r.ok){ const body=(await r.text()).slice(0,600);\n"
        "    trouble(r.status===404?'This WebHUD has no page to serve yet. Build the page on the host, then try"
        " again.':'The WebHUD could not serve the page. Try again in a moment.',"
        "'GET '+PAGE+' returned '+r.status+'\\n'+body); return; }\n"
        "  const html=await r.text();\n"
        "  const pre='<scr'+'ipt>window.__WEBHUD__=window.__SHIM__='+JSON.stringify(CFG)+';</scr'+'ipt>';\n"
        "  document.open(); document.write(pre+html); document.close();\n"
        "}\n"
        "$('t').addEventListener('blur',()=>{ if(!$('f').hidden&&!$('t').value.trim()) fieldError('Paste the"
        " WebHUD token to unlock.'); });\n"
        "$('t').addEventListener('focus',()=>fieldError(''));\n"
        "$('t').addEventListener('input',()=>fieldError(''));\n"
        "$('f').addEventListener('submit',(e)=>{ e.preventDefault(); const v=$('t').value.trim();\n"
        "  if(!v){ $('t').focus(); fieldError('Paste the WebHUD token to unlock.'); return; }\n"
        "  setTok(v); $('f').hidden=true; say(''); load('Unlocking…'); });\n"
        "$('retry').addEventListener('click',()=>{ say(''); load('Connecting to the WebHUD…'); });\n"
        "$('copy').addEventListener('click',async()=>{\n"
        "  try{ await navigator.clipboard.writeText(detail); $('copy').textContent='Copied'; }\n"
        "  catch(e){ const d=$('dt'); d.hidden=false; d.value=detail; d.focus(); d.select(); } });\n"
        "load('Connecting to the WebHUD…');\n"
        "})();</script>"
    )

    def _shell(*, title: str, brand: str, heading: str, unlock: str, page_url: str, cfg: dict[str, object],
               need_token: str, help_text: str, foot: str, theme: str) -> Response:
        """A public page that carries no data: it fetches ``page_url`` with the token held in this
        tab's sessionStorage and writes the page into the document."""
        js = (shell_js.replace("__CFG__", json.dumps(cfg)).replace("__PAGE__", json.dumps(page_url))
              .replace("__NEED__", json.dumps(need_token)))
        shell = (
            "<!doctype html><html lang=en><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width,initial-scale=1,viewport-fit=cover'>"
            f"<title>{title}</title>"
            "<link rel=stylesheet href='https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&"
            "family=IBM+Plex+Sans:wght@400;500;600&family=Sora:wght@600&display=swap'>"
            f"<style>{shell_themes[theme]}{shell_css}</style>"
            f"<main><div class=card><div class=mark>{brand}</div><h1>{heading}</h1>"
            "<p id=msg role=status aria-live=polite></p>"
            "<form id=f hidden novalidate><label for=t>WebHUD token</label>"
            "<input id=t type=password autocomplete=off spellcheck=false aria-describedby='th te'>"
            f"<p id=th class=help>{help_text}</p><p id=te class=err hidden></p>"
            f"<button>{unlock}</button></form>"
            "<div id=acts hidden><button type=button id=retry>Try again</button>"
            "<button type=button id=copy class=quiet>Copy error details</button></div>"
            "<textarea id=dt readonly hidden aria-label='Error details'></textarea></div>"
            f"<p class=foot>{foot}</p></main>"
            f"{js}"
        )
        return Response(shell, media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store"})

    @app.get("/desk", include_in_schema=False)
    def desk_shell() -> Response:
        return _shell(title="QuantPort.io", brand="Quant<span>Port</span><em>.io</em>", heading="Desk panel",
                      unlock="Unlock desk", page_url="/v1/desk/page", theme="quantport",
                      cfg={"spec": SPEC_VERSION, "auth_required": auth_token is not None, "poll_seconds": 2},
                      need_token="This desk is locked. Paste the WebHUD token to open it.",
                      help_text="The session printed it when it started. It is kept in this tab only.",
                      foot="The panel only reads. A prompt is answered on the card, where it is signed.")

    # The Port.os HUD rides the same pattern. Its page is static; what makes it live is /v1/device,
    # which the page polls once it finds window.__WEBHUD__. Opened as a file it shows labelled samples.

    @app.get("/hud", include_in_schema=False)
    def hud_shell() -> Response:
        return _shell(title="Port.os", brand="Port<span>.os</span>", heading="Device HUD",
                      unlock="Unlock HUD", page_url="/v1/hud/page", theme="portos",
                      cfg={"spec": SPEC_VERSION, "auth_required": auth_token is not None, "device_seconds": 5},
                      need_token="This HUD is locked. Paste a WebHUD token to open it.",
                      help_text="The read-only metrics token is enough. It is kept in this tab only.",
                      foot="Read scope: this host's device card, the HUD page and the metrics.")

    @app.get("/v1/hud/page", include_in_schema=False, dependencies=[ReadAuth])
    def hud_page_route() -> Response:
        page = hud_page if hud_page is not None else DEFAULT_HUD_PAGE
        if not page.exists():
            return JSONResponse({"error": "the Port.os page is not where this WebHUD looks",
                                 "expected": str(page)}, status_code=404)
        return Response(page.read_text(encoding="utf-8"), media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store"})

    @app.get("/v1/device", dependencies=[ReadAuth], tags=["device"])
    def get_device() -> JSONResponse:
        """This host's readings for the Port.os device card. A sensor the host lacks is null."""
        return JSONResponse(device_reader.read(), headers={"Cache-Control": "no-store"})

    @app.get("/metrics", include_in_schema=False, dependencies=[ReadAuth])
    def metrics() -> Response:
        from .webhud_metrics import CONTENT_TYPE, exposition
        body = exposition(store=store, registry=registry, state_dir=state_dir,
                          spec_version=SPEC_VERSION, started_at=started_at)
        return Response(body, media_type=CONTENT_TYPE)

    # ------------------------------------------------------------------ #
    # security scheme in the generated spec                              #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # desk panel (unversioned shell + versioned page)                    #
    # ------------------------------------------------------------------ #
    #
    # Serving the built panel from the WebHUD is what makes it live: its fetches become same-origin,
    # so no CORS hole has to be opened and no token ever travels in a URL. The split is deliberate.
    #
    #   GET /desk            public, carries no data — a shell that asks for the token if needed
    #   GET /v1/desk/page    the built page, behind the same auth as every other /v1 route
    #
    # The page is journal-derived (equity, fills, P&L), so it must not be readable by anyone who
    # can merely reach the port. The shell holds the token in sessionStorage and writes the page
    # into the document, which keeps the header on the request that actually fetches the data.

    def _desk_file() -> Path | None:
        page = desk_page if desk_page is not None else DEFAULT_DESK_PAGE
        return page if page.exists() else None


    def _books() -> list[BookRef]:
        """Every book this WebHUD reports on, newest declaration wins for a repeated session."""
        if books:
            return list(books)
        if session_id:
            return [BookRef(venue="unknown", session_id=session_id, currency=account_currency)]
        return []

    @app.get("/v1/books", include_in_schema=False, dependencies=[Auth])
    def books_snapshot() -> Response:
        """Per-book readings, denormalized by brokerage and asset class — panel #1's feed.

        One WebHUD can carry several books (QT equities, Kraken crypto, IB derivatives). This route
        does NOT aggregate them: a single equity number across a CAD equity book and a USD crypto
        book would be a currency-mixed fiction. Each book carries its own venue, asset class,
        currency and meter readings, each reading carrying the file it came from — and a book whose
        journal has no rows yet is returned as UNREAD rather than as zeros.
        """
        refs = _books()
        if state_dir is None or not refs:
            return JSONResponse({
                "schema_version": 1, "books": [],
                "notes": ["This WebHUD was started without books or a state directory, so it cannot "
                          "say which books a reading would describe."]})
        from ..audit.meters import snapshot as _snapshot
        out: list[dict[str, Any]] = []
        for ref in refs:
            row: dict[str, Any] = {"venue": ref.venue, "asset_class": ref.resolved_asset_class,
                         "session_id": ref.session_id, "currency": ref.currency}
            try:
                row["meters"] = _snapshot(Path(state_dir), ref.session_id, ref.currency)
                row["mode"] = row["meters"].get("mode", "LIVE")
            except Exception as exc:   # a contradictory journal is reported, not rounded off
                row["mode"] = "UNREADABLE"
                row["meters"] = {"schema_version": 1, "readings": {},
                                 "notes": [f"{type(exc).__name__}: {exc}"]}
            out.append(row)
        return JSONResponse({"schema_version": 1, "books": out,
                             "notes": [f"{len(out)} book(s); no cross-book aggregate is computed "
                                       "because the books are in different currencies and venues."]})

    @app.get("/v1/desk/page", include_in_schema=False, dependencies=[Auth])
    def desk_built_page() -> Response:
        page = _desk_file()
        if page is None:
            expected = desk_page if desk_page is not None else DEFAULT_DESK_PAGE
            return JSONResponse(
                {"error": "the desk panel has not been built",
                 "expected": str(expected),
                 "build": "python scripts/build_desk_dash.py"},
                status_code=404)
        return Response(page.read_text(encoding="utf-8"),
                        media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store"})


    def _customize_openapi() -> Any:
        if app.openapi_schema:
            return app.openapi_schema
        from fastapi.openapi.utils import get_openapi
        schema = get_openapi(
            title=app.title, version=app.version,
            description=app.description, routes=app.routes,
        )
        schema.setdefault("components", {}).setdefault("securitySchemes", {})
        schema["components"]["securitySchemes"]["BearerAuth"] = {
            "type": "http", "scheme": "bearer",
            "description": ("Shared secret minted by the paper script when "
                            "--require-card is on, or supplied to "
                            "scripts/webhud.py via --auth-token."),
        }
        schema["security"] = [{"BearerAuth": []}]
        app.openapi_schema = schema
        return schema

    app.openapi = _customize_openapi

    # ------------------------------------------------------------------ #
    # the web app: /v1/app/* and the built pages (webhud_app.py)          #
    # ------------------------------------------------------------------ #
    import os as _os

    from .webhud_app import mount_web_app
    env_dir = _os.environ.get("TRADECARD_WEB_APP")
    mount_web_app(app, store=store, registry=registry, state_dir=state_dir, session_id=session_id,
                  books=_books, app_store=app_store,
                  web_app_dir=web_app_dir if web_app_dir is not None else (Path(env_dir) if env_dir else None),
                  auth_token=auth_token, metrics_token=metrics_token, spec_version=SPEC_VERSION,
                  desk_page=_desk_file, hud_page=hud_page if hud_page is not None else DEFAULT_HUD_PAGE,
                  auth=Auth, read_auth=ReadAuth)
    return app


def mint_auth_token() -> str:
    """256 bits of URL-safe entropy — shared secret between the WebHUD thread
    and the card / simulator paired with it."""
    return secrets.token_urlsafe(32)
