"""Client for the TradeCard WebHUD's Port.os bridge: the approval queue as the card shows it. Read-only, stdlib only.

The contract is contracts/portos_bridge.v1.json in the trading repository; tests/test_bridge.py checks that the
constants below agree with it. The client refuses a response it does not fully understand: an unknown version, a
missing or extra field, a value of the wrong type. It never follows a redirect, so the token goes to the WebHUD the
device was configured with and nowhere else, and it speaks plain HTTP only to this machine.
"""
from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from urllib.parse import urlencode, urlsplit

BRIDGE_VERSION = "1"
ROUTE = "/v1/bridge/prompts"
RESPONSE_FIELDS = ("bridge_version", "prompts", "cursor", "more", "unrenderable")
PROMPT_VIEW_FIELDS = ("intent_id", "fingerprint", "broker", "action", "symbol", "shares", "entry", "notional",
                      "account", "mode", "issued_at", "expires_at")
SCREEN_FIELDS = ("broker", "action", "symbol", "shares", "entry", "notional")
NEVER_CARRIED = ("canonical", "nonce", "signature", "thesis", "intel_ref", "stop", "target", "risk_dollars",
                 "strategy")
MAX_RESPONSE = 4 << 20
MAX_PAGES = 50


class BridgeError(Exception):
    """The WebHUD could not be read, or answered with something outside the contract."""


@dataclass(frozen=True)
class PromptView:
    intent_id: str
    fingerprint: str
    broker: str
    action: str
    symbol: str
    shares: str
    entry: str
    notional: str
    account: str
    mode: str
    issued_at: str
    expires_at: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BridgePage:
    prompts: tuple
    cursor: str | None
    more: bool
    unrenderable: tuple

    def to_dict(self) -> dict:
        return {"bridge_version": BRIDGE_VERSION, "prompts": [p.to_dict() for p in self.prompts],
                "cursor": self.cursor, "more": self.more, "unrenderable": list(self.unrenderable)}


def _exact_keys(obj, expected: tuple, what: str) -> None:
    if not isinstance(obj, dict):
        raise BridgeError(f"{what} is not a JSON object")
    missing = [k for k in expected if k not in obj]
    extra = sorted(k for k in obj if k not in expected)
    if missing or extra:
        raise BridgeError(f"{what} does not match bridge contract v{BRIDGE_VERSION}: "
                          f"missing {missing or 'nothing'}, unexpected {extra or 'nothing'}")


def parse_view(obj) -> PromptView:
    _exact_keys(obj, PROMPT_VIEW_FIELDS, "a prompt view")
    for key in PROMPT_VIEW_FIELDS:
        if not isinstance(obj[key], str):
            raise BridgeError(f"prompt view field {key!r} must be a string, got {type(obj[key]).__name__}")
    return PromptView(**{key: obj[key] for key in PROMPT_VIEW_FIELDS})


def parse_page(payload) -> BridgePage:
    """A bridge response, checked field by field against the contract."""
    if not isinstance(payload, dict):
        raise BridgeError("the bridge response is not a JSON object")
    if payload.get("bridge_version") != BRIDGE_VERSION:
        raise BridgeError(f"bridge version {payload.get('bridge_version')!r} is not the one this agent speaks "
                          f"({BRIDGE_VERSION!r})")
    _exact_keys(payload, RESPONSE_FIELDS, "the bridge response")
    prompts, cursor, more, unrenderable = (payload[k] for k in ("prompts", "cursor", "more", "unrenderable"))
    if not isinstance(prompts, list):
        raise BridgeError("'prompts' must be a list")
    if cursor is not None and not isinstance(cursor, str):
        raise BridgeError("'cursor' must be a string or null")
    if not isinstance(more, bool):
        raise BridgeError("'more' must be true or false")
    if not isinstance(unrenderable, list) or not all(isinstance(i, str) for i in unrenderable):
        raise BridgeError("'unrenderable' must be a list of intent ids")
    return BridgePage(tuple(parse_view(p) for p in prompts), cursor, more, tuple(unrenderable))


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_url(url: str) -> str:
    """The WebHUD's base URL, checked: https anywhere, plain http only to this machine. No credentials or path."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BridgeError(f"the WebHUD URL must be http(s)://host[:port], got {url!r}")
    if parts.username or parts.password:
        raise BridgeError("put the token in PORTOS_WEBHUD_TOKEN or a token file, not in the WebHUD URL")
    if parts.query or parts.fragment or parts.path not in ("", "/"):
        raise BridgeError("the WebHUD URL is the base only, with no path, query or fragment")
    if parts.scheme == "http" and not _is_loopback(parts.hostname):
        raise BridgeError(f"plain http to {parts.hostname} would send the bridge token in the clear; "
                          f"use https, or a tunnel that ends on this machine")
    try:
        _ = parts.port
    except ValueError as err:
        raise BridgeError(f"the WebHUD URL has an invalid port: {err}") from None
    return f"{parts.scheme}://{parts.netloc}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise BridgeError(f"the WebHUD answered with a redirect ({code}); the bridge does not follow redirects")


class WebHUDClient:
    """Reads ``GET /v1/bridge/prompts`` with the bridge token. Holds no other credential and writes nothing."""

    def __init__(self, base_url: str, token: str, timeout: float = 5.0):
        if not token or not token.strip():
            raise BridgeError("the bridge needs the WebHUD's bridge token")
        self.base_url = check_url(base_url)
        self._token = token.strip()
        self.timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    def __repr__(self) -> str:                     # never print the token
        return f"WebHUDClient({self.base_url!r})"

    def prompts(self, since: str | None = None, limit: int | None = None) -> BridgePage:
        query = {k: v for k, v in (("since", since), ("limit", limit)) if v is not None}
        url = self.base_url + ROUTE + (f"?{urlencode(query)}" if query else "")
        req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
        req.add_unredirected_header("Authorization", f"Bearer {self._token}")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read(MAX_RESPONSE + 1)
        except urllib.error.HTTPError as err:
            if err.code == 401:
                raise BridgeError("the WebHUD refused the bridge token (401)") from None
            raise BridgeError(f"the WebHUD answered {err.code} on {ROUTE}") from None
        except (urllib.error.URLError, OSError) as err:
            reason = getattr(err, "reason", err)
            raise BridgeError(f"the WebHUD at {self.base_url} is unreachable: {reason}") from None
        if len(raw) > MAX_RESPONSE:
            raise BridgeError("the bridge response is larger than the agent accepts")
        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise BridgeError("the bridge response is not JSON") from None
        return parse_page(payload)

    def pending(self) -> tuple:
        """Every pending prompt, following the cursor while the WebHUD says more wait."""
        page = self.prompts()
        views = list(page.prompts)
        for _ in range(MAX_PAGES):
            if not page.more:
                return tuple(views)
            if not page.cursor:
                raise BridgeError("the WebHUD said more prompts wait but gave no cursor to fetch them")
            page = self.prompts(since=page.cursor)
            views.extend(page.prompts)
        raise BridgeError(f"the queue did not end within {MAX_PAGES} pages")


# The class's name before 2026-12-10, when the approval shim was renamed WebHUD.
ShimClient = WebHUDClient
