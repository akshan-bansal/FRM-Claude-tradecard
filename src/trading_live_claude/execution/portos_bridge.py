"""Read-only view of the approval queue for the Port.os device agent (contract: contracts/portos_bridge.v1.json).

A screen beside the card, such as the Port.os device or a wall display, polls ``GET /v1/bridge/prompts`` and shows
what the card is being asked to sign, so a person can check the card's screen against an independent one. The view
is cut from the bytes the card signs, the same bytes the firmware parses for its screen, not recomputed from the
order. It leaves out the canonical string, the nonce, the thesis and the order's risk figures: a reader of this route
learns what the card displays and the fingerprint, and nothing it could use to answer a prompt.
"""
from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from .approval import Prompt

BRIDGE_VERSION = "1"

# The order of fields in the signed bytes (approval.canonical_bytes); the firmware parses the same order.
CANONICAL_FIELDS = ("broker", "action", "symbol", "shares", "entry", "notional", "account", "intent_id", "nonce")
SCREEN_FIELDS = ("broker", "action", "symbol", "shares", "entry", "notional")
NEVER_CARRIED = ("canonical", "nonce", "signature", "thesis", "intel_ref", "stop", "target", "risk_dollars",
                 "strategy")


class Unrenderable(ValueError):
    """The prompt's signed bytes do not split into the nine fields the card parses."""


class PromptView(BaseModel):
    """One pending prompt as the card shows it. Strings, as signed: ``entry`` keeps its four decimals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    intent_id: str
    fingerprint: str = Field(description="`7F3A...91C2` over the signed bytes. For comparing by eye, never "
                                         "for verifying.")
    broker: str
    action: str
    symbol: str
    shares: str
    entry: str
    notional: str
    account: str
    mode: str = Field(description="paper, dry-run, live or autonomous. Not part of the signed bytes.")
    issued_at: str
    expires_at: str


class PromptViews(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bridge_version: str = BRIDGE_VERSION
    prompts: list[PromptView]
    cursor: str | None = Field(default=None, description="Send back as `since` on the next poll.")
    more: bool = Field(default=False, description="`limit` held prompts back: poll again at once.")
    unrenderable: list[str] = Field(default_factory=list, description=(
        "intent_ids whose signed bytes do not split into the nine fields the card parses. The card cannot show "
        "them, so neither does this view."))


def signed_fields(canonical: str) -> dict[str, str]:
    """The nine fields of the signed string, by name. Raises ``Unrenderable`` when it does not split into nine."""
    parts = canonical.split("|")
    if len(parts) != len(CANONICAL_FIELDS):
        raise Unrenderable(f"signed bytes split into {len(parts)} fields, not {len(CANONICAL_FIELDS)}")
    return dict(zip(CANONICAL_FIELDS, parts, strict=True))


def prompt_view(prompt: Prompt) -> PromptView:
    """The view of one prompt, cut from its signed bytes. Raises ``Unrenderable`` if the card could not show it."""
    signed = signed_fields(prompt.canonical)
    if signed["intent_id"] != prompt.intent_id:
        raise Unrenderable("signed bytes name another intent")
    return PromptView(
        intent_id=prompt.intent_id,
        fingerprint=prompt.fingerprint,
        **{name: signed[name] for name in (*SCREEN_FIELDS, "account")},
        mode=prompt.mode,
        issued_at=prompt.issued_at.isoformat(),
        expires_at=prompt.expires_at.isoformat(),
    )


def prompt_views(prompts: Iterable[Prompt], *, cursor: str | None = None, more: bool = False) -> PromptViews:
    views: list[PromptView] = []
    unrenderable: list[str] = []
    for prompt in prompts:
        try:
            views.append(prompt_view(prompt))
        except Unrenderable:
            unrenderable.append(prompt.intent_id)
    return PromptViews(prompts=views, cursor=cursor, more=more, unrenderable=unrenderable)
