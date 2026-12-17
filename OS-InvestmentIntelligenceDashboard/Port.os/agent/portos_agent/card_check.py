"""Does the card's screen show a prompt the WebHUD actually queued?

The TradeCard shows six fields cut from the bytes it signs: broker, action, symbol, shares, entry and notional. A person
(or a camera) reads them off the card; this module compares that reading with the pending prompts the bridge reports.
A match means the card is showing something the engine asked for. No match is an alarm: the card is showing a prompt
the WebHUD did not queue, or one with different figures. The check decides nothing and answers no prompt; the card's
own ACCEPT is the only approval there is.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from portos_agent.bridge import SCREEN_FIELDS, PromptView

TEXT_FIELDS = ("broker", "action", "symbol")
NUMBER_FIELDS = ("shares", "entry", "notional")
OPTIONAL_FIELDS = ("fingerprint", "account")


class ReadingError(ValueError):
    """The card reading is missing a field or has one that cannot be compared."""


@dataclass(frozen=True)
class CardReading:
    """What the card's screen shows. The card does not show the fingerprint or account; give them if known."""

    broker: str
    action: str
    symbol: str
    shares: str
    entry: str
    notional: str
    fingerprint: str = ""
    account: str = ""

    @classmethod
    def from_dict(cls, body) -> CardReading:
        if not isinstance(body, dict):
            raise ReadingError("the card reading must be a JSON object")
        unknown = sorted(k for k in body if k not in SCREEN_FIELDS + OPTIONAL_FIELDS)
        if unknown:
            raise ReadingError(f"unknown fields in the card reading: {unknown}")
        values = {}
        for key in SCREEN_FIELDS + OPTIONAL_FIELDS:
            if key not in body and key in SCREEN_FIELDS:
                raise ReadingError(f"'{key}' is missing; the card shows {', '.join(SCREEN_FIELDS)}")
            value = body.get(key, "")
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ReadingError(f"'{key}' must be given as the card shows it")
            value = str(value).strip()
            if key in SCREEN_FIELDS and not value:
                raise ReadingError(f"'{key}' is empty")
            if len(value) > 64:
                raise ReadingError(f"'{key}' is longer than anything the card shows")
            values[key] = value
        return cls(**values)


@dataclass(frozen=True)
class CardCheck:
    ok: bool
    reason: str
    matches: tuple = ()                  # intent ids whose screen fields equal the reading
    closest: str | None = None        # with no match: the pending prompt that differs least
    mismatches: tuple = ()               # with no match: the fields where the closest one differs
    pending: int = 0
    unreadable: tuple = field(default=())   # reading fields that are not numbers where numbers belong

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reason": self.reason, "matches": list(self.matches), "closest": self.closest,
                "mismatches": list(self.mismatches), "pending": self.pending, "unreadable": list(self.unreadable)}


def _text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _number(value: str) -> Decimal | None:
    """``$1,473.75`` -> 1473.75, ``@98250.0000`` -> 98250, ``0.015sh`` -> 0.015. None if it is not a number."""
    cleaned = value.strip().replace(",", "")
    if cleaned.startswith(("$", "@")):
        cleaned = cleaned[1:]
    if cleaned.lower().endswith("sh"):
        cleaned = cleaned[:-2]
    try:
        number = Decimal(cleaned.strip())
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _fingerprint(value: str) -> str:
    return "".join(ch for ch in value if ch.isalnum()).upper()


def differences(reading: CardReading, view: PromptView) -> list:
    """The fields where the reading and the view disagree, in screen order. Empty means they agree."""
    diff = [k for k in TEXT_FIELDS if _text(getattr(reading, k)) != _text(getattr(view, k))]
    for key in NUMBER_FIELDS:
        seen, queued = _number(getattr(reading, key)), _number(getattr(view, key))
        if seen is None or queued is None or seen != queued:
            diff.append(key)
    if reading.account and _text(reading.account) != _text(view.account):
        diff.append("account")
    if reading.fingerprint and _fingerprint(reading.fingerprint) != _fingerprint(view.fingerprint):
        diff.append("fingerprint")
    order = SCREEN_FIELDS + OPTIONAL_FIELDS
    return sorted(diff, key=order.index)


def check_card(reading: CardReading, pending) -> CardCheck:
    """Compare a card reading with the pending prompts. ``ok`` only when at least one agrees on every field given."""
    pending = tuple(pending)
    unreadable = tuple(k for k in NUMBER_FIELDS if _number(getattr(reading, k)) is None)
    if not pending:
        return CardCheck(False, "nothing is pending at the WebHUD, so the card should not be showing a prompt",
                         unreadable=unreadable)
    scored = [(differences(reading, view), view) for view in pending]
    matches = tuple(view.intent_id for diff, view in scored if not diff)
    if len(matches) == 1:
        return CardCheck(True, "the card shows the prompt the WebHUD queued", matches, pending=len(pending))
    if matches:
        return CardCheck(True, f"the card shows one of {len(matches)} queued prompts with the same figures; "
                               "give the fingerprint to tell them apart", matches, pending=len(pending))
    diff, closest = min(scored, key=lambda pair: len(pair[0]))
    return CardCheck(False, "no queued prompt shows what the card shows; the card's screen and the WebHUD disagree",
                     closest=closest.intent_id, mismatches=tuple(diff), pending=len(pending),
                     unreadable=unreadable)
