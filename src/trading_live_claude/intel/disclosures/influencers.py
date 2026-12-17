"""The operator's named watchlist: Tier A officials and Tier B named industry players.

``config/influencers.yaml`` is per-machine and gitignored; ``config/influencers.example.yaml`` is the committed
template. Nothing is inferred: a filer is on the list only if the operator named them, and a match is on the
regulator's own identifier (an EDGAR owner CIK) or, for House reports that carry no identifier, the member's
name as the Clerk prints it.

The list only labels. It never widens the symbol gate (a listed person buying a symbol the desk neither holds
nor watches is still ``out_of_scope``), and it imports nothing from ``execution``.

Tier B reads two ways. A named player buying their *own* issuer is an ordinary insider purchase and gets no
extra label. A named player buying a *different* issuer is cross-company, a different fact, and the alert
says so in those words.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from ...logging_setup import get_logger
from .models import Disclosure

log = get_logger(__name__)

DEFAULT_PATH = Path("config") / "influencers.yaml"
Tier = Literal["official", "industry_player"]
_TIERS: dict[str, Tier] = {"officials": "official", "industry_players": "industry_player"}


def _norm(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", name.lower()).split())


def _cik(text: str) -> str:
    return text.strip().lstrip("0")


@dataclass(frozen=True)
class Influencer:
    name: str
    tier: Tier
    role: str = ""
    jurisdiction: str = ""
    ids: frozenset[str] = frozenset()          # regulator identifiers (EDGAR owner CIKs, leading zeros ignored)
    own_symbols: frozenset[str] = frozenset()  # Tier B: the issuers they work for or founded

    def matches(self, d: Disclosure) -> bool:
        if d.filer_id and _cik(d.filer_id) in self.ids:
            return True
        # The House index gives a name and a district, no identifier; a name match is the only link there.
        return d.regime == "us_house_ptr" and _norm(d.filer_name) == _norm(self.name)


@dataclass(frozen=True)
class Influencers:
    people: tuple[Influencer, ...] = ()

    def notes_for(self, d: Disclosure) -> tuple[list[str], list[str]]:
        """(triggers, reader-facing notes) for one disclosure; empty when nobody listed filed it."""
        triggers: list[str] = []
        notes: list[str] = []
        for p in self.people:
            if not p.matches(d):
                continue
            who = p.name + (f", {p.role}" if p.role else "")
            if p.tier == "official":
                triggers.append("official")
                notes.append(f"{who}, is on the desk's official watchlist.")
            elif d.symbol in p.own_symbols:
                notes.append(f"{who}, is on the desk's industry-player list; this is their own issuer, "
                             f"so it reads as an insider purchase.")
            else:
                triggers.append("cross_company")
                notes.append(f"Cross-company: {who}, is on the desk's industry-player list and filed a purchase "
                             f"in {d.symbol}, which is not an issuer they are listed against.")
        return triggers, notes


def parse(raw: Any) -> Influencers:
    """Read the YAML mapping. A malformed entry is skipped with a warning, never guessed at."""
    people: list[Influencer] = []
    if not isinstance(raw, dict):
        return Influencers()
    for key, tier in _TIERS.items():
        for item in raw.get(key) or []:
            if not isinstance(item, dict) or not str(item.get("name", "")).strip():
                log.warning("disclosures.influencers.skipped", section=key, entry=repr(item)[:80])
                continue
            ids = frozenset(_cik(str(i)) for i in item.get("ids") or [] if str(i).strip())
            if tier == "industry_player" and not ids:
                log.warning("disclosures.influencers.no_id", name=item["name"])
                continue   # Form 4 carries a CIK; a name alone would be a guess about a named person
            people.append(Influencer(
                name=str(item["name"]).strip(), tier=tier, role=str(item.get("role", "")).strip(),
                jurisdiction=str(item.get("jurisdiction", "")).strip(), ids=ids,
                own_symbols=frozenset(str(s).strip().upper() for s in item.get("own_symbols") or [] if str(s).strip()),
            ))
    return Influencers(tuple(people))


def load_influencers(path: Path | str | None = None) -> Influencers:
    """The watchlist, or an empty one if the file is absent or unreadable (logged, never raised)."""
    p = Path(path) if path else DEFAULT_PATH
    if not p.is_file():
        return Influencers()
    try:
        return parse(yaml.safe_load(p.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError) as e:
        log.warning("disclosures.influencers.unreadable", path=str(p), error=str(e))
        return Influencers()


def names(people: Iterable[Influencer]) -> list[str]:
    return [p.name for p in people]
