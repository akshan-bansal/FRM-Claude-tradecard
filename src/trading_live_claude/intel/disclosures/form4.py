"""Parse an SEC Form 4 ``ownershipDocument`` into :class:`Disclosure` rows.

Only open-market purchases (transaction code ``P``) and sales (``S``) are kept. Grants, option
exercises, tax withholding and gifts are not purchases by an informed buyer and would swamp the layer.

Checked 2026-12-16 against 22 live filings (12 AAPL sales, 10 purchases from other issuers); the recorded
purchase filings are in ``tests/fixtures/form4_recorded.json``. A joint filing yields one row per owner for
the same line; :func:`same_purchase` and the policy's buyer count treat those rows as one purchase.

The XML comes from outside. A document that declares a DTD or an entity is refused before it is parsed,
which closes entity-expansion attacks without a new dependency.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime

from ...logging_setup import get_logger
from .models import Disclosure

log = get_logger(__name__)

PURCHASE_CODE = "P"
SALE_CODE = "S"
NO_SYMBOL = frozenset({"", "N/A", "NA", "NONE"})     # what an unlisted issuer writes in the symbol field


class Form4Error(ValueError):
    """The document was refused or could not be read."""


def _text(node: ET.Element | None, path: str) -> str:
    if node is None:
        return ""
    found = node.find(path)
    return (found.text or "").strip() if found is not None and found.text else ""


def _value(node: ET.Element | None, path: str) -> str:
    """Form 4 wraps most scalars as ``<name><value>x</value></name>``."""
    return _text(node, f"{path}/value")


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _roles(rel: ET.Element | None) -> str:
    """The relationship exactly as the filing states it."""
    if rel is None:
        return ""
    parts: list[str] = []
    if _text(rel, "isDirector") in ("1", "true"):
        parts.append("Director")
    if _text(rel, "isOfficer") in ("1", "true"):
        title = _text(rel, "officerTitle")
        parts.append(f"Officer ({title})" if title else "Officer")
    if _text(rel, "isTenPercentOwner") in ("1", "true"):
        parts.append("10% owner")
    if _text(rel, "isOther") in ("1", "true"):
        other = _text(rel, "otherText")
        parts.append(f"Other ({other})" if other else "Other")
    return ", ".join(parts)


def parse_form4(
    xml: bytes | str,
    *,
    filing_id: str,
    filing_url: str,
    filed_at: datetime,
    ingested_at: datetime | None = None,
) -> list[Disclosure]:
    """Every open-market purchase and sale in one Form 4 (or 4/A), one row per owner per line."""
    raw = xml.encode() if isinstance(xml, str) else xml
    head = raw[:4096].upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in raw.upper():
        raise Form4Error("refused: the document declares a DTD or an entity")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise Form4Error(f"not well-formed XML: {e}") from e
    if root.tag != "ownershipDocument":
        raise Form4Error(f"not an ownershipDocument: {root.tag}")

    doc_type = _text(root, "documentType")
    if doc_type not in ("4", "4/A"):
        return []   # a Form 3 or 5 is not a transaction report
    amended = doc_type == "4/A"

    issuer = root.find("issuer")
    symbol = _text(issuer, "issuerTradingSymbol").upper()
    issuer_name = _text(issuer, "issuerName")
    if symbol in NO_SYMBOL:
        log.info("disclosures.form4.no_symbol", filing_id=filing_id, issuer=issuer_name)
        return []

    when = ingested_at or datetime.now(UTC)
    out: list[Disclosure] = []
    for owner_idx, owner in enumerate(root.findall("reportingOwner")):
        owner_cik = _text(owner, "reportingOwnerId/rptOwnerCik") or f"owner{owner_idx}"
        owner_name = _text(owner, "reportingOwnerId/rptOwnerName")
        role = _roles(owner.find("reportingOwnerRelationship"))
        for line_no, txn in enumerate(root.findall("nonDerivativeTable/nonDerivativeTransaction")):
            code = _text(txn, "transactionCoding/transactionCode")
            if code not in (PURCHASE_CODE, SALE_CODE):
                continue
            tx_date_text = _value(txn, "transactionDate")
            try:
                tx_date = date.fromisoformat(tx_date_text[:10])
            except ValueError:
                log.warning("disclosures.form4.bad_date", filing_id=filing_id, text=tx_date_text)
                continue
            qty = _float(_value(txn, "transactionAmounts/transactionShares"))
            price = _float(_value(txn, "transactionAmounts/transactionPricePerShare"))
            out.append(Disclosure(
                regime="us_form4", filing_id=filing_id, filer_id=owner_cik, line_no=line_no,
                filing_url=filing_url, filer_type="insider", filer_name=owner_name, filer_role=role,
                jurisdiction="US", issuer=issuer_name, symbol=symbol,
                side="buy" if code == PURCHASE_CODE else "sell",
                transaction_date=tx_date, filed_at=filed_at, ingested_at=when,
                quantity=qty, price=price,
                value=(qty * price) if qty is not None and price is not None else None,
                currency="USD", amended=amended, raw_ref=filing_id,
            ))
    return out
