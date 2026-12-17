"""Parse a Schedule 13D / 13G primary document (EDGAR structured XML) into :class:`Disclosure` rows.

Read from eight real filings on 2026-12-16 (kept in ``tests/fixtures/sec_samples/``). The 13D and 13G schemas
use different element names and different namespaces, so tags are matched by local name:

====================  ====================  ====================================
                      13D                   13G
====================  ====================  ====================================
reporting person      reportingPersonInfo   coverPageHeaderReportingPersonDetails
class share           percentOfClass        classPercent
shares owned          aggregateAmountOwned  reportingPersonBeneficiallyOwnedAggregateNumberOfShares
issuer CIK            issuerCIK             issuerCik
event date            dateOfEvent           eventDateRequiresFilingThisStatement
====================  ====================  ====================================

What the filing does and does not say decides the side, and nothing is inferred beyond it:

* an initial 13D reports a stake above 5% and is read as an upward crossing: ``buy``;
* an initial 13G under Rule 13d-1(c) (a passive investor, filed on crossing) is likewise ``buy``;
* an initial 13G under 13d-1(b) or (d) reports holdings that may be long held, and every amendment may move
  either way: ``holding_change``, recorded and never alerted on its own.

The filer class is read from the filing's own ``typeOfReportingPerson`` code (IA, IV: asset manager; BK, BD,
SA: bank). Any other code, and any filing with none, is ``unclassified``. There is no guessed corporate
roll-up: each reporting person is a row under the filing's own name, and persons on one filing count as one
buyer in the policy because they share a ``filing_id``.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, date, datetime

from ...logging_setup import get_logger
from .models import Disclosure, FilerClass, Side

log = get_logger(__name__)

PERSON_TAGS = {"reportingPersonInfo", "coverPageHeaderReportingPersonDetails"}
ASSET_MANAGER = frozenset({"IA", "IV"})
BANK = frozenset({"BK", "BD", "SA"})


class Schedule13Error(ValueError):
    """The document was refused or could not be read."""


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first(node: ET.Element, *names: str) -> str:
    for e in node.iter():
        if _local(e.tag) in names and (e.text or "").strip():
            return (e.text or "").strip()
    return ""


def _all(node: ET.Element, name: str) -> list[str]:
    return [(e.text or "").strip() for e in node if _local(e.tag) == name and (e.text or "").strip()]


def _num(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None      # 13G sometimes writes prose in the percent field; it is not guessed at


def _date(text: str) -> date | None:
    try:
        m, d, y = (int(p) for p in text.split("/"))
        return date(y, m, d)
    except ValueError:
        return None


def filer_class(codes: list[str]) -> FilerClass:
    if any(c in ASSET_MANAGER for c in codes):
        return "asset_manager"
    if any(c in BANK for c in codes):
        return "bank"
    return "unclassified"


def parse_schedule13(
    xml: bytes | str,
    *,
    filing_id: str,
    filing_url: str,
    filed_at: datetime,
    ticker_for_cik: Callable[[str], str | None],
    ingested_at: datetime | None = None,
) -> list[Disclosure]:
    """One row per reporting person. ``ticker_for_cik`` maps the issuer's CIK to a desk symbol or None."""
    raw = xml.encode() if isinstance(xml, str) else xml
    if b"<!DOCTYPE" in raw[:4096].upper() or b"<!ENTITY" in raw.upper():
        raise Schedule13Error("refused: the document declares a DTD or an entity")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise Schedule13Error(f"not well-formed XML: {e}") from e
    if _local(root.tag) != "edgarSubmission":
        raise Schedule13Error(f"not an edgarSubmission: {root.tag}")

    form = _first(root, "submissionType")
    if form not in ("SCHEDULE 13D", "SCHEDULE 13D/A", "SCHEDULE 13G", "SCHEDULE 13G/A"):
        return []
    amended = form.endswith("/A")
    kind = "13D" if "13D" in form else "13G"

    cik = _first(root, "issuerCIK", "issuerCik").lstrip("0")
    symbol = ticker_for_cik(cik) if cik else None
    if not symbol:
        log.info("disclosures.schedule13.unmapped", filing_id=filing_id, issuer_cik=cik)
        return []
    issuer = _first(root, "issuerName")

    event = _date(_first(root, "dateOfEvent", "eventDateRequiresFilingThisStatement"))
    if event is None:
        log.warning("disclosures.schedule13.no_event_date", filing_id=filing_id)
        return []
    rule = _first(root, "designateRulePursuantThisScheduleFiled")
    crossing = not amended and (kind == "13D" or rule == "Rule 13d-1(c)")
    side: Side = "buy" if crossing else "holding_change"

    when = ingested_at or datetime.now(UTC)
    out: list[Disclosure] = []
    for node in root.iter():
        if _local(node.tag) not in PERSON_TAGS:
            continue
        name = _first(node, "reportingPersonName")
        if not name:
            continue
        person_cik = _first(node, "reportingPersonCIK").lstrip("0")
        codes = _all(node, "typeOfReportingPerson")
        out.append(Disclosure(
            regime="us_13dg", filing_id=filing_id, filer_id=person_cik or f"name:{name.lower()}", line_no=0,
            filing_url=filing_url, filer_type="corporation", filer_name=name,
            filer_role=f"Schedule {kind} filer" + (f" ({rule})" if rule else "") + (f"; type {', '.join(codes)}" if codes else ""),
            jurisdiction="US", issuer=issuer, symbol=symbol, side=side, transaction_date=event,
            filed_at=filed_at, ingested_at=when, currency="USD", amended=amended, raw_ref=filing_id,
            quantity=_num(_first(node, "aggregateAmountOwned", "reportingPersonBeneficiallyOwnedAggregateNumberOfShares")),
            stake_percent=_num(_first(node, "percentOfClass", "classPercent")),
            filer_class=filer_class(codes),
        ))
    return out
