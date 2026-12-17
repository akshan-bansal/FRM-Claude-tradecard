"""Parse a 13F-HR holdings report and compare one quarter with the one before.

Read from two real filings on 2026-12-16. A report is two documents: ``primary_doc.xml`` (the manager and the
quarter) and an information table of ``infoTable`` rows (issuer name, CUSIP, value, shares). Values are in
whole dollars in these filings.

A 13F is a quarterly snapshot, filed up to 45 days after quarter end. It can say that a holding grew between
two reports, never when the shares were bought. So the only rows made here are ``holding_change`` rows, for
common shares that grew or newly appeared against the same manager's previous report: recorded and shown, not
alerted on by the policy. The position's CUSIP is the only identifier the table gives, so a symbol comes only
from a CUSIP map the operator imports (``state/disclosures/cusip_map.json``); an unmapped CUSIP is dropped,
never matched by issuer name.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from ...logging_setup import get_logger
from .models import Disclosure

log = get_logger(__name__)


class ThirteenFError(ValueError):
    """The document was refused or could not be read."""


@dataclass(frozen=True)
class Holding:
    cusip: str
    issuer: str
    shares: float
    value: float


@dataclass(frozen=True)
class Report:
    manager: str
    manager_cik: str
    period: date
    holdings: tuple[Holding, ...]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first(node: ET.Element, *names: str) -> str:
    for e in node.iter():
        if _local(e.tag) in names and (e.text or "").strip():
            return (e.text or "").strip()
    return ""


def _safe_root(raw: bytes) -> ET.Element:
    if b"<!DOCTYPE" in raw[:4096].upper() or b"<!ENTITY" in raw.upper():
        raise ThirteenFError("refused: the document declares a DTD or an entity")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as e:
        raise ThirteenFError(f"not well-formed XML: {e}") from e


def parse_report(primary: bytes, table: bytes) -> Report:
    p = _safe_root(primary)
    if _first(p, "submissionType") not in ("13F-HR", "13F-HR/A"):
        raise ThirteenFError("not a 13F-HR")
    try:
        m, d, y = (int(x) for x in _first(p, "periodOfReport").split("-"))
        period = date(y, m, d)
    except ValueError as e:
        raise ThirteenFError("no period of report") from e
    t = _safe_root(table)
    if _local(t.tag) != "informationTable":
        raise ThirteenFError(f"not an informationTable: {t.tag}")
    rows: dict[str, Holding] = {}
    for row in t:
        if _local(row.tag) != "infoTable":
            continue
        # Only shares of stock: principal amounts of debt and any put or call are not a holding of shares.
        if _first(row, "sshPrnamtType") != "SH" or _first(row, "putCall"):
            continue
        cusip = _first(row, "cusip").upper()
        try:
            shares, value = float(_first(row, "sshPrnamt")), float(_first(row, "value"))
        except ValueError:
            continue
        prev = rows.get(cusip)       # one issuer can appear on several rows (managers, discretion)
        rows[cusip] = Holding(cusip, _first(row, "nameOfIssuer"), shares + (prev.shares if prev else 0.0),
                              value + (prev.value if prev else 0.0))
    return Report(_first(p, "name"), _first(p, "cik").lstrip("0"), period, tuple(rows.values()))


def load_cusip_map(state_dir: Path | str) -> dict[str, str]:
    """``{cusip: desk symbol}`` from the operator's file, or empty if there is none or it is unreadable."""
    path = Path(state_dir) / "disclosures" / "cusip_map.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k).strip().upper(): str(v).strip().upper() for k, v in data.items() if str(v).strip()}
    except (OSError, ValueError, AttributeError) as e:
        log.warning("disclosures.13f.cusip_map_unreadable", path=str(path), error=str(e))
        return {}


def holding_changes(
    report: Report,
    previous: Report | None,
    cusip_map: Mapping[str, str],
    *,
    filing_id: str,
    filing_url: str,
    filed_at: datetime,
    ingested_at: datetime | None = None,
) -> list[Disclosure]:
    """Holdings that grew or newly appeared since ``previous``. With no previous report there is nothing to
    compare, so there are no rows: a first sighting is not a purchase, and is not presented as one."""
    if previous is None or previous.manager_cik != report.manager_cik or previous.period >= report.period:
        return []
    before = {h.cusip: h.shares for h in previous.holdings}
    when = ingested_at or datetime.now(UTC)
    out: list[Disclosure] = []
    for line_no, h in enumerate(report.holdings):
        symbol = cusip_map.get(h.cusip)
        if not symbol or h.shares <= before.get(h.cusip, 0.0):
            continue
        out.append(Disclosure(
            regime="us_13f", filing_id=filing_id, filer_id=report.manager_cik, line_no=line_no,
            filing_url=filing_url, filer_type="corporation", filer_name=report.manager,
            filer_role=f"13F filer; shares held {before.get(h.cusip, 0.0):,.0f} at {previous.period}, "
                       f"{h.shares:,.0f} at {report.period}",
            jurisdiction="US", issuer=h.issuer, symbol=symbol, side="holding_change", transaction_date=report.period,
            filed_at=filed_at, ingested_at=when, quantity=h.shares, value=h.value, currency="USD",
            raw_ref=filing_id, filer_class=None,
        ))
    return out
