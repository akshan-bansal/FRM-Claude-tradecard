"""US House periodic transaction reports (PTRs): the Clerk's yearly index, then each report's PDF.

Use of these reports is restricted by 5 U.S.C. 13107(c), which among other things bars commercial use other
than by news and communications media. The source is therefore opt-in (``disclosures-scan --house``); whether
a use is allowed is the operator's call.

Format as read on 2026-12-16: ``<year>FD.zip`` holds an XML index where ``FilingType`` ``P`` is a PTR, and
e-filed reports are text PDFs. A scanned paper report has no text and is skipped with a warning. Amounts are
ranges. Only shares (``[ST]``) with a ticker are kept: options and other assets are not a share purchase.

The index gives a filing date and no time, so ``filed_at`` is the end of that day (UTC): the desk can look
later than it was, never earlier.
"""
from __future__ import annotations

import io
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pypdf

from ...logging_setup import get_logger
from .edgar import SourceError
from .models import Disclosure

log = get_logger(__name__)

INDEX_URL = "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.zip"
PTR_URL = "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{year}/{doc_id}.pdf"
USER_AGENT = "trading-live-claude"
MAX_BYTES = 10_000_000
_DOC_ID = re.compile(r"[0-9]+")
_TRADE = re.compile(
    r"\[(?P<kind>[A-Z0-9]{2})\]\s*(?P<side>P|S(?:\s*\(partial\))?|E)\s+(?P<traded>\d\d/\d\d/\d{4})\s*"
    r"\d\d/\d\d/\d{4}\s*(?:(?:Spouse/DC\s+)?Over\s+\$(?P<over>[\d,]+)|\$(?P<low>[\d,]+)\s*-\s*\$(?P<high>[\d,]+))"
)
# A page break can fall inside a row, leaving "(TICK) [ST]" after the dates and amount, past the repeated header.
_SPLIT = re.compile(
    r"(?P<trade>\s(?:P|S(?:\s*\(partial\))?|E)\s+\d\d/\d\d/\d{4}\s+\d\d/\d\d/\d{4}\s+\$[\d,]+\s*-\s*\$[\d,]+)\s*"
    r"(?:Filing ID #\d+\s*)?ID Owner Asset[^$]*?\$200\?\s*(?P<asset>(?:\([A-Z0-9./]+\)\s*)?\[[A-Z0-9]{2}\])",
)
_TICKER = re.compile(r"\(([A-Z][A-Z0-9]{0,5}(?:[./][A-Z]{1,2})?)\)")
_OWNERS = {"SP": "spouse", "JT": "joint", "DC": "dependent child"}


@dataclass(frozen=True)
class Filing:
    doc_id: str
    filed: date
    year: int
    name: str
    district: str


def parse_index(raw_zip: bytes) -> list[Filing]:
    """Every PTR in the yearly index."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".xml"))
            if z.getinfo(name).file_size > MAX_BYTES:
                raise SourceError("House index is larger than expected")
            raw = z.read(name)
        if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
            raise SourceError("House index declares a DTD or an entity")
        root = ET.fromstring(raw)
    except (zipfile.BadZipFile, StopIteration, ET.ParseError) as e:
        raise SourceError(f"House index could not be read: {e}") from e
    out: list[Filing] = []
    for m in root.findall("Member"):
        t = {c.tag: (c.text or "").strip() for c in m}
        if t.get("FilingType") != "P" or not _DOC_ID.fullmatch(t.get("DocID", "")):
            continue
        try:
            filed = datetime.strptime(t["FilingDate"], "%m/%d/%Y").date()
            year = int(t["Year"])
        except (KeyError, ValueError):
            continue
        full = " ".join(p for p in (t.get("First"), t.get("Last"), t.get("Suffix")) if p)
        out.append(Filing(t["DocID"], filed, year, full, t.get("StateDst", "")))
    return out


def pdf_text(raw: bytes) -> str:
    reader = pypdf.PdfReader(io.BytesIO(raw))
    return "\n".join(p.extract_text() or "" for p in reader.pages).replace("\x00", "")


def parse_ptr_text(text: str, filing: Filing, *, url: str, ingested_at: datetime) -> list[Disclosure]:
    """The share purchases and sales in one report's extracted text. ``line_no`` counts every transaction."""
    text = _SPLIT.sub(lambda m: f" {m['asset']}{m['trade']}", text)
    trades = list(_TRADE.finditer(text))
    stated = len(re.findall(r"F\s*S\s*:", text))
    if stated > len(trades):
        log.warning("disclosures.house.unparsed_lines", doc_id=filing.doc_id, stated=stated, parsed=len(trades))
    filed_at = datetime(filing.filed.year, filing.filed.month, filing.filed.day, 23, 59, 59, tzinfo=UTC)
    out: list[Disclosure] = []
    previous_end = 0
    for line_no, m in enumerate(trades):
        asset = text[previous_end:m.start()]
        previous_end = m.end()
        after = text[m.end(): trades[line_no + 1].start() if line_no + 1 < len(trades) else len(text)]
        tickers = _TICKER.findall(asset)
        if m["kind"] != "ST" or not tickers or m["side"] == "E":
            continue
        # The asset's own text starts after the previous row's trailing notes; its owner code leads it.
        lead = re.split(r"\n(?:(?:F\s*S|S\s*O|D|C|L)\s*:.*|.*Amount Cap\..*|Gains >|\$200\?)", asset)[-1]
        owner = re.search(r"(?:^|\n)\s*(SP|JT|DC)\s", lead)
        role = f"US Representative, {filing.district}" + (f"; owner: {_OWNERS[owner[1]]}" if owner else "")
        low = float((m["over"] or m["low"]).replace(",", ""))
        status = re.search(r"F\s*S\s*:\s*(\w+)", after)
        out.append(Disclosure(
            regime="us_house_ptr", filing_id=filing.doc_id,
            filer_id=f"house:{filing.district}:{filing.name}".lower(), line_no=line_no, filing_url=url,
            filer_type="official", filer_name=filing.name, filer_role=role, jurisdiction="US",
            issuer=re.sub(r"^(?:SP|JT|DC) ", "", " ".join(lead.split()))[:120], symbol=tickers[-1].replace("/", "."),
            side="buy" if m["side"] == "P" else "sell",
            transaction_date=datetime.strptime(m["traded"], "%m/%d/%Y").date(), filed_at=filed_at,
            ingested_at=ingested_at, currency="USD", value_is_range=True, value_low=low,
            value_high=None if m["over"] else float(m["high"].replace(",", "")),
            amended=bool(status and status[1].lower().startswith("amend")), raw_ref=filing.doc_id,
        ))
    return out


class HousePtrSource:
    """Reads every PTR filed since a date once, then answers per symbol."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        cache_dir: Path | None = None,
        pause_seconds: float = 0.25,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        extract: Callable[[bytes], str] = pdf_text,
    ) -> None:
        self._client = client or httpx.Client(timeout=30.0)
        self._cache_dir = cache_dir
        self._pause = pause_seconds
        self._sleep = sleep
        self._now = now
        self._extract = extract
        self._loaded: dict[date, list[Disclosure]] = {}
        self._failed: SourceError | None = None

    def _get(self, url: str) -> bytes:
        self._sleep(self._pause)
        try:
            resp = self._client.get(url, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"House request failed: {url}: {e}") from e
        if len(resp.content) > MAX_BYTES:
            raise SourceError(f"House document is larger than expected: {url}")
        return resp.content

    def _report(self, filing: Filing) -> list[Disclosure]:
        url = PTR_URL.format(year=filing.year, doc_id=filing.doc_id)
        kept = self._cache_dir / f"{filing.doc_id}.pdf" if self._cache_dir else None
        if kept and kept.is_file():
            raw = kept.read_bytes()
        else:
            raw = self._get(url)
            if kept:
                try:
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    partial = kept.with_suffix(".part")
                    partial.write_bytes(raw)
                    partial.replace(kept)
                except OSError as e:
                    log.warning("disclosures.house.cache_failed", doc_id=filing.doc_id, error=str(e))
        try:
            text = self._extract(raw)
        except Exception as e:  # a PDF from outside can fail in many ways; one report must not stop the scan
            log.warning("disclosures.house.unreadable", doc_id=filing.doc_id, error=str(e))
            return []
        if "Transaction" not in text:
            log.warning("disclosures.house.no_text", doc_id=filing.doc_id, filer=filing.name, url=url)
            return []
        return parse_ptr_text(text, filing, url=url, ingested_at=self._now())

    def _load(self, since: date) -> list[Disclosure]:
        out: list[Disclosure] = []
        for year in range(since.year, self._now().year + 1):
            for filing in parse_index(self._get(INDEX_URL.format(year=year))):
                if filing.filed < since:
                    continue
                try:
                    out.extend(self._report(filing))
                except SourceError as e:
                    log.warning("disclosures.house.filing_skipped", doc_id=filing.doc_id, error=str(e))
        return out

    def fetch(self, symbol: str, *, since: date) -> list[Disclosure]:
        if self._failed:
            raise self._failed
        if since not in self._loaded:
            try:
                self._loaded[since] = self._load(since)
            except SourceError as e:
                self._failed = e
                raise
        return [d for d in self._loaded[since] if d.symbol == symbol.upper()]
