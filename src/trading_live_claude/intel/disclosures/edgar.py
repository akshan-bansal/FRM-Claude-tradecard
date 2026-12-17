"""EDGAR source for Form 4: one issuer's recent insider transactions.

The endpoints and field names below (company_tickers.json, the per-issuer submissions JSON, the Archives
path, ``acceptanceDateTime``) were written from the SEC's published conventions. A live scan on 2026-12-16
read AAPL Form 4 filings through them; only sales came back, and no row has been hand-checked against its
filing. The tests use a fake transport shaped to what is assumed.

SEC fair-access needs a descriptive ``User-Agent`` with a contact. This client refuses to run without
``EDGAR_USER_AGENT`` set, rather than send a request that does not identify who is asking. The contact
belongs in the operator's environment, never in the repository.
"""
from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from ...logging_setup import get_logger
from .form4 import Form4Error, parse_form4
from .models import Disclosure

log = get_logger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/{document}"
USER_AGENT_ENV_VAR = "EDGAR_USER_AGENT"
FORM4_FORMS = frozenset({"4", "4/A"})
_ACCESSION = re.compile(r"[0-9-]+")     # it names a cache file, so nothing else is accepted


class SourceError(RuntimeError):
    """The source could not serve a symbol. The runner records it and carries on with the others."""


def _filed_at(recent: dict[str, Any], i: int) -> datetime:
    """When the filing became knowable. The acceptance time if given; otherwise the end of the filing
    date, which can only make the desk look later than it was, never earlier."""
    accepted = (recent.get("acceptanceDateTime") or [])
    if i < len(accepted) and accepted[i]:
        try:
            return datetime.fromisoformat(str(accepted[i]).replace("Z", "+00:00")).astimezone(UTC)
        except ValueError:
            pass
    filing_date = date.fromisoformat(str(recent["filingDate"][i]))
    return datetime(filing_date.year, filing_date.month, filing_date.day, 23, 59, 59, tzinfo=UTC)


class EdgarForm4Source:
    """Fetches and parses recent Form 4 filings for a US ticker."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        user_agent: str | None = None,
        pause_seconds: float = 0.12,     # SEC fair access is 10 requests a second
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        cache_dir: Path | None = None,
    ) -> None:
        agent = (user_agent or os.environ.get(USER_AGENT_ENV_VAR, "")).strip()
        if not agent:
            raise SourceError(f"set {USER_AGENT_ENV_VAR} to a descriptive User-Agent with a contact before "
                              "reading EDGAR")
        self._client = client or httpx.Client(timeout=20.0)
        self._headers = {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}
        self._pause = pause_seconds
        self._sleep = sleep
        self._now = now
        self._cache_dir = cache_dir
        self._cik_by_ticker: dict[str, int] | None = None

    def _get(self, url: str) -> httpx.Response:
        self._sleep(self._pause)
        try:
            resp = self._client.get(url, headers=self._headers)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"EDGAR request failed: {url}: {e}") from e
        return resp

    def _keep_raw(self, accession: str, xml: bytes) -> None:
        """Keep the filing as fetched, so an alert can be re-derived from the record alone. An accession
        number's document does not change (an amendment gets its own), so a kept file is left as it is.
        A cache that cannot be written is logged and the scan carries on."""
        if self._cache_dir is None or not _ACCESSION.fullmatch(accession):
            return
        path = self._cache_dir / f"{accession}.xml"
        if path.exists():
            return
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            partial.write_bytes(xml)
            partial.replace(path)
        except OSError as e:
            log.warning("disclosures.edgar.cache_failed", accession=accession, error=str(e))

    def _cik(self, ticker: str) -> int | None:
        if self._cik_by_ticker is None:
            data = self._get(TICKERS_URL).json()
            self._cik_by_ticker = {str(r.get("ticker", "")).upper(): int(r["cik_str"]) for r in data.values()}
        return self._cik_by_ticker.get(ticker.upper())

    def fetch(self, symbol: str, *, since: date) -> list[Disclosure]:
        cik = self._cik(symbol)
        if cik is None:
            log.info("disclosures.edgar.unmapped", symbol=symbol)
            return []
        recent = self._get(SUBMISSIONS_URL.format(cik=cik)).json().get("filings", {}).get("recent", {})
        out: list[Disclosure] = []
        ingested = self._now()
        for i, form in enumerate(recent.get("form", [])):
            if form not in FORM4_FORMS or date.fromisoformat(str(recent["filingDate"][i])) < since:
                continue
            accession = str(recent["accessionNumber"][i])
            document = str(recent["primaryDocument"][i]).rsplit("/", 1)[-1]   # the raw XML, not the rendered page
            url = ARCHIVE_URL.format(cik=cik, accession_nodash=accession.replace("-", ""), document=document)
            try:
                xml = self._get(url).content
                self._keep_raw(accession, xml)
                out.extend(parse_form4(xml, filing_id=accession, filing_url=url,
                                       filed_at=_filed_at(recent, i), ingested_at=ingested))
            except (SourceError, Form4Error) as e:
                log.warning("disclosures.edgar.filing_skipped", symbol=symbol, accession=accession, error=str(e))
        return out


def default_since(days: int, now: datetime | None = None) -> date:
    return ((now or datetime.now(UTC)) - timedelta(days=days)).date()
