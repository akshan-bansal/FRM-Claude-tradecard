"""EDGAR source for Schedule 13D/G: every filing of the days since a date, answered per symbol.

Discovery is the daily form index (``daily-index/<year>/QTR<q>/form.<date>.idx``), which lists a day's
filings by form type with the *filer's* CIK. The subject company is only inside the document, so each filing
is fetched, its issuer CIK is mapped to a ticker through ``company_tickers.json``, and one that maps to
several tickers (share classes) or none is skipped and logged: the document names a CIK, not a class.

The index has no time of day, so ``filed_at`` is the end of the filing date, which can make the desk look
later than it was, never earlier. A scan reads at most ``max_filings`` documents and warns when it stops.
The day-index layout was exercised by ``scripts/fetch_sec_samples.py`` on 2026-12-16 and nothing here has
been run end to end through ``disclosures-scan``.
"""
from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx

from ...logging_setup import get_logger
from .edgar import ARCHIVE_URL, TICKERS_URL, USER_AGENT_ENV_VAR, SourceError
from .models import Disclosure
from .schedule13 import Schedule13Error, parse_schedule13

log = get_logger(__name__)

DAILY_INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{q}/form.{day:%Y%m%d}.idx"
FORMS = frozenset({"SCHEDULE 13D", "SCHEDULE 13D/A", "SCHEDULE 13G", "SCHEDULE 13G/A"})
_ROW = re.compile(r"^(?P<form>.+?)\s{2,}.*?\s(?P<cik>\d+)\s+(?P<filed>\d{8})\s+edgar/data/\d+/(?P<acc>\d{10}-\d\d-\d{6})\.txt\s*$")
_ACCESSION = re.compile(r"[0-9-]+")


class EdgarHoldersSource:
    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        user_agent: str | None = None,
        pause_seconds: float = 0.12,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        cache_dir: Path | None = None,
        max_filings: int = 2000,
    ) -> None:
        agent = (user_agent or os.environ.get(USER_AGENT_ENV_VAR, "")).strip()
        if not agent:
            raise SourceError(f"set {USER_AGENT_ENV_VAR} to a descriptive User-Agent with a contact before reading EDGAR")
        self._client = client or httpx.Client(timeout=30.0)
        self._headers = {"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}
        self._pause, self._sleep, self._now = pause_seconds, sleep, now
        self._cache_dir, self._max = cache_dir, max_filings
        self._tickers: dict[str, list[str]] | None = None
        self._loaded: dict[date, list[Disclosure]] = {}
        self._failed: SourceError | None = None

    def _get(self, url: str, *, missing_ok: bool = False) -> httpx.Response | None:
        self._sleep(self._pause)
        try:
            resp = self._client.get(url, headers=self._headers)
            if missing_ok and resp.status_code == 404:
                return None
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise SourceError(f"EDGAR request failed: {url}: {e}") from e
        return resp

    def _ticker_for_cik(self, cik: str) -> str | None:
        if self._tickers is None:
            data = self._get(TICKERS_URL)
            assert data is not None
            by_cik: dict[str, list[str]] = defaultdict(list)
            for r in data.json().values():
                by_cik[str(int(r["cik_str"]))].append(str(r["ticker"]).upper())
            self._tickers = by_cik
        found = self._tickers.get(cik.lstrip("0"), [])
        if len(found) != 1:
            if found:
                log.info("disclosures.holders.ambiguous_issuer", issuer_cik=cik, tickers=found)
            return None
        return found[0]

    def _keep_raw(self, accession: str, xml: bytes) -> None:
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
            log.warning("disclosures.holders.cache_failed", accession=accession, error=str(e))

    def _day_filings(self, day: date) -> list[tuple[str, str, str]]:
        q = (day.month - 1) // 3 + 1
        resp = self._get(DAILY_INDEX_URL.format(year=day.year, q=q, day=day), missing_ok=True)
        if resp is None:      # a weekend or holiday has no index
            return []
        out = []
        for line in resp.text.splitlines():
            m = _ROW.match(line)
            if m and m["form"].strip() in FORMS:
                out.append((m["cik"], m["acc"], m["filed"]))
        return out

    def _load(self, since: date) -> list[Disclosure]:
        out: list[Disclosure] = []
        ingested, read = self._now(), 0
        day = ingested.date()
        while day >= since:
            for cik, acc, filed in self._day_filings(day):
                if read >= self._max:
                    log.warning("disclosures.holders.capped", max_filings=self._max, stopped_on=day.isoformat())
                    return out
                read += 1
                url = ARCHIVE_URL.format(cik=cik, accession_nodash=acc.replace("-", ""), document="primary_doc.xml")
                filed_date = datetime.strptime(filed, "%Y%m%d").date()
                filed_at = datetime(filed_date.year, filed_date.month, filed_date.day, 23, 59, 59, tzinfo=UTC)
                try:
                    resp = self._get(url, missing_ok=True)
                    if resp is None:
                        continue
                    self._keep_raw(acc, resp.content)
                    out.extend(parse_schedule13(resp.content, filing_id=acc, filing_url=url, filed_at=filed_at,
                                                ticker_for_cik=self._ticker_for_cik, ingested_at=ingested))
                except (SourceError, Schedule13Error) as e:
                    log.warning("disclosures.holders.filing_skipped", accession=acc, error=str(e))
            day -= timedelta(days=1)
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
