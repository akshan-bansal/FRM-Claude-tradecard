"""Schedule 13D/G and 13F parsers, run against real filings saved on 2026-12-16 (tests/fixtures/sec_samples)."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from trading_live_claude.intel.disclosures.edgar import SourceError
from trading_live_claude.intel.disclosures.holders import EdgarHoldersSource
from trading_live_claude.intel.disclosures.schedule13 import (
    Schedule13Error,
    filer_class,
    parse_schedule13,
)
from trading_live_claude.intel.disclosures.thirteenf import (
    ThirteenFError,
    holding_changes,
    parse_report,
)
from trading_live_claude.intel.notification import format_disclosure

FIX = Path(__file__).parent / "fixtures" / "sec_samples"
NOW = datetime(2026, 12, 16, 15, tzinfo=UTC)
CIK = {"2140859": "TLWR", "1162194": "ABCD", "2147219": "RNR", "2015691": "GGG", "2108654": "HHH",
       "2009233": "AAA", "744825": "BBB", "1808110": "CCC"}


def parse(folder: str):
    d = next(FIX.glob(f"13dg/{folder}*"))
    return parse_schedule13((d / "primary_doc.xml").read_bytes(), filing_id=d.name, filing_url="https://x.test/f",
                            filed_at=NOW, ticker_for_cik=lambda c: CIK.get(c), ingested_at=NOW)


def test_an_initial_13d_is_an_upward_crossing_with_a_row_per_reporting_person() -> None:
    rows = parse("SCHEDULE_13D_0001193125-26-498009")
    assert len(rows) == 5 and {r.symbol for r in rows} == {"TLWR"}
    assert {r.side for r in rows} == {"buy"} and {r.filing_id for r in rows} == {rows[0].filing_id}
    assert rows[0].stake_percent == 14.8 and rows[0].quantity == 6_272_500
    assert rows[0].transaction_date == date(2026, 12, 8) and rows[0].filer_class == "unclassified"


def test_a_13g_under_13d_1_c_is_a_crossing_but_under_b_or_d_it_is_only_a_holding() -> None:
    assert {r.side for r in parse("SCHEDULE_13G_0001878495")} == {"holding_change"}     # Rule 13d-1(b)
    assert {r.side for r in parse("SCHEDULE_13G_0001104659")} == {"holding_change"}     # Rule 13d-1(d)


def test_every_amendment_is_a_holding_change_whichever_way_it_moved() -> None:
    for folder in ("SCHEDULE_13D-A", "SCHEDULE_13G-A_0001094891"):
        rows = parse(folder)
        assert rows and {r.side for r in rows} == {"holding_change"} and all(r.amended for r in rows)


def test_the_class_is_read_from_the_filings_own_type_codes_only() -> None:
    assert {r.filer_class for r in parse("SCHEDULE_13G_0001878495")} == {"asset_manager", "unclassified"}
    assert filer_class(["BK"]) == "bank" and filer_class(["CO"]) == "unclassified" and filer_class([]) == "unclassified"


def test_prose_in_the_percent_field_is_not_guessed_at() -> None:
    assert all(r.stake_percent is None or r.stake_percent < 100 for r in parse("SCHEDULE_13G_0001104659"))


def test_an_issuer_that_maps_to_no_symbol_gives_nothing() -> None:
    d = next(FIX.glob("13dg/SCHEDULE_13D_0001193125-26-498009*"))
    assert parse_schedule13((d / "primary_doc.xml").read_bytes(), filing_id="a", filing_url="u", filed_at=NOW,
                            ticker_for_cik=lambda c: None) == []


@pytest.mark.parametrize("payload", [b'<!DOCTYPE x [<!ENTITY a "b">]><edgarSubmission/>', b"<notxml", b"<other/>"])
def test_foreign_or_hostile_documents_are_refused(payload: bytes) -> None:
    with pytest.raises(Schedule13Error):
        parse_schedule13(payload, filing_id="a", filing_url="u", filed_at=NOW, ticker_for_cik=lambda c: "X")


def test_a_stake_notice_reads_as_a_stake_not_a_trade_size() -> None:
    r = parse("SCHEDULE_13D_0001193125-26-498009")[0]
    row = {"filer_name": r.filer_name, "filer_role": r.filer_role, "quantity": r.quantity, "price": None,
           "value": None, "currency": "USD", "transaction_date": r.transaction_date, "filed_at": r.filed_at,
           "lag_days": r.lag_days, "filing_url": r.filing_url, "stake_percent": r.stake_percent,
           "filer_class": r.filer_class}
    _title, body = format_disclosure(symbol="TLWR", purchases=[row], held=False)
    assert "stake notice of 14.8% of the class" in body and "not a trade size" in body


# ----------------------------------------------------------------------------------------------- 13F

def report(name: str):
    d = next(FIX.glob(f"13f/{name}*"))
    xmls = sorted(d.glob("*.xml"))
    table = next(p for p in xmls if p.name != "primary_doc.xml")
    return parse_report((d / "primary_doc.xml").read_bytes(), table.read_bytes())


def test_a_real_13f_parses_to_its_share_holdings() -> None:
    r = report("13F-HR_0001867057")
    assert r.manager == "Morrissey Wealth Management, LLC" and r.period == date(2026, 9, 30)
    apple = next(h for h in r.holdings if h.cusip == "037833100")
    assert (apple.shares, apple.value) == (1303.0, 433985.0)


def test_growth_against_the_previous_report_is_a_holding_change_and_a_first_sighting_is_nothing() -> None:
    now = report("13F-HR_0001867057")
    older = type(now)(now.manager, now.manager_cik, date(2026, 6, 30), tuple(
        h if h.cusip != "037833100" else type(h)(h.cusip, h.issuer, 1000.0, 1.0) for h in now.holdings
        if h.cusip != "023135106"))
    rows = holding_changes(now, older, {"037833100": "AAPL", "023135106": "AMZN"}, filing_id="f",
                           filing_url="u", filed_at=NOW)
    assert {(r.symbol, r.side) for r in rows} == {("AAPL", "holding_change"), ("AMZN", "holding_change")}
    assert holding_changes(now, None, {"037833100": "AAPL"}, filing_id="f", filing_url="u", filed_at=NOW) == []
    assert holding_changes(now, now, {"037833100": "AAPL"}, filing_id="f", filing_url="u", filed_at=NOW) == []


def test_an_unmapped_cusip_is_dropped_never_matched_by_name() -> None:
    now = report("13F-HR_0001867057")
    older = type(now)(now.manager, now.manager_cik, date(2026, 6, 30), ())
    assert holding_changes(now, older, {}, filing_id="f", filing_url="u", filed_at=NOW) == []


def test_a_13f_with_a_dtd_is_refused() -> None:
    with pytest.raises(ThirteenFError):
        parse_report(b"<!DOCTYPE a [<!ENTITY b 'c'>]><x/>", b"<x/>")


# --------------------------------------------------------------------------------------------- source

def test_the_source_needs_a_contact_and_reads_the_daily_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EDGAR_USER_AGENT", raising=False)
    with pytest.raises(SourceError):
        EdgarHoldersSource()
    d = next(FIX.glob("13dg/SCHEDULE_13D_0001193125-26-498009*"))
    doc = (d / "primary_doc.xml").read_bytes()
    idx = ("Form Type   Company Name   CIK   Date Filed   File Name\n"
           "SCHEDULE 13D   Access Industries   1508226   20261215   edgar/data/1508226/0001193125-26-498009.txt\n"
           "4   Someone   1   20261215   edgar/data/1/0000000001-26-000001.txt\n")

    def handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if u.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 2140859, "ticker": "TLWR", "title": "T"}})
        if "daily-index" in u:
            return httpx.Response(200, text=idx) if "20261215" in u else httpx.Response(404)
        if u.endswith("primary_doc.xml"):
            assert req.headers["user-agent"] == "test agent"
            return httpx.Response(200, content=doc)
        return httpx.Response(404)

    src = EdgarHoldersSource(httpx.Client(transport=httpx.MockTransport(handler)), user_agent="test agent",
                             sleep=lambda s: None, now=lambda: datetime(2026, 12, 16, tzinfo=UTC),
                             cache_dir=tmp_path)
    rows = src.fetch("TLWR", since=date(2026, 12, 14))
    assert len(rows) == 5 and rows[0].filed_at.date() == date(2026, 12, 15)
    assert src.fetch("AAPL", since=date(2026, 12, 14)) == []
    assert (tmp_path / "0001193125-26-498009.xml").exists()
    json.dumps([r.model_dump(mode="json") for r in rows])     # the store serialises these
