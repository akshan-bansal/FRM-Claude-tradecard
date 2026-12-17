"""Influential-buyer alerts, phase 0: US Form 4 and fund look-through (INFLUENTIAL_BUYER_ALERTS_SCOPE.md).

The Form 4 documents here are HAND-BUILT to the ownershipDocument schema as the SEC documents it. They are
not recorded from EDGAR: the build session could not reach sec.gov. Until a few real filings have been run
through the parser, treat a green test as "the code does what the spec says", not "EDGAR looks like this".
"""
from __future__ import annotations

import ast
import inspect
import io
import json
import os
import re
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from trading_live_claude.audit.ledger import LEDGER_EVENTS, Ledger, verify_chain
from trading_live_claude.cli import app
from trading_live_claude.config import get_settings
from trading_live_claude.intel.disclosures import policy as policy_mod
from trading_live_claude.intel.disclosures.edgar import EdgarForm4Source, SourceError
from trading_live_claude.intel.disclosures.form4 import Form4Error, parse_form4
from trading_live_claude.intel.disclosures.house import Filing, HousePtrSource, parse_ptr_text
from trading_live_claude.intel.disclosures.lookthrough import (
    FundWeights,
    import_holdings,
    load_weights,
    qualifies,
    weights_dir,
)
from trading_live_claude.intel.disclosures.models import Disclosure
from trading_live_claude.intel.disclosures.policy import (
    PolicyConfig,
    Scope,
    evaluate,
    independent_buyers,
)
from trading_live_claude.intel.disclosures.runner import (
    CombinedSource,
    candidates,
    same_purchase,
    scan_once,
)
from trading_live_claude.intel.disclosures.schedule import watch
from trading_live_claude.intel.disclosures.store import DisclosureStore
from trading_live_claude.intel.notification import format_disclosure
from trading_live_claude.monitor.alerter import AlertConfig, Alerter

NOW = datetime(2026, 12, 16, 15, 0, tzinfo=UTC)


# ------------------------------------------------------------------------------------------ builders

def form4_xml(*, symbol: str = "AAPL", owners: tuple[tuple[str, str], ...] = (("0001111", "Jane Doe"),),
              txns: tuple[tuple[str, str, float, float], ...] = (("2026-12-10", "P", 1000, 50.0),),
              doc_type: str = "4", title: str = "CEO") -> str:
    owner_xml = "".join(
        f"<reportingOwner><reportingOwnerId><rptOwnerCik>{cik}</rptOwnerCik><rptOwnerName>{name}</rptOwnerName>"
        f"</reportingOwnerId><reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>1</isOfficer>"
        f"<officerTitle>{title}</officerTitle><isTenPercentOwner>0</isTenPercentOwner></reportingOwnerRelationship>"
        f"</reportingOwner>" for cik, name in owners)
    txn_xml = "".join(
        f"<nonDerivativeTransaction><securityTitle><value>Common Stock</value></securityTitle>"
        f"<transactionDate><value>{d}</value></transactionDate>"
        f"<transactionCoding><transactionFormType>4</transactionFormType><transactionCode>{code}</transactionCode>"
        f"</transactionCoding><transactionAmounts><transactionShares><value>{qty}</value></transactionShares>"
        f"<transactionPricePerShare><value>{price}</value></transactionPricePerShare></transactionAmounts>"
        f"</nonDerivativeTransaction>" for d, code, qty, price in txns)
    return (f"<?xml version=\"1.0\"?><ownershipDocument><schemaVersion>X0508</schemaVersion>"
            f"<documentType>{doc_type}</documentType><periodOfReport>2026-12-10</periodOfReport>"
            f"<issuer><issuerCik>0000320193</issuerCik><issuerName>Example Corp</issuerName>"
            f"<issuerTradingSymbol>{symbol}</issuerTradingSymbol></issuer>{owner_xml}"
            f"<nonDerivativeTable>{txn_xml}</nonDerivativeTable></ownershipDocument>")


def disc(*, symbol: str = "AAPL", filer: str = "1", side: str = "buy", tx: date = date(2026, 12, 10),
         filed: datetime = NOW - timedelta(days=1), qty: float | None = 1000, price: float | None = 50.0,
         filing: str = "0001-26-000001", line: int = 0, amended: bool = False, name: str = "Jane Doe",
         value: float | None = ..., currency: str = "USD") -> Disclosure:    # type: ignore[assignment]
    if value is ...:
        value = qty * price if qty is not None and price is not None else None
    return Disclosure(
        regime="us_form4", filing_id=filing, filer_id=filer, line_no=line, filing_url=f"https://example.test/{filing}",
        filer_type="insider", filer_name=name, filer_role="Director, Officer (CEO)", jurisdiction="US",
        issuer="Example Corp", symbol=symbol, side=side, transaction_date=tx, filed_at=filed, ingested_at=NOW,
        quantity=qty, price=price, value=value, currency=currency, amended=amended, raw_ref=filing,
    )


def scope(*, held: tuple[str, ...] = (), universe: tuple[str, ...] = ("AAPL",), muted: tuple[str, ...] = (),
          funds: dict[str, FundWeights] | None = None) -> Scope:
    return Scope(held=frozenset(held), universe=frozenset(universe), muted=frozenset(muted), funds=funds or {})


def vfund(**weights: float) -> FundWeights:
    return FundWeights(fund="VOO", as_of=date(2026, 12, 1), weights=weights or {"AAPL": 0.07, "MSFT": 0.06, "XYZ": 0.001})


class Rec(Alerter):
    def __init__(self) -> None:
        super().__init__(AlertConfig())
        self.sent: list[tuple[str, str]] = []

    def send(self, title: str, body: str) -> None:
        self.sent.append((title, body))


class Boom(Alerter):
    def __init__(self) -> None:
        super().__init__(AlertConfig())

    def send(self, title: str, body: str) -> None:
        raise RuntimeError("channel down")


class FakeSource:
    def __init__(self, data: dict[str, list[Disclosure]], fail: tuple[str, ...] = ()) -> None:
        self.data, self.fail, self.asked = data, fail, []

    def fetch(self, symbol: str, *, since: Any) -> list[Disclosure]:
        self.asked.append(symbol)
        if symbol in self.fail:
            raise SourceError(f"{symbol} unavailable")
        return list(self.data.get(symbol, []))


@pytest.fixture
def store(tmp_path: Path):
    s = DisclosureStore(tmp_path / "state")
    yield s
    s.close()


def configured(monkeypatch: pytest.MonkeyPatch, **env: str):
    base = {"DEFAULT_SYMBOLS": "AAPL", "AUTONOMOUS_SYMBOLS": "AAPL", "DISCLOSURE_ALERTS": "true"}
    for k, v in {**base, **env}.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    return get_settings()


# ------------------------------------------------------------------------------------------- parsing

def test_a_purchase_and_a_sale_are_kept_and_other_codes_are_not() -> None:
    xml = form4_xml(txns=(("2026-12-10", "P", 1000, 50.0), ("2026-12-10", "S", 200, 51.0),
                          ("2026-12-10", "A", 5000, 0.0), ("2026-12-10", "M", 100, 10.0), ("2026-12-10", "F", 90, 50.0)))
    rows = parse_form4(xml, filing_id="0001-26-000001", filing_url="u", filed_at=NOW)
    assert [(r.side, r.quantity, r.price) for r in rows] == [("buy", 1000.0, 50.0), ("sell", 200.0, 51.0)]
    assert rows[0].value == 50_000.0 and rows[0].filer_role == "Director, Officer (CEO)"
    assert rows[0].symbol == "AAPL" and rows[0].currency == "USD" and not rows[0].amended


def test_an_amendment_is_flagged_and_a_form_3_is_not_a_transaction_report() -> None:
    assert parse_form4(form4_xml(doc_type="4/A"), filing_id="a", filing_url="u", filed_at=NOW)[0].amended
    assert parse_form4(form4_xml(doc_type="3"), filing_id="a", filing_url="u", filed_at=NOW) == []


def test_joint_filers_are_separate_rows_with_distinct_keys() -> None:
    xml = form4_xml(owners=(("0001111", "Jane Doe"), ("0002222", "John Roe")))
    rows = parse_form4(xml, filing_id="f", filing_url="u", filed_at=NOW)
    assert len(rows) == 2 and len({r.key for r in rows}) == 2


RECORDED = json.loads((Path(__file__).parent / "fixtures" / "form4_recorded.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("filing", RECORDED, ids=lambda f: f["url"].split("/")[-2])
def test_recorded_edgar_filings_parse_as_they_were_read_by_hand(filing: dict[str, Any]) -> None:
    rows = parse_form4(filing["xml"], filing_id="f", filing_url=filing["url"], filed_at=NOW)
    if filing["symbol"] == "N/A":
        assert rows == [], "an unlisted issuer has no symbol to alert on"
        return
    assert {(r.symbol, r.side) for r in rows} == {(filing["symbol"], "buy")}
    assert len(rows) == filing["owners"] * len(filing["lines"])
    seen = sorted({(r.transaction_date.isoformat(), r.quantity, r.price) for r in rows})
    assert seen == sorted(tuple(line) for line in filing["lines"])


def test_a_joint_filing_is_one_purchase_and_one_buyer() -> None:
    joint = next(f for f in RECORDED if f["owners"] == 3)
    rows = parse_form4(joint["xml"], filing_id="f", filing_url="u", filed_at=NOW)
    assert independent_buyers(rows) == 1
    (line,) = same_purchase(rows)
    assert "Petruzzi Alessandro" in line["filer_name"] and "Cherubini Marco" in line["filer_name"]
    solo = [disc(filer=cik, symbol="NKLR").model_copy(update={"filing_id": cik}) for cik in ("0002093188", "9")]
    assert independent_buyers([*rows, *solo]) == 2, "one of the joint owners filing alone is not another buyer"


@pytest.mark.parametrize("payload", [
    '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "boom">]><ownershipDocument/>',
    '<!ENTITY a "x"><ownershipDocument/>',
])
def test_a_document_declaring_a_dtd_or_entity_is_refused(payload: str) -> None:
    with pytest.raises(Form4Error, match="refused"):
        parse_form4(payload, filing_id="f", filing_url="u", filed_at=NOW)


@pytest.mark.parametrize("payload", ["<not-closed>", "<other/>"])
def test_malformed_or_foreign_documents_raise_a_form4_error(payload: str) -> None:
    with pytest.raises(Form4Error):
        parse_form4(payload, filing_id="f", filing_url="u", filed_at=NOW)


def test_a_filing_with_no_trading_symbol_yields_nothing() -> None:
    assert parse_form4(form4_xml(symbol=""), filing_id="f", filing_url="u", filed_at=NOW) == []


def test_timestamps_must_carry_a_timezone() -> None:
    with pytest.raises(ValueError):
        disc(filed=datetime(2026, 12, 15, 12, 0))


def test_a_range_is_compared_on_its_lower_bound() -> None:
    d = disc(value=None).model_copy(update={"value_is_range": True, "value_low": 15_000.0, "value_high": 50_000.0})
    assert d.comparable_value() == 15_000.0


# ----------------------------------------------------------------------------------------- the store

def test_a_line_read_twice_is_stored_once_and_returned_once(store: DisclosureStore) -> None:
    d = disc()
    assert store.add_many([d]) == [d]
    assert store.add_many([d]) == []


def test_the_window_is_on_filing_time_never_on_the_trade_date(store: DisclosureStore) -> None:
    """The lookahead guard: a trade is placed in time by when it became public, not when it happened."""
    old_trade_filed_now = disc(filer="1", tx=NOW.date() - timedelta(days=90), filed=NOW - timedelta(days=2), filing="a")
    recent_trade_filed_long_ago = disc(filer="2", tx=NOW.date() - timedelta(days=1), filed=NOW - timedelta(days=60), filing="b")
    store.add_many([old_trade_filed_now, recent_trade_filed_long_ago])
    got = store.window("AAPL", "buy", until=NOW, days=30)
    assert [d.filer_id for d in got] == ["1"]


def test_no_windowing_code_reads_the_transaction_date() -> None:
    for fn in (DisclosureStore.window, policy_mod.evaluate):
        assert "transaction_date" not in inspect.getsource(fn)


def test_an_amendment_collapses_into_the_trade_it_amends(store: DisclosureStore) -> None:
    original = disc(filing="orig", filed=NOW - timedelta(days=5))
    amended = disc(filing="amend", filed=NOW - timedelta(days=2), amended=True, qty=1200)
    store.add_many([original, amended])
    got = store.window("AAPL", "buy", until=NOW, days=30)
    assert len(got) == 1 and got[0].filing_id == "amend"
    assert store.earlier_report_of(amended), "the original is already on record"


def test_alert_counters(store: DisclosureStore) -> None:
    assert store.last_alert("AAPL") is None and store.alerts_on(NOW.date()) == 0
    store.record_alert("AAPL", NOW)
    assert store.last_alert("AAPL") == NOW and store.alerts_on(NOW.date()) == 1


def test_pending_filings_come_back_once(store: DisclosureStore) -> None:
    d = disc()
    store.add_many([d])
    store.mark_pending([d])
    assert store.take_pending() == [d]
    assert store.take_pending() == []


# --------------------------------------------------------------------------------------- look-through

def test_a_top_holding_qualifies_whatever_the_size() -> None:
    w = vfund()
    assert qualifies(disc(symbol="AAPL", qty=1, price=1.0), w, top_n=2, min_value=250_000) == "top_holding"


def test_a_large_purchase_in_a_lesser_holding_qualifies_but_only_strictly_above_the_floor() -> None:
    w = vfund()
    assert qualifies(disc(symbol="XYZ", qty=5000, price=50.01), w, top_n=2, min_value=250_000) == "large_purchase"
    assert qualifies(disc(symbol="XYZ", qty=5000, price=50.0), w, top_n=2, min_value=250_000) is None


def test_an_unvalued_filing_qualifies_only_by_weight() -> None:
    w = vfund()
    assert qualifies(disc(symbol="XYZ", qty=None, price=None), w, top_n=2, min_value=250_000) is None
    assert qualifies(disc(symbol="MSFT", qty=None, price=None), w, top_n=2, min_value=250_000) == "top_holding"


def test_a_symbol_the_fund_does_not_hold_never_qualifies() -> None:
    assert qualifies(disc(symbol="ZZZ", qty=10**6, price=100.0), vfund(), top_n=2, min_value=1.0) is None


def test_weights_files_load_and_a_bad_one_is_logged_not_raised(tmp_path: Path) -> None:
    root = weights_dir(tmp_path)
    root.mkdir(parents=True)
    (root / "VOO.json").write_text(json.dumps({"fund": "VOO", "as_of": "2026-12-01", "weights": {"aapl": 0.07}}))
    (root / "IWM.json").write_text("{not json")
    (root / "XLK.json").write_text(json.dumps({"fund": "XLK", "as_of": "2026-12-01", "weights": {"AAPL": 7.0}}))
    assert load_weights(tmp_path, "voo").weights == {"AAPL": 0.07}      # type: ignore[union-attr]
    assert load_weights(tmp_path, "IWM") is None and load_weights(tmp_path, "XLK") is None
    assert load_weights(tmp_path, "NOPE") is None


def test_stale_weights_are_flagged() -> None:
    w = vfund()
    assert w.is_stale(45, today=date(2027, 2, 1)) and not w.is_stale(45, today=date(2026, 12, 20))


# --------------------------------------------------------------------------------------------- policy

CFG = PolicyConfig(top_n=2, min_value=250_000.0, cooldown_hours=24.0, daily_cap=20)


def run_policy(store: DisclosureStore, new: list[Disclosure], sc: Scope, cfg: PolicyConfig = CFG):
    fresh = store.add_many(new)
    return evaluate(fresh, store, sc, cfg, NOW)


def test_a_symbol_outside_holdings_universe_and_funds_is_recorded_not_alerted(store: DisclosureStore) -> None:
    decisions, skipped = run_policy(store, [disc(symbol="ZZZ")], scope())
    assert decisions == [] and [s.reason for s in skipped] == ["out_of_scope"]


def test_held_and_watched_symbols_alert_with_their_own_trigger(store: DisclosureStore) -> None:
    decisions, _ = run_policy(store, [disc(symbol="AAPL", filing="a"), disc(symbol="MSFT", filing="b")],
                              scope(held=("MSFT",), universe=("AAPL",)))
    by = {d.symbol: d for d in decisions}
    assert by["MSFT"].held and "held" in by["MSFT"].triggers
    assert not by["AAPL"].held and "universe" in by["AAPL"].triggers


def test_a_fund_is_reached_through_a_top_holding_and_through_a_large_purchase_only(store: DisclosureStore) -> None:
    sc = scope(universe=("VOO",), funds={"VOO": vfund()})
    decisions, skipped = run_policy(store, [
        disc(symbol="AAPL", qty=1, price=1.0, filing="a"),                 # top holding, tiny
        disc(symbol="XYZ", qty=10_000, price=60.0, filing="b"),            # lesser holding, large
        disc(symbol="XYZ", qty=1, price=1.0, filing="c", filer="9"),       # lesser holding, tiny
    ], sc)
    by = {d.symbol: d for d in decisions}
    assert by["AAPL"].via_fund == "VOO" and by["AAPL"].weight == 0.07 and "lookthrough:top_holding" in by["AAPL"].triggers
    assert "lookthrough:large_purchase" in by["XYZ"].triggers
    assert len(by["XYZ"].purchases) == 1 and any(s.reason == "out_of_scope" for s in skipped)


def test_a_muted_symbol_is_never_alerted(store: DisclosureStore) -> None:
    decisions, skipped = run_policy(store, [disc()], scope(muted=("AAPL",)))
    assert decisions == [] and skipped[0].reason == "muted"


def test_a_sale_never_alerts_but_is_counted_as_context(store: DisclosureStore) -> None:
    sale = disc(side="sell", filing="s", filer="5")
    only_a_sale, _ = run_policy(store, [sale], scope())
    assert only_a_sale == []
    decisions, _ = run_policy(store, [disc(filing="p", filer="6")], scope())
    assert decisions[0].sales_in_window == 1


def test_three_distinct_filers_make_a_cluster(store: DisclosureStore) -> None:
    decisions, _ = run_policy(store, [disc(filer=str(i), filing=f"f{i}") for i in range(3)], scope())
    assert "cluster" in decisions[0].triggers and decisions[0].cluster_people == 3


def test_the_same_filer_twice_plus_one_other_is_not_a_cluster(store: DisclosureStore) -> None:
    rows = [disc(filer="1", filing="a"), disc(filer="1", filing="b", line=1), disc(filer="2", filing="c")]
    decisions, _ = run_policy(store, rows, scope())
    assert "cluster" not in decisions[0].triggers and len(decisions[0].purchases) == 3


def test_several_new_purchases_in_one_symbol_are_one_alert_led_by_the_largest(store: DisclosureStore) -> None:
    decisions, _ = run_policy(store, [disc(filer="1", filing="a", qty=100), disc(filer="2", filing="b", qty=9000)], scope())
    assert len(decisions) == 1 and decisions[0].primary.filer_id == "2" and len(decisions[0].purchases) == 2


def test_an_amendment_of_an_already_reported_trade_does_not_alert_again(store: DisclosureStore) -> None:
    store.add_many([disc(filing="orig", filed=NOW - timedelta(days=3))])
    decisions, skipped = run_policy(store, [disc(filing="amend", amended=True, qty=1100)], scope())
    assert decisions == [] and skipped[0].reason == "amendment_of_known_trade"


def test_an_amendment_with_no_earlier_report_alerts_and_says_amended(store: DisclosureStore) -> None:
    decisions, _ = run_policy(store, [disc(filing="amend", amended=True)], scope())
    assert decisions and decisions[0].primary.amended


def test_cooldown_suppresses_a_second_alert_and_zero_turns_it_off(store: DisclosureStore) -> None:
    store.record_alert("AAPL", NOW - timedelta(hours=2))
    decisions, skipped = run_policy(store, [disc()], scope())
    assert decisions == [] and skipped[0].reason == "cooldown"
    again, _ = evaluate([disc(filing="z", filer="7")], store, scope(), PolicyConfig(cooldown_hours=0.0), NOW)
    assert len(again) == 1, "a zero cooldown is off"


def test_the_daily_cap_keeps_the_strongest_first(store: DisclosureStore) -> None:
    cfg = PolicyConfig(daily_cap=1, cooldown_hours=0.0, top_n=2, min_value=250_000.0)
    rows = [disc(symbol="AAPL", filer=str(i), filing=f"c{i}") for i in range(3)] + [disc(symbol="MSFT", filer="9", filing="m", qty=10**6)]
    decisions, skipped = run_policy(store, rows, scope(universe=("AAPL", "MSFT")), cfg)
    assert [d.symbol for d in decisions] == ["AAPL"] and "cluster" in decisions[0].triggers
    assert any(s.reason == "capped" and s.disclosure.symbol == "MSFT" for s in skipped)


# ------------------------------------------------------------------------------------------ formatter

def rendered(**kw: Any) -> tuple[str, str]:
    d = disc()
    row = {"filer_name": d.filer_name, "filer_role": d.filer_role, "quantity": d.quantity, "price": d.price,
           "value": d.value, "currency": "USD", "transaction_date": d.transaction_date, "filed_at": d.filed_at,
           "lag_days": d.lag_days, "filing_url": d.filing_url, "amended": False}
    args = {"symbol": "AAPL", "purchases": [row], "held": False, **kw}
    return format_disclosure(**args)


def test_the_title_carries_the_fixed_tag_and_the_body_reports_without_advising() -> None:
    title, body = rendered(held=True, sales_in_window=2, cluster_people=3)
    assert title.startswith("DISCLOSURE  AAPL")
    assert "days later" in body and "https://example.test/" in body and "The desk holds AAPL" in body
    assert "It does not say why it was made" in body and "2 sale filings were also reported" in body
    text = f"{title}\n{body}"
    assert not re.search(r"\b(buy|sell|follow|signal|should|recommend|consider)\b", text, re.I)
    assert all(ord(c) < 0x2000 for c in text), "no emoji"


def test_a_fund_alert_says_whose_filing_it_is_and_flags_stale_weights() -> None:
    _, body = rendered(via_fund="VOO", weight=0.062, weights_as_of=date(2026, 10, 1), weights_stale=True)
    assert "Reached through VOO" in body and "6.2%" in body and "as of 2026-10-01" in body
    assert "not about VOO itself" in body and "older than the configured age" in body


def test_a_watched_name_is_not_called_held_and_a_long_list_is_truncated() -> None:
    d = disc()
    row = {"filer_name": "N", "filer_role": "", "quantity": None, "price": None, "value": None, "currency": "USD",
           "transaction_date": d.transaction_date, "filed_at": d.filed_at, "lag_days": 5, "filing_url": "u", "amended": True}
    _, body = format_disclosure(symbol="AAPL", purchases=[row] * 5, held=False)
    assert "watched by the desk and not held" in body and "and 2 more in this scan" in body
    assert "This is an amended filing" in body


# --------------------------------------------------------------------------------------- the scan

def test_a_scan_records_alerts_and_writes_a_verifiable_ledger_trail(monkeypatch: pytest.MonkeyPatch) -> None:
    st = configured(monkeypatch)
    alerter = Rec()
    src = FakeSource({"AAPL": [disc()]})
    res = scan_once(st, src, alerter, held=(), now=NOW)
    assert (res.observed, res.alerted, res.errors) == (1, 1, [])
    assert len(alerter.sent) == 1 and alerter.sent[0][0].startswith("DISCLOSURE")

    led = Ledger(Path(st.state_dir) / "ledger", stream="thesis", mode="shadow", shared=True)
    events = [r["event"] for r in led.rows()]
    assert events == ["DISCLOSURE_OBSERVED", "DISCLOSURE_ALERTED"]
    assert verify_chain(led.rows())[0]
    alerted = led.rows()[1]["payload"]
    assert alerted["via_fund"] is None and alerted["held"] is False and alerted["triggers"] == ["universe"]


def test_a_second_scan_of_the_same_filings_is_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    st = configured(monkeypatch)
    src, alerter = FakeSource({"AAPL": [disc()]}), Rec()
    scan_once(st, src, alerter, now=NOW)
    again = scan_once(st, src, alerter, now=NOW + timedelta(hours=1))
    assert (again.observed, again.alerted) == (0, 0) and len(alerter.sent) == 1


def test_one_symbol_failing_does_not_stop_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    st = configured(monkeypatch, DEFAULT_SYMBOLS="AAPL,MSFT", AUTONOMOUS_SYMBOLS="AAPL")
    res = scan_once(st, FakeSource({"MSFT": [disc(symbol="MSFT")]}, fail=("AAPL",)), Rec(), now=NOW)
    assert res.alerted == 1 and any("AAPL" in e for e in res.errors)


def test_an_alert_that_cannot_be_delivered_does_not_raise_and_is_retried_next_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    st = configured(monkeypatch)
    src = FakeSource({"AAPL": [disc()]})
    failed = scan_once(st, src, Boom(), now=NOW)
    assert failed.alerted == 0 and any("not delivered" in e for e in failed.errors)
    ok = Rec()
    retried = scan_once(st, src, ok, now=NOW + timedelta(hours=1))
    assert retried.alerted == 1 and len(ok.sent) == 1 and retried.observed == 0
    led = Ledger(Path(st.state_dir) / "ledger", stream="thesis", mode="shadow", shared=True)
    assert [r["event"] for r in led.rows()].count("DISCLOSURE_OBSERVED") == 1


def test_a_fund_is_covered_through_its_constituents_and_is_never_read_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    st = configured(monkeypatch, DEFAULT_SYMBOLS="VOO,SHOP.TO,XIC.TO", AUTONOMOUS_SYMBOLS="VOO")
    root = weights_dir(st.state_dir)
    root.mkdir(parents=True)
    (root / "VOO.json").write_text(json.dumps({"fund": "VOO", "as_of": "2026-12-01", "weights": {"AAPL": 0.07, "XYZ": 0.001}}))
    src = FakeSource({"AAPL": [disc(symbol="AAPL", qty=1, price=1.0)]})
    alerter = Rec()
    res = scan_once(st, src, alerter, now=NOW)
    assert sorted(src.asked) == ["AAPL", "XYZ"], "constituents are read, the fund and non-US names are not"
    assert res.alerted == 1 and "Reached through VOO" in alerter.sent[0][1]


def test_candidates_exclude_funds_muted_and_non_us_names() -> None:
    sc = Scope(held=frozenset({"TD.TO", "NVDA"}), universe=frozenset({"VOO", "MSFT", "BTC/USD", "/ES"}),
               muted=frozenset({"MSFT"}), funds={"VOO": vfund(AAPL=0.07)})
    assert candidates(sc) == ["AAPL", "NVDA"]


def test_an_out_of_scope_filing_is_observed_in_the_ledger_but_not_pushed(monkeypatch: pytest.MonkeyPatch) -> None:
    st = configured(monkeypatch)
    alerter = Rec()
    res = scan_once(st, FakeSource({"AAPL": [disc(symbol="ZZZ")]}), alerter, now=NOW)
    assert res.observed == 1 and res.alerted == 0 and res.skipped == {"out_of_scope": 1} and alerter.sent == []


# ------------------------------------------------------------------------------------------ EDGAR

def transport(handler_log: list[httpx.Request], *, fail_filing: str | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        handler_log.append(request)
        path = request.url.path
        if path.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Example"}})
        if "/submissions/" in path:
            return httpx.Response(200, json={"filings": {"recent": {
                "form": ["4", "8-K", "4/A", "4"],
                "accessionNumber": ["0001-26-000010", "0001-26-000011", "0001-26-000012", "0001-26-000013"],
                "filingDate": ["2026-12-14", "2026-12-14", "2026-12-15", "2026-01-02"],
                "acceptanceDateTime": ["2026-12-14T21:30:00.000Z", "", "", "2026-01-02T20:00:00.000Z"],
                "primaryDocument": ["xslF345X05/form4.xml", "a.htm", "xslF345X05/amend.xml", "xslF345X05/old.xml"],
            }}})
        if fail_filing and fail_filing in path:
            return httpx.Response(500)
        if path.endswith("form4.xml"):
            return httpx.Response(200, content=form4_xml().encode())
        if path.endswith("amend.xml"):
            return httpx.Response(200, content=form4_xml(doc_type="4/A").encode())
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def source(log: list[httpx.Request], **kw: Any) -> EdgarForm4Source:
    return EdgarForm4Source(httpx.Client(transport=transport(log, **kw)), user_agent="Test Desk test@example.invalid",
                            pause_seconds=0.0, now=lambda: NOW)


def test_edgar_refuses_to_run_without_a_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EDGAR_USER_AGENT", raising=False)
    with pytest.raises(SourceError, match="EDGAR_USER_AGENT"):
        EdgarForm4Source(httpx.Client(transport=transport([])), pause_seconds=0.0)


def test_edgar_reads_form_4s_strips_the_rendered_path_and_ignores_other_forms() -> None:
    log: list[httpx.Request] = []
    got = source(log).fetch("AAPL", since=date(2026, 12, 1))
    assert {d.filing_id for d in got} == {"0001-26-000010", "0001-26-000012"}
    assert any(d.amended for d in got)
    assert any(str(r.url).endswith("/320193/000126000010/form4.xml") for r in log)
    assert all(r.headers["User-Agent"].startswith("Test Desk") for r in log)
    assert not any("old.xml" in str(r.url) for r in log), "a filing before `since` is not fetched"


def test_filing_time_is_the_acceptance_time_else_the_end_of_the_filing_date() -> None:
    by = {d.filing_id: d for d in source([]).fetch("AAPL", since=date(2026, 12, 1))}
    assert by["0001-26-000010"].filed_at == datetime(2026, 12, 14, 21, 30, tzinfo=UTC)
    assert by["0001-26-000012"].filed_at == datetime(2026, 12, 15, 23, 59, 59, tzinfo=UTC)


def test_an_unknown_ticker_is_empty_and_a_failing_filing_is_skipped_not_fatal() -> None:
    assert source([]).fetch("NOPE", since=date(2026, 12, 1)) == []
    got = source([], fail_filing="amend.xml").fetch("AAPL", since=date(2026, 12, 1))
    assert {d.filing_id for d in got} == {"0001-26-000010"}


def test_the_raw_filing_is_kept_as_fetched_even_when_it_cannot_be_parsed(tmp_path: Path) -> None:
    def cached(log: list[httpx.Request], filing: bytes) -> EdgarForm4Source:
        inner = transport(log)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("amend.xml"):
                return httpx.Response(200, content=filing)
            return inner.handle_request(request)
        return EdgarForm4Source(httpx.Client(transport=httpx.MockTransport(handler)), user_agent="x y",
                                pause_seconds=0.0, cache_dir=tmp_path / "raw")

    got = cached([], b"not a form 4").fetch("AAPL", since=date(2026, 12, 1))
    assert {d.filing_id for d in got} == {"0001-26-000010"}
    assert (tmp_path / "raw" / "0001-26-000010.xml").read_bytes() == form4_xml().encode()
    assert (tmp_path / "raw" / "0001-26-000012.xml").read_bytes() == b"not a form 4"

    cached([], b"changed").fetch("AAPL", since=date(2026, 12, 1))
    assert (tmp_path / "raw" / "0001-26-000012.xml").read_bytes() == b"not a form 4", "a kept file is not rewritten"
    assert not list((tmp_path / "raw").glob("*.part"))


def test_a_cache_that_cannot_be_written_does_not_stop_the_scan(tmp_path: Path) -> None:
    blocked = tmp_path / "raw"
    blocked.write_text("a file where the directory should be")
    src = EdgarForm4Source(httpx.Client(transport=transport([])), user_agent="x y", pause_seconds=0.0,
                           cache_dir=blocked)
    assert len(src.fetch("AAPL", since=date(2026, 12, 1))) > 0


def test_a_failing_index_is_a_source_error() -> None:
    def boom(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(503)
    src = EdgarForm4Source(httpx.Client(transport=httpx.MockTransport(boom)), user_agent="x y", pause_seconds=0.0)
    with pytest.raises(SourceError):
        src.fetch("AAPL", since=date(2026, 12, 1))


# ---------------------------------------------------------------------- isolation, registry, command

def test_the_layer_cannot_reach_an_order() -> None:
    root = Path(inspect.getfile(policy_mod)).parent
    offenders: list[str] = []
    for py in root.glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            offenders += [f"{py.name}: {n}" for n in names if re.search(r"\b(execution|router|brokers)\b", n)]
    assert offenders == []


def test_the_two_events_are_registered_in_the_ledger_vocabulary() -> None:
    assert {"DISCLOSURE_OBSERVED", "DISCLOSURE_ALERTED"} <= LEDGER_EVENTS


def test_the_scan_command_refuses_while_off_and_without_a_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EDGAR_USER_AGENT", raising=False)
    monkeypatch.delenv("DISCLOSURE_ALERTS", raising=False)
    get_settings.cache_clear()
    assert CliRunner().invoke(app, ["disclosures-scan"]).exit_code == 2
    monkeypatch.setenv("DISCLOSURE_ALERTS", "true")
    get_settings.cache_clear()
    res = CliRunner().invoke(app, ["disclosures-scan"])
    assert res.exit_code == 2 and "EDGAR_USER_AGENT" in res.output


def test_the_alerts_are_off_by_default() -> None:
    assert get_settings().disclosure_alerts is False


def test_a_sponsor_csv_becomes_the_fund_weights_file(tmp_path: Path) -> None:
    sheet = tmp_path / "IWM_holdings.csv"
    sheet.write_text('Fund Holdings as of,"Dec 15, 2026"\n\nTicker,Name,Asset Class,Weight (%)\n'
                     'AAA,A Co,Equity,1.50\nBBB,B Co,Equity,0.25\nUSD,CASH,Cash,0.10\n-,Unlisted,Equity,0.01\n',
                     encoding="utf-8-sig")
    import_holdings(tmp_path, "iwm", sheet, date(2026, 12, 15))
    got = load_weights(tmp_path, "IWM")
    assert got is not None and got.as_of == date(2026, 12, 15)
    assert got.weights == {"AAA": pytest.approx(0.015), "BBB": pytest.approx(0.0025)}
    sheet.write_text("nothing,here\n")
    with pytest.raises(ValueError, match="header"):
        import_holdings(tmp_path, "iwm", sheet, date(2026, 12, 15))


# Extracted text in the shape read from real House reports on 2026-12-16 (NUL padding already removed).
PTR_TEXT = """ID Owner Asset Transaction
Type
Date Notification
Date
Amount Cap.
Gains >
$200?
JT Microsoft Corporation - Common
Stock (MSFT) [ST]
P 11/11/2026 12/04/2026 $50,001 -
$100,000
F S: New
S O: A brokerage account
JT Microsoft Corporation - Common
Stock (MSFT) [OP]
S 11/11/2026 12/04/2026 $250,001 -
$500,000
F S: New
D: Call options
SP 1635 Chestnut Street [OT] P 11/16/2026 11/16/2026 $1,000,001 -
$5,000,000
F S: New
Edison International Common Stock P 11/20/2026 12/11/2026 $1,001 - $15,000
Filing ID #1
ID Owner Asset Transaction
Type
Date Notification
Date
Amount Cap.
Gains >
$200?
(EIX) [ST]
F S: Amended
"""
PTR = Filing("1", date(2026, 12, 15), 2026, "Jo Member", "NJ05")


def test_house_report_keeps_shares_as_ranges_known_at_the_end_of_the_filing_date() -> None:
    rows = parse_ptr_text(PTR_TEXT, PTR, url="u", ingested_at=NOW)
    assert [(r.symbol, r.side, r.value_low, r.value_high, r.amended) for r in rows] == [
        ("MSFT", "buy", 50001.0, 100000.0, False), ("EIX", "buy", 1001.0, 15000.0, True)]
    assert rows[0].filer_type == "official" and rows[0].filer_role == "US Representative, NJ05; owner: joint"
    assert rows[0].issuer.startswith("Microsoft") and rows[0].value is None and rows[0].comparable_value() == 50001.0
    assert rows[0].filed_at == datetime(2026, 12, 15, 23, 59, 59, tzinfo=UTC)
    title, body = format_disclosure(symbol="MSFT", purchases=[{
        "filer_name": "Jo Member", "filer_role": "", "quantity": None, "price": None, "value": None,
        "currency": "USD", "transaction_date": date(2026, 11, 11), "filed_at": rows[0].filed_at, "lag_days": 34,
        "filing_url": "u", "amended": False, "official": True, "value_low": 50001.0, "value_high": 100000.0,
    }], held=True)
    assert "1 official purchase filed" in title and "50,001 to 100,000 USD (a range)" in body


def test_house_source_reads_each_report_once_and_skips_a_scanned_one(tmp_path: Path) -> None:
    index = ("<FinancialDisclosure>" + "".join(
        f"<Member><Last>L{i}</Last><First>F</First><FilingType>{kind}</FilingType><StateDst>NJ05</StateDst>"
        f"<Year>2026</Year><FilingDate>{when}</FilingDate><DocID>{i}</DocID></Member>"
        for i, kind, when in (("1", "P", "12/15/2026"), ("2", "P", "12/15/2026"), ("3", "P", "1/2/2026"),
                              ("4", "C", "12/15/2026"))) + "</FinancialDisclosure>")
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr("2026FD.xml", index)
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path.rsplit("/", 1)[-1])
        body = packed.getvalue() if asked[-1].endswith(".zip") else asked[-1].encode()
        return httpx.Response(200, content=body)

    src = HousePtrSource(httpx.Client(transport=httpx.MockTransport(handler)), cache_dir=tmp_path,
                         pause_seconds=0.0, now=lambda: NOW,
                         extract=lambda raw: PTR_TEXT if raw == b"1.pdf" else "")
    since = date(2026, 12, 1)
    assert [d.filing_id for d in src.fetch("MSFT", since=since)] == ["1"]
    assert src.fetch("AAPL", since=since) == []
    assert asked == ["2026FD.zip", "1.pdf", "2.pdf"]
    assert (tmp_path / "1.pdf").read_bytes() == b"1.pdf"


def test_one_failing_source_does_not_lose_the_others() -> None:
    both = CombinedSource([FakeSource({}, fail=("AAPL",)), FakeSource({"AAPL": [disc()]})])
    assert len(both.fetch("AAPL", since=date(2026, 12, 1))) == 1 and len(both.errors) == 1


def test_watch_runs_on_the_interval_survives_a_failed_cycle_and_stops() -> None:
    waits: list[float] = []
    calls = iter([(2, 1, []), RuntimeError("network down"), (0, 0, ["x"])])

    def cycle() -> tuple[int, int, list[str]]:
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r

    got = watch(cycle, interval_minutes=15, max_cycles=3, sleep=waits.append)
    assert (got.cycles, got.failed_cycles, got.observed, got.alerted) == (3, 1, 2, 1)
    assert waits == [900, 900], "it waits between scans, not after the last one"
    with pytest.raises(ValueError, match="at least"):
        watch(cycle, interval_minutes=1)

    def stop() -> tuple[int, int, list[str]]:
        raise KeyboardInterrupt
    assert watch(stop, interval_minutes=5, sleep=waits.append).cycles == 1


def test_the_suite_cannot_reach_the_network_or_read_the_operators_settings() -> None:
    assert "EDGAR_USER_AGENT" not in os.environ
    with pytest.raises(Exception, match="mock transport"):     # httpx wraps the guard's error; either way it is refused
        httpx.Client(timeout=2.0).get("https://www.sec.gov/files/company_tickers.json")
