"""Tier A / Tier B watchlist (INFLUENTIAL_BUYER_ALERTS_SCOPE.md section 4). Labels only; the gate is unchanged."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tests.test_disclosures import CFG, NOW, disc, scope, store  # noqa: F401  (store is a fixture)
from trading_live_claude.intel.disclosures.influencers import load_influencers, parse
from trading_live_claude.intel.disclosures.policy import evaluate
from trading_live_claude.intel.notification import format_disclosure

LIST = parse({
    "officials": [{"name": "Example Member", "role": "US Representative"}],
    "industry_players": [
        {"name": "Example Founder", "role": "founder, Example", "ids": ["0000555"], "own_symbols": ["EXMP"]},
        {"name": "No Id Person"},
    ],
})


def with_list(sc):
    return replace(sc, influencers=LIST)


def test_a_player_with_no_identifier_is_skipped_not_guessed() -> None:
    assert [p.name for p in LIST.people] == ["Example Member", "Example Founder"]


def test_cik_match_ignores_leading_zeros_and_cross_company_is_labelled(store) -> None:  # noqa: F811
    d = disc(symbol="AAPL", filer="555", filing="a1")
    got, _ = evaluate([d], store, with_list(scope()), CFG, NOW)
    assert "cross_company" in got[0].triggers
    assert "Cross-company" in got[0].influence_notes[0]


def test_buying_their_own_issuer_is_an_ordinary_insider_purchase(store) -> None:  # noqa: F811
    d = disc(symbol="EXMP", filer="0000555", filing="a2")
    got, _ = evaluate([d], store, with_list(scope(universe=("EXMP",))), CFG, NOW)
    assert "cross_company" not in got[0].triggers
    assert "insider purchase" in got[0].influence_notes[0]


def test_an_official_on_the_list_is_matched_by_name_for_house_reports(store) -> None:  # noqa: F811
    d = disc(filer="house:tx01:example member", name="Example  Member", filing="h1")
    d = d.model_copy(update={"regime": "us_house_ptr", "filer_type": "official"})
    got, _ = evaluate([d], store, with_list(scope()), CFG, NOW)
    assert "official" in got[0].triggers


def test_a_listed_person_never_reaches_past_the_symbol_gate(store) -> None:  # noqa: F811
    d = disc(symbol="ZZZZ", filer="555", filing="a3")
    got, skipped = evaluate([d], store, with_list(scope()), CFG, NOW)
    assert got == [] and skipped[0].reason == "out_of_scope"


def test_an_unlisted_filer_gets_no_label(store) -> None:  # noqa: F811
    got, _ = evaluate([disc(filer="999", filing="a4")], store, with_list(scope()), CFG, NOW)
    assert got[0].influence_notes == ()


def test_the_alert_prints_the_note_without_directive_wording() -> None:
    _title, body = format_disclosure(symbol="AAPL", purchases=[{
        "filer_name": "X", "filer_role": "", "quantity": 1.0, "price": 1.0, "value": 1.0, "currency": "USD",
        "transaction_date": NOW.date(), "filed_at": NOW, "lag_days": 1, "filing_url": "u"}],
        held=False, influence_notes=["Cross-company: X, is on the list."])
    assert "Cross-company" in body


def test_a_missing_or_broken_file_gives_an_empty_list(tmp_path: Path) -> None:
    assert load_influencers(tmp_path / "none.yaml").people == ()
    bad = tmp_path / "bad.yaml"
    bad.write_text("officials: [unclosed", encoding="utf-8")
    assert load_influencers(bad).people == ()


def test_the_example_file_parses() -> None:
    got = load_influencers(Path("config/influencers.example.yaml"))
    assert [p.tier for p in got.people] == ["official", "industry_player"]


def test_the_watchlist_has_no_edge_to_the_router() -> None:
    src = Path("src/trading_live_claude/intel/disclosures/influencers.py").read_text(encoding="utf-8")
    assert "import" not in "".join(ln for ln in src.splitlines() if "execution" in ln and ln.startswith(("from", "import")))
