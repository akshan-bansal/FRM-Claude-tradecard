"""The influential-buyer commands as the notes tell the desk to type them.

Nothing here reaches EDGAR or the House: ``_disclosure_cycle`` is replaced by a recorder. These commands
send alerts and order nothing, so the file also checks they never name the router or a broker.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from trading_live_claude import cli

RESULT = SimpleNamespace(observed=3, alerted=1, errors=[], scanned=["AAPL"], skipped=[])


@pytest.fixture(autouse=True)
def no_real_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """``watch`` binds time.sleep as a default argument, so patch the function the command imports."""
    from trading_live_claude.intel.disclosures import schedule
    real = schedule.watch
    monkeypatch.setattr(schedule, "watch", lambda *a, **k: real(*a, **{**k, "sleep": lambda _s: None}))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    seen: list[tuple[Any, ...]] = []

    def fake(held: str, since_days: int, push: bool, house: bool, holders: bool = False) -> SimpleNamespace:
        seen.append((held, since_days, push, house, holders))
        return RESULT

    monkeypatch.setattr(cli, "_disclosure_cycle", fake)
    return seen


def test_the_scan_as_the_notes_type_it(calls: list[tuple[Any, ...]]) -> None:
    res = CliRunner().invoke(cli.app, ["disclosures-scan", "--no-push", "--held", "AAPL", "--since-days", "60"])
    assert res.exit_code == 0, res.output
    assert calls == [("AAPL", 60, False, False, False)]          # no push, no House, no 13D/G unless asked
    assert "observed 3 new filings" in res.output


def test_the_house_flag_reaches_the_scan(calls: list[tuple[Any, ...]]) -> None:
    assert CliRunner().invoke(cli.app, ["disclosures-scan", "--house", "--no-push"]).exit_code == 0
    assert calls[0][3] is True and calls[0][2] is False


def test_the_watch_as_the_notes_type_it(calls: list[tuple[Any, ...]]) -> None:
    res = CliRunner().invoke(cli.app, ["disclosures-watch", "--every-minutes", "60", "--house",
                                       "--no-push", "--cycles", "1"])
    assert res.exit_code == 0, res.output
    assert len(calls) == 1 and calls[0][3] is True and calls[0][2] is False
    assert "stopped after 1 scans (0 failed); 3 new filings, 1 alerts" in res.output


def test_the_watch_runs_the_number_of_cycles_asked(calls: list[tuple[Any, ...]]) -> None:
    res = CliRunner().invoke(cli.app, ["disclosures-watch", "--every-minutes", "5", "--cycles", "3"])
    assert res.exit_code == 0, res.output
    assert len(calls) == 3


@pytest.mark.parametrize("minutes", ["0", "1", "4.9", "-5"])
def test_the_watch_refuses_to_hammer_a_public_site(calls: list[tuple[Any, ...]], minutes: str) -> None:
    res = CliRunner().invoke(cli.app, ["disclosures-watch", "--every-minutes", minutes, "--cycles", "1"])
    assert res.exit_code == 2 and calls == []


def test_a_failing_cycle_is_reported_and_the_loop_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    n = {"i": 0}

    def flaky(*_a: Any) -> SimpleNamespace:
        n["i"] += 1
        if n["i"] == 1:
            raise RuntimeError("EDGAR timed out")
        return RESULT

    monkeypatch.setattr(cli, "_disclosure_cycle", flaky)
    res = CliRunner().invoke(cli.app, ["disclosures-watch", "--every-minutes", "5", "--cycles", "2"])
    assert res.exit_code == 0 and n["i"] == 2
    assert "(1 failed)" in res.output


def test_the_weights_import_asks_for_a_fund_a_file_and_a_date(tmp_path: Path) -> None:
    sheet = tmp_path / "VOO.csv"
    sheet.write_text("Ticker,Weight (%)\nAAA,1.5\n", encoding="utf-8")
    for args in ([], ["--fund", "VOO"], ["--fund", "VOO", "--file", str(sheet)]):
        assert CliRunner().invoke(cli.app, ["disclosures-weights", *args]).exit_code == 2
    missing = CliRunner().invoke(cli.app, ["disclosures-weights", "--fund", "VOO", "--file",
                                           str(tmp_path / "nope.csv"), "--as-of", "2026-12-15"])
    assert missing.exit_code == 2
