"""AQO: the autonomous daemon's pidfile runner, and the rule that it starts on paper.

Nothing here sets a live execution mode or reaches a broker: the live plans are compared and refused, the
only feeds are the stubs from tests/test_session.py, and `autonomous start` never gets as far as spawning.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.test_money_paths import _PaperStandIn
from tests.test_session import _book, _Feed, _IBLogin, _plan, _settings
from trading_live_claude import cli
from trading_live_claude.AQO import (
    PAPER_DAYS_BEFORE_LIVE,
    AutonomousDaemon,
    _proc_state,
    paper_record,
)
from trading_live_claude.audit.ledger import Ledger
from trading_live_claude.audit.queries import all_rows, session_plans
from trading_live_claude.brokers.models import Account
from trading_live_claude.monitor import session as sess
from trading_live_claude.monitor.session import (
    SessionError,
    SessionPlan,
    build_session,
    check_money_ready,
)


def test_status_with_no_pidfile(tmp_path: Path) -> None:
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    st = d.status()
    assert not st.running
    assert st.pid is None
    assert not st.stale


def test_status_with_stale_pidfile(tmp_path: Path) -> None:
    state = tmp_path / "daemon-state-a"
    state.mkdir(parents=True, exist_ok=True)
    (state / "autonomous.pid").write_text("99999999", encoding="utf-8")
    d = AutonomousDaemon(state, tmp_path / "logs-a")
    st = d.status()
    assert not st.running
    assert st.stale


def test_status_running_for_own_pid(tmp_path: Path) -> None:
    state = tmp_path / "daemon-state-b"
    state.mkdir(parents=True, exist_ok=True)
    (state / "autonomous.pid").write_text(str(os.getpid()), encoding="utf-8")
    d = AutonomousDaemon(state, tmp_path / "logs-b")
    st = d.status()
    assert st.running
    assert st.pid == os.getpid()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only signal semantics test")
def test_start_and_stop_short_lived(tmp_path: Path) -> None:
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    pid = d.start([sys.executable, "-c", "import time;time.sleep(30)"])
    assert pid > 0
    assert d.status().running
    assert d.stop(timeout_seconds=5)
    assert not d.status().running


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only zombie semantics")
def test_start_refuses_a_daemon_that_dies_at_once(tmp_path: Path) -> None:
    # An exited child is a zombie until reaped, and a zombie answers kill(pid, 0): the old check
    # reported a daemon that crashed on startup as started.
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    with pytest.raises(RuntimeError, match="failed to start"):
        d.start([sys.executable, "-c", "raise SystemExit(3)"])
    assert not d.pidfile.exists()
    assert not d.status().running


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only zombie semantics")
def test_status_after_the_daemon_exits_on_its_own(tmp_path: Path) -> None:
    d = AutonomousDaemon(tmp_path / "state", tmp_path / "logs")
    pid = d.start([sys.executable, "-c", "import time;time.sleep(1)"])
    deadline = time.time() + 10
    while d.status().running and time.time() < deadline:
        time.sleep(0.1)
    st = d.status()
    assert not st.running and st.stale and st.pid == pid
    assert d.stop() is False                     # nothing to stop; the stale pidfile goes
    assert not d.pidfile.exists()


def test_proc_state_reads_the_state_letter(tmp_path: Path) -> None:
    # A zombie that is not our child cannot be reaped here; /proc's state letter is what says so.
    (tmp_path / "41").mkdir()
    (tmp_path / "41" / "stat").write_text("41 (python3) Z 1 41 41 0 -1 4227084", encoding="utf-8")
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "stat").write_text("42 (odd) name) S 1 42 42 0 -1", encoding="utf-8")
    assert _proc_state(41, tmp_path) == "Z"
    assert _proc_state(42, tmp_path) == "S"      # a ")" inside the command name does not shift fields
    assert _proc_state(43, tmp_path) is None     # no /proc entry (macOS, or the pid is gone)


# ---------------------------------------------------------------- AQO starts on paper

T0 = datetime(2026, 11, 2, 14, 0, tzinfo=UTC)
DAY = timedelta(days=1)


def _plans(venue: str = "kraken") -> tuple[SessionPlan, SessionPlan]:
    """AQO's rehearsal plan and the live plan it rehearses, from the same settings."""
    settings = _settings()
    return (_plan(settings, venue, "autonomous", rehearsal=True), _plan(settings, venue, "autonomous"))


Row = tuple[datetime, int, str, str, "SessionPlan | None", "str | None"]


def _run(plan: SessionPlan, start: datetime, end: datetime, *, sid: str = "S1", stopped: bool = True,
         account: str | None = None) -> list[Row]:
    """One AQO run as a session writes it: started, planned (with the login it verified, for a money run), then
    stopped (or, after a hard kill, its last row)."""
    return [(start, 0, sid, "SESSION_STARTED", None, None), (start, 1, sid, "SESSION_PLAN", plan, account),
            (end, 2, sid, "SESSION_STOPPED" if stopped else "STRATEGY_SIGNAL", None, None)]


def _write(ledger_dir: Path, *runs: list[Row]) -> None:
    """Append the runs' rows in time order, as concurrent sessions sharing the stream would."""
    for at, _, sid, event, plan, account in sorted((r for run in runs for r in run), key=lambda r: (r[0], r[1])):
        payload = ({"fingerprint": plan.fingerprint(), "plan": plan.to_dict(), "account_environment": account}
                   if plan else {})
        Ledger(ledger_dir, stream="autonomous", mode="autonomous", session_id=sid, strict=True).append(
            event, payload, at=at)


def test_aqo_has_no_paper_record_to_begin_with(tmp_path: Path) -> None:
    rec = paper_record(tmp_path / "ledger", _plans()[1].fingerprint())
    assert (rec.seconds, rec.runs, rec.enough) == (0.0, 0, False)
    assert f"{PAPER_DAYS_BEFORE_LIVE} days on paper" in rec.refusal("kraken")


def test_two_weeks_of_rehearsal_with_the_live_settings_is_enough(tmp_path: Path) -> None:
    paper, live = _plans()
    assert paper.fingerprint() == live.fingerprint()         # what the rule compares by
    _write(tmp_path, _run(paper, T0, T0 + 13 * DAY))
    rec = paper_record(tmp_path, live.fingerprint())
    assert rec.runs == 1 and round(rec.days, 3) == 13.0 and not rec.enough
    _write(tmp_path, _run(paper, T0 + 20 * DAY, T0 + 21 * DAY + timedelta(hours=1), sid="S2"))
    rec = paper_record(tmp_path, live.fingerprint())
    assert rec.chain_ok and rec.runs == 2 and rec.enough and rec.first == T0
    assert rec.last == T0 + 21 * DAY + timedelta(hours=1)


def test_only_paper_runs_with_these_settings_count(tmp_path: Path) -> None:
    live = _plans()[1]
    other = _plan(_settings(max_open_positions=2), "kraken", "autonomous", rehearsal=True)
    _write(tmp_path,
           _run(live, T0, T0 + 30 * DAY, sid="money", account="live"),   # real money: not paper
           _run(live, T0, T0 + 30 * DAY, sid="unverified"),              # a money run with no verified login
           _run(other, T0, T0 + 30 * DAY, sid="retuned"),                # other settings: the count starts again
           _run(_plan(_settings(), "ib", "autonomous", rehearsal=True), T0, T0 + 30 * DAY, sid="ib"))
    rec = paper_record(tmp_path, live.fingerprint())
    assert rec.chain_ok and rec.runs == 0 and not rec.enough


def test_ib_practice_counts_toward_the_two_weeks(tmp_path: Path) -> None:
    paper, live = _plans("ib")
    _write(tmp_path,
           _run(paper, T0, T0 + 6 * DAY, sid="rehearsal"),
           _run(live, T0 + 6 * DAY, T0 + PAPER_DAYS_BEFORE_LIVE * DAY, sid="practice", account="practice"))
    rec = paper_record(tmp_path, live.fingerprint())
    assert rec.chain_ok and rec.runs == 2 and rec.enough
    assert "--account paper or --account practice --venue ib" in paper_record(tmp_path / "none", "x").refusal("ib")
    assert "--account practice" not in rec.refusal("kraken")


class _PracticeLogin(_Feed):
    """The stub feed behind an IB paper login: DU accounts, so check_money_ready verifies practice."""

    def accounts(self) -> list[Account]:
        return [Account(type="Margin", number="DU1", status="Active", isPrimary=True)]


def test_a_practice_session_writes_rows_the_record_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sess.Router, "build_default", _PaperStandIn())        # no live router in a test
    monkeypatch.setattr(sess, "venue_weight_bias", lambda *_a, **_k: None)
    settings = _settings(tmp_path)
    practice = _plan(settings, mode="autonomous")
    build_session(settings, practice, feed=_PracticeLogin(), book=_book(), expected_env="practice")  # type: ignore[arg-type]
    rows = all_rows(tmp_path / "ledger")
    plan_row = next(r for r in rows if r["event"] == "SESSION_PLAN")
    assert plan_row["payload"]["account_environment"] == "practice" and plan_row["session_id"]
    assert session_plans(rows)[0]["account"] == "practice"
    rec = paper_record(tmp_path / "ledger", practice.fingerprint())
    assert rec.chain_ok and rec.runs == 1


def test_overlapping_runs_count_once(tmp_path: Path) -> None:
    paper, live = _plans()
    _write(tmp_path, _run(paper, T0, T0 + 10 * DAY, sid="A"), _run(paper, T0 + 5 * DAY, T0 + 12 * DAY, sid="B"))
    rec = paper_record(tmp_path, live.fingerprint())
    assert rec.chain_ok and rec.runs == 2 and round(rec.days, 3) == 12.0 and not rec.enough


def test_a_run_that_died_counts_to_its_last_row_and_a_resumed_id_is_a_new_run(tmp_path: Path) -> None:
    paper, live = _plans()
    _write(tmp_path,
           _run(paper, T0, T0 + 6 * DAY, stopped=False),                    # hard kill: no SESSION_STOPPED
           _run(paper, T0 + 30 * DAY, T0 + 37 * DAY))                       # same session id, resumed later
    rec = paper_record(tmp_path, live.fingerprint())
    assert rec.chain_ok and rec.runs == 2 and round(rec.days, 3) == 13.0                     # not the 37 days between


def test_an_edited_ledger_counts_nothing(tmp_path: Path) -> None:
    paper, live = _plans()
    _write(tmp_path, _run(paper, T0, T0 + 30 * DAY))
    assert paper_record(tmp_path, live.fingerprint()).enough
    path = next(tmp_path.glob("*.autonomous.jsonl"))
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["ts"] = (T0 - 60 * DAY).isoformat()                             # stretch the record by hand
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    rec = paper_record(tmp_path, live.fingerprint())
    assert not rec.chain_ok and not rec.enough and "fails verification" in rec.refusal("kraken")


def test_a_rehearsal_session_writes_rows_the_record_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTONOMOUS_ENABLED", "true")
    settings = _settings(tmp_path)
    paper = _plan(settings, mode="autonomous", rehearsal=True)
    build_session(settings, paper, feed=_Feed(), book=_book())  # type: ignore[arg-type]
    rec = paper_record(tmp_path / "ledger", _plan(settings, mode="autonomous").fingerprint())
    assert rec.runs == 1 and rec.chain_ok


def test_live_aqo_refuses_until_it_has_run_two_weeks_on_paper(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    paper, live = _plans()
    with pytest.raises(SessionError, match=f"must run {PAPER_DAYS_BEFORE_LIVE} days on paper"):
        check_money_ready(settings, live, _Feed(), expected_env="live")  # type: ignore[arg-type]
    with pytest.raises(SessionError, match="days on paper"):             # no account named is not practice
        check_money_ready(settings, live, _Feed(), expected_env=None)  # type: ignore[arg-type]
    _write(tmp_path / "ledger", _run(paper, T0, T0 + PAPER_DAYS_BEFORE_LIVE * DAY))
    check_money_ready(settings, live, _Feed(), expected_env="live")  # type: ignore[arg-type]


def test_ib_practice_needs_no_paper_record(tmp_path: Path) -> None:
    live_ib = _plans("ib")[1]
    check_money_ready(_settings(tmp_path), live_ib, _IBLogin("DU1"), expected_env="practice")  # type: ignore[arg-type]


def test_autonomous_start_refuses_live_before_spawning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spawned: list[Any] = []
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(tmp_path, autonomous_enabled=True))
    monkeypatch.setattr(AutonomousDaemon, "start", lambda _self, argv, extra_env=None: spawned.append(extra_env) or 4242)
    res = CliRunner().invoke(cli.app, ["autonomous", "start", "--account", "live", "--venue", "kraken"])
    assert res.exit_code == 2 and not spawned and "days on paper" in res.output
    res = CliRunner().invoke(cli.app, ["autonomous", "start", "--account", "paper", "--venue", "kraken"])
    assert res.exit_code == 0 and spawned[0]["AUTONOMOUS_ACCOUNT_RUNTIME"] == "paper"


def test_status_shows_the_paper_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: _settings(tmp_path))
    res = CliRunner(env={"COLUMNS": "200"}).invoke(cli.app, ["autonomous", "status"])
    assert res.exit_code == 0 and f"0.0/{PAPER_DAYS_BEFORE_LIVE} days on ib, not yet" in res.output


def test_the_rule_is_not_a_trading_yaml_knob() -> None:
    from trading_live_claude.config.settings import Settings
    assert not any("paper_days" in name for name in Settings.model_fields)
    assert PAPER_DAYS_BEFORE_LIVE == 14


def _session_hook() -> Any:
    path = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "session_start.py"
    spec = importlib.util.spec_from_file_location("session_start_hook", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_session_hook_will_not_auto_start_live_aqo_before_paper(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from trading_live_claude import config
    spawned: list[Any] = []
    monkeypatch.setattr(AutonomousDaemon, "start", lambda _self, argv, extra_env=None: spawned.append(extra_env) or 4242)
    for account in ("live", "practice"):
        settings = _settings(tmp_path, log_dir=tmp_path / "logs", autonomous_enabled=True,
                             autonomous_auto_start_on_session=True, autonomous_account=account)
        monkeypatch.setattr(config, "get_settings", lambda s=settings: s)
        assert _session_hook().main() == 0
    out = capsys.readouterr().out
    assert "not auto-starting daemon: AQO must run" in out
    assert [e["AUTONOMOUS_ACCOUNT_RUNTIME"] for e in spawned] == ["practice"]
