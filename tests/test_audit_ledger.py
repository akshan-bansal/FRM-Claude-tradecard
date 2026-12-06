"""Hash-chained audit ledger (docs/compliance/AUDIT_SCOPE.md 5.1; ported from the FRM-Claude ledger branch).

The chain is only worth having if tampering actually fails verification, so most of this file is
attacks: edit a payload, edit an envelope field, delete a row, reorder two rows, splice one in.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.test_router import _intent, _StubBroker
from trading_live_claude.audit import (
    GENESIS,
    Ledger,
    canonical_json,
    read_stream,
    verify_chain,
)
from trading_live_claude.execution.router import Router


def _ledger(tmp_path: Path, **kw) -> Ledger:
    return Ledger(tmp_path / "ledger", stream=kw.pop("stream", "test"), session_id="s1", **kw)


def _fill(led: Ledger, n: int = 3) -> None:
    for i in range(n):
        led.append("RISK_CHECK", {"i": i, "symbol": "AAPL"}, intent_id=f"i{i}")


# --- envelope --------------------------------------------------------------------------------

def test_envelope_carries_the_scoped_fields(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    row = led.append("INTENT_CREATED", {"symbol": "AAPL", "shares": 10}, intent_id="i1",
                     strategy_id="bollinger")
    assert row is not None
    for field in ("seq", "ts", "event", "mode", "user_id", "device_id", "session_id", "intent_id",
                  "payload", "payload_hash", "prev_hash", "row_hash", "schema"):
        assert field in row, field
    assert row["seq"] == 0 and row["prev_hash"] == GENESIS
    assert row["payload_hash"] == __import__("hashlib").sha256(
        canonical_json(row["payload"])).hexdigest()
    # Phase 4/5 fields exist as nulls now rather than appearing later and changing the shape.
    assert row["strategy_version"] is None and row["risk_check_version"] is None
    assert row["signature"] is None


def test_unknown_event_names_are_refused(tmp_path: Path) -> None:
    """A typo must not silently create a new event type that no report knows to look for."""
    led = _ledger(tmp_path)
    with pytest.raises(ValueError, match="unknown ledger event"):
        led.append("FILLD", {})


def test_canonical_json_is_key_order_independent() -> None:
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})
    assert b" " not in canonical_json({"a": [1, 2]})


# --- the chain -------------------------------------------------------------------------------

def test_a_clean_stream_verifies(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _fill(led, 5)
    assert led.verify() == (True, "ok")
    assert [r["seq"] for r in led.rows()] == [0, 1, 2, 3, 4]


def test_an_edited_payload_is_detected(tmp_path: Path) -> None:
    """The headline property: history cannot be rewritten without it showing."""
    led = _ledger(tmp_path)
    _fill(led, 3)
    path = next((tmp_path / "ledger").glob("*.jsonl"))
    rows = read_stream(path)
    rows[1]["payload"]["symbol"] = "TSLA"                 # someone edits what was traded
    ok, reason = verify_chain(rows)
    assert ok is False and "payload of row 1" in reason


def test_an_edited_envelope_field_is_detected(tmp_path: Path) -> None:
    """Chaining over the whole envelope, not just the payload: a retimed row fails too."""
    led = _ledger(tmp_path)
    _fill(led, 3)
    rows = led.rows()
    rows[1]["ts"] = "2020-01-01T00:00:00+00:00"
    ok, reason = verify_chain(rows)
    assert ok is False and "modified after it was written" in reason


def test_a_deleted_row_is_detected(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _fill(led, 4)
    rows = led.rows()
    del rows[2]                                           # quietly drop a rejection
    ok, reason = verify_chain(rows)
    assert ok is False and "sequence gap" in reason


def test_reordered_rows_are_detected(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _fill(led, 4)
    rows = led.rows()
    rows[1], rows[2] = rows[2], rows[1]
    ok, _ = verify_chain(rows)
    assert ok is False


def test_a_spliced_row_is_detected(tmp_path: Path) -> None:
    """Forging a row means forging every row after it — that is the point of the chain."""
    led = _ledger(tmp_path)
    _fill(led, 3)
    rows = led.rows()
    forged = dict(rows[1])
    forged["payload"] = {"i": 99, "symbol": "FAKE"}
    rows.insert(2, forged)
    ok, _ = verify_chain(rows)
    assert ok is False


def test_a_tampered_row_that_recomputes_its_own_hash_still_breaks_the_link(tmp_path: Path) -> None:
    """A careful attacker who fixes one row's own hash still fails: the NEXT row points at the old."""
    from trading_live_claude.audit.ledger import row_hash

    led = _ledger(tmp_path)
    _fill(led, 3)
    rows = led.rows()
    rows[1]["payload"] = {"i": 1, "symbol": "FAKE"}
    rows[1]["payload_hash"] = __import__("hashlib").sha256(
        canonical_json(rows[1]["payload"])).hexdigest()
    rows[1]["row_hash"] = row_hash(rows[1])               # self-consistent now
    ok, reason = verify_chain(rows)
    assert ok is False and "broken link at seq 2" in reason


# --- durability ------------------------------------------------------------------------------

def test_the_chain_continues_across_a_restart(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _fill(led, 2)
    reopened = _ledger(tmp_path)                          # new process, same stream
    reopened.append("FILLED", {"symbol": "AAPL"}, intent_id="i9")
    assert [r["seq"] for r in reopened.rows()] == [0, 1, 2]
    assert reopened.verify() == (True, "ok")


def test_the_chain_continues_across_a_day_rollover(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    day1 = datetime(2026, 9, 24, 23, 59, tzinfo=UTC)
    led.append("RISK_CHECK", {"i": 0}, at=day1)
    led.append("FILLED", {"i": 1}, at=day1 + timedelta(minutes=2))
    files = sorted(p.name for p in (tmp_path / "ledger").glob("*.jsonl"))
    assert len(files) == 2                                # rolled into a new day file
    assert led.verify() == (True, "ok")                   # but one unbroken chain


def test_streams_are_independent(tmp_path: Path) -> None:
    """Concurrent books must not corrupt each other's chains — that is why chains are per stream."""
    qt = _ledger(tmp_path, stream="qt")
    kraken = _ledger(tmp_path, stream="kraken")
    for i in range(3):
        qt.append("RISK_CHECK", {"i": i})
        kraken.append("RISK_CHECK", {"i": i})
    assert qt.verify() == (True, "ok") and kraken.verify() == (True, "ok")
    assert {r["stream"] for r in qt.rows()} == {"qt"}
    assert len(qt.rows()) == 3 and len(kraken.rows()) == 3


def test_a_torn_final_line_does_not_poison_the_stream(tmp_path: Path) -> None:
    """A crash mid-write truncates the last line; everything durable before it must still verify."""
    led = _ledger(tmp_path)
    _fill(led, 3)
    path = next((tmp_path / "ledger").glob("*.jsonl"))
    with path.open("a", encoding="utf-8") as f:
        f.write('{"seq": 3, "event": "FIL')                # torn
    rows = read_stream(path)
    assert len(rows) == 3
    assert verify_chain(rows) == (True, "ok")


def test_a_failed_write_does_not_advance_the_sequence(tmp_path: Path, monkeypatch) -> None:
    """A phantom gap would make a healthy stream look tampered with."""
    led = _ledger(tmp_path)
    led.append("RISK_CHECK", {"i": 0})

    def _boom(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(led, "_write", _boom)
    assert led.append("RISK_CHECK", {"i": 1}) is None     # non-strict: logged, not raised
    monkeypatch.undo()
    led.append("RISK_CHECK", {"i": 2})
    assert [r["seq"] for r in led.rows()] == [0, 1]       # slot reused, no gap
    assert led.verify() == (True, "ok")


def test_strict_mode_raises_instead_of_losing_a_row(tmp_path: Path, monkeypatch) -> None:
    """The deployment that would rather stop trading than trade unrecorded."""
    led = _ledger(tmp_path, strict=True)

    def _boom(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(led, "_write", _boom)
    with pytest.raises(OSError, match="disk full"):
        led.append("RISK_CHECK", {"i": 0})


# --- router dual-write -----------------------------------------------------------------------

def test_router_dual_writes_the_order_path(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    broker = _StubBroker()
    router = Router.build_default(mode="paper", broker=broker, state_dir=tmp_path, ledger=led)
    intent = _intent()
    router.submit(intent, equity=100_000.0, existing_risk=0.0, open_positions=0)

    events = [r["event"] for r in led.rows()]
    # INTENT_CREATED leads: the intent existed before the gate ran, and the row carries the gap.
    assert events == ["INTENT_CREATED", "RISK_CHECK", "BROKER_SUBMITTED", "FILLED"]
    assert {r["intent_id"] for r in led.rows()} == {intent.intent_id}   # one identity throughout
    filled = led.rows()[-1]
    assert filled["broker_order_id"] == broker.placed[0].id
    assert filled["execution"]["quantity"] == intent.shares
    assert led.verify() == (True, "ok")
    # The old journals are untouched by the ledger — dual-write, not replacement.
    assert (tmp_path / "orders.jsonl").exists() and (tmp_path / "fills.jsonl").exists()


def test_router_records_a_rejection_with_its_reasons(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path,
                                  ledger=led, min_ticket_usd=1_000_000.0)
    router.submit(_intent(), equity=100_000.0, existing_risk=0.0, open_positions=0)
    rows = led.rows()
    assert [r["event"] for r in rows] == ["INTENT_CREATED", "RISK_REJECTED"]
    assert rows[1]["payload"]["rejected_reasons"]
    assert rows[1]["payload"]["accepted"] is False
    assert rows[0]["payload"]["created_at"] and rows[0]["payload"]["pre_gate_ms"] >= 0


def test_a_router_without_a_ledger_behaves_exactly_as_before(tmp_path: Path) -> None:
    """Dual-write must be opt-in: every existing caller passes no ledger."""
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    assert router.ledger is None
    order = router.submit(_intent(), equity=100_000.0, existing_risk=0.0, open_positions=0)
    assert order is not None
    assert not (tmp_path / "ledger").exists()
    assert json.loads((tmp_path / "orders.jsonl").read_text(encoding="utf-8").splitlines()[0])


def test_a_broken_ledger_never_breaks_a_trade(tmp_path: Path, monkeypatch) -> None:
    """Non-strict is the default precisely so an audit failure cannot halt a live book."""
    led = _ledger(tmp_path)
    monkeypatch.setattr(led, "_write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path,
                                  ledger=led)
    order = router.submit(_intent(), equity=100_000.0, existing_risk=0.0, open_positions=0)
    assert order is not None                              # the trade still happened
    assert led.rows() == []                               # and the loss of the record is visible


# ---------------------------------------------------------------- the monotonic clock beside ts (phase 8, decision 3)


def test_every_row_carries_the_monotonic_clock_and_still_verifies(tmp_path: Path) -> None:
    from trading_live_claude.audit.ledger import read_stream, verify_chain
    led = _ledger(tmp_path)
    a, b = led.append("RISK_CHECK", {"x": 1}), led.append("RISK_CHECK", {"x": 2})
    assert a is not None and b is not None
    assert b["clock"]["mono_ns"] > a["clock"]["mono_ns"] and b["clock"]["run"] == a["clock"]["run"]
    assert a["clock"]["at_supplied"] is False
    assert verify_chain([r for p in sorted(tmp_path.glob("*.jsonl")) for r in read_stream(p)])[0]


def test_a_wall_clock_step_inside_a_run_is_reported(tmp_path: Path) -> None:
    from trading_live_claude.audit.ledger import clock_jumps
    led = _ledger(tmp_path)
    rows = [r for r in (led.append("RISK_CHECK", {"i": i}) for i in range(3)) if r is not None]
    assert clock_jumps(rows) == []
    stepped = [dict(r) for r in rows]
    stepped[2]["ts"] = (datetime.fromisoformat(rows[2]["ts"]) - timedelta(hours=6)).isoformat()
    found = clock_jumps(stepped)
    assert found and found[0]["to_seq"] == rows[2]["seq"] and found[0]["wall_s"] < -3600


def test_backfilled_rows_and_rows_without_a_clock_are_not_judged(tmp_path: Path) -> None:
    from trading_live_claude.audit.ledger import clock_jumps
    led = _ledger(tmp_path)
    past = datetime.now(UTC) - timedelta(days=30)
    rows = [r for r in (led.append("RISK_CHECK", {"i": 0}), led.append("RISK_CHECK", {"i": 1}, at=past),
                        led.append("RISK_CHECK", {"i": 2})) if r is not None]
    assert clock_jumps(rows) == []
    old = [{k: v for k, v in r.items() if k != "clock"} for r in rows]
    assert clock_jumps(old) == []


def test_two_writer_runs_are_never_compared_with_each_other(tmp_path: Path) -> None:
    from trading_live_claude.audit.ledger import clock_jumps
    first = _ledger(tmp_path).append("RISK_CHECK", {})
    second = _ledger(tmp_path).append("RISK_CHECK", {})
    assert first is not None and second is not None and first["clock"]["run"] != second["clock"]["run"]
    assert clock_jumps([first, second]) == []


# ---------------------------------------------------------------- sealing closed days (phase 8, decision 2)


def _day_file(root: Path, day: str, stream: str = "test") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p = root / f"{day}.{stream}.jsonl"
    p.write_text("{}\n", encoding="utf-8")
    return p


def test_sealing_makes_closed_days_read_only_and_leaves_today_writable(tmp_path: Path) -> None:
    import os
    from datetime import date

    from trading_live_claude.audit.anchor import seal_closed_days
    root = tmp_path / "ledger"
    old, today = _day_file(root, "2026-12-01"), _day_file(root, "2026-12-06")
    sealed = seal_closed_days(root, today=date(2026, 12, 6))
    assert sealed == [old]
    assert not os.access(old, os.W_OK) or os.geteuid() == 0     # root bypasses the permission bit; the mode still shows it
    assert old.stat().st_mode & 0o222 == 0 and today.stat().st_mode & 0o200
    assert seal_closed_days(root, today=date(2026, 12, 6)) == []      # idempotent


def test_a_sealed_day_cannot_be_appended_to_by_a_strict_writer(tmp_path: Path) -> None:
    import os
    from datetime import date

    from trading_live_claude.audit.anchor import seal_closed_days
    if os.geteuid() == 0:
        pytest.skip("root ignores the read-only bit")
    led = _ledger(tmp_path, strict=True)
    past = datetime.now(UTC) - timedelta(days=3)
    led.append("RISK_CHECK", {"i": 0}, at=past)
    seal_closed_days(tmp_path / "ledger", today=date.today())
    with pytest.raises(OSError):
        led.append("RISK_CHECK", {"i": 1}, at=past)


def test_files_that_are_not_day_files_are_left_alone(tmp_path: Path) -> None:
    from datetime import date

    from trading_live_claude.audit.anchor import seal_closed_days
    root = tmp_path / "ledger"
    root.mkdir()
    odd = root / "notes.jsonl"
    odd.write_text("x", encoding="utf-8")
    assert seal_closed_days(root, today=date(2026, 12, 6)) == [] and odd.stat().st_mode & 0o200


# ---------------------------------------------------------------- the ledger's location (phase 8, decision 2c)


def test_the_ledger_dir_defaults_to_state_ledger_and_follows_the_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_live_claude.audit.paths import ledger_dir_for
    from trading_live_claude.config import get_settings

    class _S:
        state_dir = tmp_path / "state"
        ledger_dir = ""
    monkeypatch.setattr("trading_live_claude.config.get_settings", lambda: _S)
    assert ledger_dir_for(_S.state_dir) == _S.state_dir / "ledger"
    _S.ledger_dir = str(tmp_path / "nas" / "ledger")
    assert ledger_dir_for(_S.state_dir) == tmp_path / "nas" / "ledger"
    assert ledger_dir_for(tmp_path / "other") == tmp_path / "other" / "ledger"     # a different state dir keeps its own
    assert get_settings is not None


def test_moving_the_ledger_copies_verifies_and_deletes_nothing(tmp_path: Path) -> None:
    from trading_live_claude.audit.paths import copy_ledger
    led = _ledger(tmp_path)
    _fill(led, 4)
    src, dest = tmp_path / "ledger", tmp_path / "nas" / "ledger"
    before = sorted(p.name for p in src.glob("*.jsonl"))
    res = copy_ledger(src, dest)
    assert res["verified"] is True and res["copied"] == len(before)
    assert sorted(p.name for p in src.glob("*.jsonl")) == before and sorted(p.name for p in dest.glob("*.jsonl")) == before
    with pytest.raises(ValueError, match="already holds"):
        copy_ledger(src, dest)
    with pytest.raises(ValueError, match="destination is the source"):
        copy_ledger(src, src)
