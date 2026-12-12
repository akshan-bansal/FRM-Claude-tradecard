"""Reconciliation must cost the same on an empty ledger as on one holding thousands of orders.

Benchmark finding F-1: with a ledger attached, ``Router.submit`` -> ``report_order`` -> ``reconcile``
re-read and re-parsed the whole ledger on every order (3 ms empty, ~200 ms at 2,000 orders). These
tests pin the fix (an incremental per-directory index, ``audit.recon._LedgerIndex``) in two ways:

* a latency regression: submit at 1,500 prior orders stays within 3x of submit at 0;
* an equivalence oracle: after any sequence of appends, torn writes and file changes, the index holds
  exactly what the old full read of every stream derived.

Every test writes under ``tmp_path``, uses the paper broker, and never edits a ledger row.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.test_router import _intent, _StubBroker
from trading_live_claude.audit.ledger import Ledger, read_stream
from trading_live_claude.audit.projection import streams
from trading_live_claude.audit.recon import _index_for, _order_key, reconcile
from trading_live_claude.brokers.models import Order, OrderAction, OrderType
from trading_live_claude.brokers.paper import PaperBroker
from trading_live_claude.execution.router import Router

# Gates wide open so thousands of orders reach the broker; the gates themselves are not under test.
_RELAXED: dict[str, Any] = dict(
    max_open_positions=10**9, daily_max_trades=10**9, daily_max_notional_usd=1e18, cap_pct=1.0,
    max_position_notional_pct=1.0, max_gross_leverage=10**6, min_ticket_usd=1.0)


def _paper(tmp_path: Path) -> PaperBroker:
    return PaperBroker(feed=_StubBroker(), starting_equity=100_000.0, journal_dir=tmp_path,
                       venue="kraken")


# ----------------------------------------------------------------------------- latency regression

def _submit_p50_us(router: Router, n: int) -> float:
    samples = []
    for i in range(n):
        intent = _intent(shares=1)
        intent.symbol = f"S{i % 50}"
        t = time.perf_counter_ns()
        router.submit(intent, equity=1e9, existing_risk=0.0, open_positions=0,
                      current_open_notional=0.0)
        samples.append(time.perf_counter_ns() - t)
    return statistics.median(samples) / 1000


def test_submit_latency_does_not_grow_with_the_ledger(tmp_path: Path) -> None:
    broker = _paper(tmp_path / "s")
    led = Ledger(tmp_path / "ledger", stream="kraken", session_id=broker.session_id, fsync=False)
    router = Router.build_default(mode="paper", broker=broker, state_dir=tmp_path / "s",
                                  ledger=led, **_RELAXED)
    _submit_p50_us(router, 20)                                   # warm-up: imports, first index build
    empty = _submit_p50_us(router, 40)
    for _ in range(1_500 - 60):
        router.submit(_intent(shares=1), equity=1e9, existing_risk=0.0, open_positions=0,
                      current_open_notional=0.0)
    deep = _submit_p50_us(router, 40)                            # now ~1,500 orders are in the ledger
    n_orders = sum(1 for r in led.rows() if r["event"] == "FILLED")
    assert n_orders >= 1_500
    assert deep <= 3 * empty, (
        f"submit p50 {deep:.0f} us at {n_orders} prior orders vs {empty:.0f} us at 0: "
        f"{deep / empty:.1f}x (limit 3x). Reconciliation is re-reading the ledger again.")
    assert led.verify() == (True, "ok")                          # the fast path left the chain intact


# ----------------------------------------------------------------------------- equivalence oracle

def _reference(ledger_dir: Path) -> dict[str, Any]:
    """What the old ``reconcile`` derived on every call: a full read of every stream."""
    rows: list[dict[str, Any]] = []
    for _name, paths in streams(ledger_dir).items():
        for path in paths:
            rows.extend(read_stream(path))
    execs = {str((r.get("payload") or {}).get("exec_id")) for r in rows
             if r.get("event") == "EXECUTION_REPORTED"}
    breaks = {(str((r.get("payload") or {}).get("kind")), str((r.get("payload") or {}).get("key")))
              for r in rows if r.get("event") == "RECON_BREAK"}
    orders: dict[tuple[str, str], tuple[Any, ...]] = {}
    for r in rows:
        if r.get("event") in ("FILLED", "PARTIAL"):
            key = _order_key(r)
            if key is not None:
                p = r.get("payload") or {}
                orders[key] = (str(r.get("ts")), r.get("intent_id"), r.get("strategy_id"),
                               float(p.get("shares") or 0), p.get("symbol"))
    executed: dict[tuple[str, str], float] = {}
    for r in rows:
        if r.get("event") == "EXECUTION_REPORTED":
            p = r.get("payload") or {}
            k = (str(p.get("_scope", "")), str(p.get("order_id")))
            executed[k] = executed.get(k, 0.0) + float(p.get("quantity") or 0)
    return {"execs": execs, "breaks": breaks, "orders": orders, "executed": executed}


def _indexed(ledger_dir: Path) -> dict[str, Any]:
    idx = _index_for(ledger_dir)
    with idx.lock:
        idx.refresh()
        return {"execs": set(idx.known_execs), "breaks": set(idx.known_breaks),
                "orders": {k: (o.ts, o.intent_id, o.strategy_id, o.shares, o.symbol)
                           for k, o in idx.orders.items()},
                "executed": dict(idx.executed)}


def _same(ledger_dir: Path) -> None:
    assert _indexed(ledger_dir) == _reference(ledger_dir)


def _fill(led: Ledger, n: int, *, event: str = "FILLED", shares: float = 5.0,
          broker: str = "paper", at: datetime | None = None) -> None:
    led.append(event, {"symbol": f"S{n}", "shares": shares}, intent_id=f"i{n}", broker_order_id=n,
               strategy_id="strat", execution={"broker": broker}, at=at)


def _exec(led: Ledger, n: int, qty: float = 5.0, scope: str = "s1") -> None:
    led.append("EXECUTION_REPORTED",
               {"exec_id": f"x{n}", "order_id": str(n), "quantity": qty, "_scope": scope},
               intent_id=f"i{n}", broker_order_id=n)


def test_the_index_matches_a_full_read_through_interleaved_writers_and_days(tmp_path: Path) -> None:
    d = tmp_path / "ledger"
    a = Ledger(d, stream="kraken", session_id="s1", fsync=False)
    b = Ledger(d, stream="recon", session_id=None, fsync=False, shared=True)   # another process's stream
    day1 = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)
    _same(d)                                                       # nothing yet
    for n in range(1, 6):
        _fill(a, n, at=day1)
        _same(d)                                                   # one refresh per append
    for n in range(1, 4):
        _exec(b, n)                                                # a writer this one does not own
    _fill(a, 6, event="PARTIAL", shares=3.0)
    _fill(a, 6, event="FILLED", shares=3.0)                        # same order again: later row wins
    b.append("RECON_BREAK", {"kind": "order_without_execution", "key": "paper:4"})
    _same(d)
    for n in range(7, 40):
        _fill(a, n)
        if n % 5 == 0:
            _exec(b, n)
    _same(d)
    _same(d)                                                       # a no-op refresh changes nothing


def test_a_partial_line_is_waited_for_not_lost(tmp_path: Path) -> None:
    d = tmp_path / "ledger"
    led = Ledger(d, stream="kraken", session_id="s1", fsync=False)
    _fill(led, 1)
    _same(d)
    path = next(iter(streams(d)["kraken"]))
    whole = json.dumps({"event": "EXECUTION_REPORTED", "ts": datetime.now(UTC).isoformat(),
                        "payload": {"exec_id": "x9", "order_id": "9", "quantity": 2.0, "_scope": "s1"}})
    with path.open("a", encoding="utf-8") as f:                    # a crash, or a read mid-write
        f.write(whole[:30])
    _same(d)
    assert "x9" not in _indexed(d)["execs"]
    with path.open("a", encoding="utf-8") as f:                    # the rest arrives
        f.write(whole[30:] + "\n")
    _same(d)
    assert "x9" in _indexed(d)["execs"]


@pytest.mark.parametrize("damage", ["truncate", "rewrite_same_size", "replace", "delete"])
def test_a_file_that_changes_under_the_index_is_rebuilt(tmp_path: Path, damage: str) -> None:
    d = tmp_path / "ledger"
    led = Ledger(d, stream="kraken", session_id="s1", fsync=False)
    for n in range(1, 8):
        _fill(led, n)
        _exec(led, n)
    _same(d)
    path = next(iter(streams(d)["kraken"]))
    original = path.read_bytes()
    if damage == "truncate":
        path.write_bytes(original[: len(original) // 2])
    elif damage == "rewrite_same_size":
        path.write_bytes(original.replace(b'"x3"', b'"y3"'))        # same length, other bytes
        os.utime(path, ns=(time.time_ns() + 10**9, time.time_ns() + 10**9))
    elif damage == "replace":
        path.unlink()
        path.write_bytes(original + original)                       # new inode, bigger
    else:
        path.unlink()
    _same(d)


def test_growth_after_the_last_bytes_read_were_changed_is_rebuilt(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_live_claude.audit import recon
    d = tmp_path / "ledger"
    led = Ledger(d, stream="kraken", session_id="s1", fsync=False)
    for n in range(1, 6):
        _exec(led, n)
    _same(d)
    resets: list[int] = []
    real = recon._LedgerIndex._reset
    monkeypatch.setattr(recon._LedgerIndex, "_reset",
                        lambda self: (resets.append(1), real(self))[1])
    path = next(iter(streams(d)["kraken"]))
    data = path.read_bytes()
    assert data[-6] != ord("0") and data.endswith(b'"}\n')        # the last row's row_hash, at the end
    altered = data[:-6] + b"0" + data[-5:]                          # one byte inside the tail guard
    path.write_bytes(altered + data.splitlines(keepends=True)[0])   # ...and the file also grows
    _same(d)
    assert resets == [1]                                            # it noticed and re-read the file


def test_an_append_leaves_the_index_alone_and_reads_only_the_new_bytes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_live_claude.audit import recon
    d = tmp_path / "ledger"
    led = Ledger(d, stream="kraken", session_id="s1", fsync=False)
    for n in range(1, 200):
        _fill(led, n)
    _same(d)
    resets: list[int] = []
    real = recon._LedgerIndex._reset
    monkeypatch.setattr(recon._LedgerIndex, "_reset",
                        lambda self: (resets.append(1), real(self))[1])
    _fill(led, 200)
    _fill(led, 201)
    parsed: list[int] = []
    real_loads = recon.json.loads
    with monkeypatch.context() as m:                                # count the index's parses only
        m.setattr(recon.json, "loads",
                  lambda text, *a, **k: (parsed.append(1), real_loads(text, *a, **k))[1])
        got = _indexed(d)
    assert resets == [] and len(parsed) == 2                        # the two new rows, nothing older
    assert got == _reference(d)


# ----------------------------------------------------------------------------- behaviour kept

def test_a_second_writer_does_not_report_what_the_first_already_did(tmp_path: Path) -> None:
    broker = _paper(tmp_path / "s")
    d = tmp_path / "ledger"
    a = Ledger(d, stream="kraken", session_id=broker.session_id, fsync=False)
    router = Router.build_default(mode="paper", broker=broker, state_dir=tmp_path / "s", ledger=a)
    router.submit(_intent(shares=4), equity=100_000.0, existing_risk=0.0, open_positions=0)
    cli = Ledger(d, stream="recon", session_id=None, fsync=False, shared=True)   # `trading audit recon`
    out = reconcile(cli, broker, "PAPER-001", grace_s=0.0)
    assert out.fetched == 1 and out.reported == 0 and out.breaks == []
    assert a.verify() == (True, "ok") and cli.verify() == (True, "ok")


def test_a_full_pass_still_finds_silence_and_mismatch_from_the_index(tmp_path: Path) -> None:
    d = tmp_path / "ledger"
    led = Ledger(d, stream="kraken", session_id="s1", fsync=False)
    long_ago = datetime.now(UTC) - timedelta(hours=2)
    _fill(led, 1, shares=5.0, broker="kraken", at=long_ago)          # never executed
    _fill(led, 2, shares=5.0, broker="kraken", at=long_ago)
    led.append("EXECUTION_REPORTED", {"exec_id": "x2", "order_id": "2", "quantity": 3.0,
                                      "_scope": "kraken"}, broker_order_id=2)   # 3 of 5

    class _Kraken:
        name = "kraken"

        def executions(self, account, *, since=None):
            return []

    out = reconcile(led, _Kraken(), "acct")
    assert sorted((b["kind"], b["order_id"]) for b in out.breaks) == [
        ("order_without_execution", "1"), ("quantity_mismatch", "2")]
    assert reconcile(led, _Kraken(), "acct").breaks == []            # once per finding
    _same(d)


def test_reconcile_never_rewrites_existing_ledger_bytes(tmp_path: Path) -> None:
    broker = _paper(tmp_path / "s")
    led = Ledger(tmp_path / "ledger", stream="kraken", session_id=broker.session_id, fsync=False)
    router = Router.build_default(mode="paper", broker=broker, state_dir=tmp_path / "s", ledger=led,
                                  **_RELAXED)
    path = None
    before = b""
    for i in range(30):
        router.submit(_intent(shares=1), equity=1e9, existing_risk=0.0, open_positions=0,
                      current_open_notional=0.0)
        if i == 14:
            path = next(iter(streams(led.dir)["kraken"]))
            before = path.read_bytes()
    assert path is not None and path.read_bytes().startswith(before)  # append-only
    assert led.verify() == (True, "ok")


# ----------------------------------------------------------------------------- broker filter

def test_paper_executions_can_be_limited_to_the_orders_asked_for(tmp_path: Path) -> None:
    broker = _paper(tmp_path)
    for _ in range(5):
        broker.place_order(Order(symbol="AAPL", action=OrderAction.BUY,
                                 orderType=OrderType.MARKET, totalQuantity=1))
    everything = broker.executions("A")
    assert len(everything) == 5
    one = broker.executions("A", order_ids=[str(everything[2].order_id), "999"])
    assert [e.exec_id for e in one] == [everything[2].exec_id]
    assert broker.executions("A", order_ids=[]) == []
    assert broker.executions("A", since=datetime.now(UTC) + timedelta(hours=1),
                             order_ids=[str(everything[2].order_id)]) == []


def test_a_broker_without_the_order_filter_still_reconciles(tmp_path: Path) -> None:
    broker = _paper(tmp_path / "s")

    class _Legacy:
        """Reports everything; ``executions`` takes no ``order_ids``, as IB's and Kraken's do not."""
        name = broker.name
        session_id = broker.session_id

        def executions(self, account, *, since=None):
            return broker.executions(account, since=since)

    led = Ledger(tmp_path / "ledger", stream="kraken", session_id=broker.session_id, fsync=False)
    router = Router.build_default(mode="paper", broker=broker, state_dir=tmp_path / "s", ledger=led)
    for _ in range(3):
        router.submit(_intent(shares=2), equity=100_000.0, existing_risk=0.0, open_positions=0)
    placed_at = datetime.now(UTC) - timedelta(minutes=1)
    out = reconcile(led, _Legacy(), "PAPER-001", since=placed_at, order_ids=["2"])
    assert out.fetched == 3 and out.reported == 0                   # all three came back; only #2 was looked at
