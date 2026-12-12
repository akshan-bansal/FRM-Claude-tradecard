"""Reconcile after each order must cost the same on a long ledger as on a short one.

``audit.recon`` used to re-read every row of every stream per order. It now keeps an incremental index
(``_RowIndex``); these tests pin that it gives the same answers as a full read and stays flat.
"""
from __future__ import annotations

import time
from pathlib import Path

from trading_live_claude.audit import recon
from trading_live_claude.audit.ledger import Ledger
from trading_live_claude.brokers.models import OrderAction, Quote
from trading_live_claude.brokers.paper import PaperBroker
from trading_live_claude.execution.router import OrderIntent, Router


class _Feed:
    name, venue = "feed", "paper"

    def accounts(self): return []
    def positions(self, _a): return []
    def candles(self, *a, **k): return []
    def equity(self, *a, **k): return 100_000.0
    def cancel_order(self, *a, **k): pass
    def place_order(self, o): return o
    def quote(self, s): return Quote(symbol=s, symbolId=1, bidPrice=99.95, askPrice=100.05, lastTradePrice=100.0)
    def quotes(self, ss): return [self.quote(s) for s in ss]


def _rig(tmp: Path):
    broker = PaperBroker(_Feed(), commission_per_trade=0.0, slippage_bps=0.0)
    ledger = Ledger(tmp / "ledger", stream="t", fsync=False, session_id=broker.session_id)
    router = Router.build_default(mode="paper", broker=broker, state_dir=tmp / "state", ledger=ledger, cap_pct=1.0,
                                  max_position_notional_pct=1.0, max_gross_leverage=1e6, min_ticket_usd=1.0,
                                  max_open_positions=10**6)
    return broker, ledger, router


def _buy(router: Router, i: int):
    it = OrderIntent(symbol=f"S{i % 40}", action=OrderAction.BUY, shares=1, entry=100.0, stop=98.0, target=105.0,
                     strategy="t", risk_dollars=2.0, account_number="P")
    return router.submit(it, equity=1e9, existing_risk=0.0, open_positions=0, current_open_notional=0.0)


def _events(ledger: Ledger, name: str) -> list[dict]:
    return [r for r in ledger.rows() if r["event"] == name]


def test_each_fill_is_reported_exactly_once(tmp_path: Path) -> None:
    broker, ledger, router = _rig(tmp_path)
    for i in range(30):
        assert _buy(router, i) is not None
    reported = _events(ledger, "EXECUTION_REPORTED")
    assert len(reported) == 30
    assert len({r["payload"]["exec_id"] for r in reported}) == 30
    # A full pass finds nothing new and writes nothing twice.
    again = recon.reconcile(ledger, broker, "P")
    assert again.reported == 0 and again.breaks == []
    assert len(_events(ledger, "EXECUTION_REPORTED")) == 30
    assert ledger.verify()[0]


def test_incremental_index_matches_a_full_read(tmp_path: Path) -> None:
    _broker, ledger, router = _rig(tmp_path)
    for i in range(25):
        _buy(router, i)
    idx = recon._index_for(ledger.dir)
    idx.refresh(ledger.dir)
    rows = recon._all_rows(ledger.dir)
    assert idx.known_execs == {str(r["payload"]["exec_id"]) for r in rows if r["event"] == "EXECUTION_REPORTED"}
    assert set(idx.orders) == {recon._order_key(r) for r in rows if r["event"] in ("FILLED", "PARTIAL")} - {None}
    for key, qty in idx.executed.items():
        want = sum(float(r["payload"]["quantity"]) for r in rows if r["event"] == "EXECUTION_REPORTED"
                   and (str(r["payload"].get("_scope", "")), str(r["payload"]["order_id"])) == key)
        assert qty == want


def test_rows_written_by_another_writer_are_seen(tmp_path: Path) -> None:
    _broker, ledger, router = _rig(tmp_path)
    _buy(router, 0)
    other = Ledger(tmp_path / "ledger", stream="other", fsync=False)
    other.append("RECON_BREAK", {"kind": "execution_without_intent", "key": "x1"})
    idx = recon._index_for(ledger.dir)
    idx.refresh(ledger.dir)
    assert ("execution_without_intent", "x1") in idx.known_breaks


def test_a_shrunk_file_forces_a_rebuild_not_stale_state(tmp_path: Path) -> None:
    _broker, ledger, router = _rig(tmp_path)
    for i in range(5):
        _buy(router, i)
    idx = recon._index_for(ledger.dir)
    idx.refresh(ledger.dir)
    assert len(idx.known_execs) == 5
    for p in ledger.dir.glob("*.jsonl"):      # retention moved or replaced the files
        p.unlink()
    idx.refresh(ledger.dir)
    assert idx.known_execs == set() and idx.orders == {}


def test_a_torn_final_line_is_not_consumed_until_complete(tmp_path: Path) -> None:
    _broker, ledger, router = _rig(tmp_path)
    _buy(router, 0)
    f = next(ledger.dir.glob("*.jsonl"))
    before = f.read_bytes()
    f.write_bytes(before + b'{"event": "RECON_BREAK", "payload": {"kind": "k", "key": "torn')
    idx = recon._index_for(ledger.dir)
    idx.refresh(ledger.dir)
    assert ("k", "torn") not in idx.known_breaks
    f.write_bytes(before + b'{"event": "RECON_BREAK", "payload": {"kind": "k", "key": "torn"}}\n')
    idx.refresh(ledger.dir)
    assert ("k", "torn") in idx.known_breaks


def test_order_latency_does_not_grow_with_ledger_length(tmp_path: Path) -> None:
    _broker, _ledger, router = _rig(tmp_path)

    def median_ms(n: int, start: int) -> float:
        ts = []
        for i in range(n):
            t = time.perf_counter()
            _buy(router, start + i)
            ts.append(time.perf_counter() - t)
        return sorted(ts)[len(ts) // 2] * 1e3

    median_ms(20, 0)                                   # warm
    early = median_ms(40, 20)
    for i in range(60, 1500):
        _buy(router, i)
    late = median_ms(40, 1500)
    # The old full re-read made `late` ~50x `early`. Allow generous noise, still far below that.
    assert late < early * 4 + 2.0, f"early {early:.2f} ms, late {late:.2f} ms"
