#!/usr/bin/env python3
"""Where does the time go in one order-run (one ``LiveMonitor.step``)?

Builds the real monitor with its real collaborators (real strategy, sizer, Router, ledger, PaperBroker,
MarketData + CandleCache, allocator bias, overlay/interpret/persistence hooks, alert formatter) over a
synthetic offline feed, wraps the functions that belong to each stage with an *exclusive-time* timer
(nested stages are subtracted from their parent, so nothing is counted twice), and reports the share of
wall time per stage. Product code is not modified; wrappers are installed at run time only.

Stages (the five asked for, plus the honest remainder):
  selection   asset-selection analytics: strategy signals, position sizing, allocator-bias lookup
  intel       intel feedback: overlay scalar, interpret() theses, persistence gate, graph-edge writes
  feed        market-feed processes: bars fetch + parse (MarketData), quotes, candle cache
  simdisplay  simulation and display: paper fills / mark-to-market / book accounting, alert formatting + output
  risk        risk validation: gate, heat/VaR aggregation, equity watch, kill-switch, order journal, audit ledger + recon
  other       time inside step() not inside any wrapped function (loop control, dict/pandas glue)

Usage: uv run python benchmarks/profile_order_run.py [--symbols 12] [--reps 7] [--steady 25] [--out PATH]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.disable(logging.CRITICAL)

STAGES = ["selection", "intel", "feed", "simdisplay", "risk"]
LABELS = {"selection": "Asset selection analyses", "intel": "Intel feedback", "feed": "Market-feed processes",
          "simdisplay": "Sim & display", "risk": "Risk validation", "other": "Loop glue (unattributed)"}


# ───────────────────────────── exclusive-time instrumentation ───────────────────────────── #

class Prof:
    def __init__(self) -> None:
        self.stack: list[list[Any]] = []          # [stage, sub, t0, child_ns]
        self.reset()

    def reset(self) -> None:
        self.excl: dict[tuple[str, str], int] = {}
        self.calls: dict[tuple[str, str], int] = {}

    def wrap(self, fn: Any, stage: str, sub: str) -> Any:
        prof = self

        def inner(*a: Any, **k: Any) -> Any:
            t0 = time.perf_counter_ns()
            frame = [stage, sub, t0, 0]
            prof.stack.append(frame)
            try:
                return fn(*a, **k)
            finally:
                prof.stack.pop()
                dt = time.perf_counter_ns() - t0
                key = (stage, sub)
                prof.excl[key] = prof.excl.get(key, 0) + dt - frame[3]
                prof.calls[key] = prof.calls.get(key, 0) + 1
                if prof.stack:
                    prof.stack[-1][3] += dt
        inner.__wrapped__ = fn        # type: ignore[attr-defined]
        return inner

    def patch(self, owner: Any, name: str, stage: str, sub: str) -> None:
        orig = getattr(owner, name)
        setattr(owner, name, self.wrap(orig, stage, sub))


# ───────────────────────────── offline rig ───────────────────────────── #

def build_rig(tmp: Path, n_symbols: int, prof: Prof, seed: int, preload_rows: int = 0) -> dict[str, Any]:
    os.environ.update({"STATE_DIR": str(tmp / "state"), "LOG_DIR": str(tmp / "logs"), "DATA_CACHE_DIR": str(tmp / "cache"),
                       "EXECUTION_MODE": "paper", "TOKEN_ENCRYPTION_KEY": "profile-key-not-a-secret",
                       "TRADING_YAML_PATH": str(tmp / "trading.yaml")})
    for d in ("state", "logs", "cache"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    from trading_live_claude.config.settings import get_settings
    get_settings.cache_clear()

    from trading_live_claude.analysis.universe import WALK_FORWARD_VALIDATED
    from trading_live_claude.audit.ledger import Ledger
    from trading_live_claude.brokers.models import Candle, Quote
    from trading_live_claude.brokers.paper import PaperBroker
    from trading_live_claude.data.cache import CandleCache
    from trading_live_claude.data.market import MarketData
    from trading_live_claude.execution.router import Router
    from trading_live_claude.intel.graph import append_edges, snapshot_to_edges
    from trading_live_claude.intel.interpret import interpret
    from trading_live_claude.intel.overlay import IntelSnapshot
    from trading_live_claude.intel.routing import OverlayProvider, PersistenceGate
    from trading_live_claude.monitor import live_loop, session
    from trading_live_claude.monitor.alerter import AlertConfig, Alerter
    from trading_live_claude.monitor.live_loop import LiveMonitor
    from trading_live_claude.risk.sizing import PositionSizer
    from trading_live_claude.strategies import STRATEGIES

    symbols = list(WALK_FORWARD_VALIDATED)[:n_symbols]
    rng = np.random.default_rng(seed)
    n_bars = 900
    series: dict[str, list[Candle]] = {}
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    idx = [end - timedelta(days=(n_bars - i)) for i in range(n_bars)]
    for s in symbols:   # steady uptrend with noise: a trend strategy is long, so entries fire on the first poll
        r = rng.normal(0.0012, 0.008, n_bars)
        close = 50 * np.exp(np.cumsum(r))
        cs = []
        for i, t in enumerate(idx):
            o = close[i - 1] if i else close[0]
            cs.append(Candle(start=t, end=t + timedelta(days=1), open=o, close=close[i],
                             high=max(o, close[i]) * 1.004, low=min(o, close[i]) * 0.996, volume=int(1e6)))
        series[s] = cs

    class Feed:
        name, venue = "feed", "paper"
        def accounts(self): return []
        def positions(self, _a): return []
        def equity(self, *a, **k): return 100_000.0
        def cancel_order(self, *a, **k): pass
        def place_order(self, o): o.id = 1; return o
        def candles(self, symbol, start, end_, interval="OneDay"):
            return [c for c in series[symbol] if c.start >= start]
        def quote(self, symbol):
            px = series[symbol][-1].close
            return Quote(symbol=symbol, symbolId=1, bidPrice=px * 0.9995, askPrice=px * 1.0005, lastTradePrice=px)
        def quotes(self, symbols_): return [self.quote(s) for s in symbols_]

    feed = Feed()
    paper = PaperBroker(feed, starting_equity=100_000.0, slippage_bps=5.0, fill_model="touch", journal_dir=tmp / "state")
    market = MarketData(paper, cache=CandleCache(tmp / "cache" / "numeraire_CAD"))
    ledger = Ledger(tmp / "state" / "ledger", stream="profile", mode="paper", session_id=paper.session_id)
    for k in range(preload_rows):     # an aged session: ledger rows from earlier orders, as a long run would hold
        ledger.append("RISK_CHECK", {"k": k, "symbol": "AAA", "accepted": True})
    router = Router.build_default(mode="paper", broker=paper, state_dir=tmp / "state", ledger=ledger,
                                  max_open_positions=n_symbols + 2, min_ticket_usd=100.0, cap_pct=0.5,
                                  max_position_notional_pct=0.2)

    # Intel: a real overlay provider and interpret() over a fixed snapshot (the WorldMonitor fetch is a
    # network call and is deliberately NOT simulated; see the report), plus a real persistence gate over a
    # populated graph journal.
    snap = IntelSnapshot(strategic_risk=61.0, energy_stress=0.4, as_of=datetime.now(UTC))
    overlay = OverlayProvider(lambda: snap, refresh_seconds=900.0, journal=False)
    overlay(symbols[0])
    graph = tmp / "state" / "intel_graph.jsonl"
    for k in range(300):
        append_edges(snapshot_to_edges(snap, poll_id=f"p{k}"), graph)
    gate = PersistenceGate(min_polls=5, graph_path=graph, max_age_hours=None)
    interpret_for = lambda: interpret(overlay.last_snapshot) if overlay.last_snapshot is not None else []  # noqa: E731
    bias = session.allocator_weight_bias(market, symbols, overlay)

    strat = STRATEGIES["ts_momentum"]()
    class Book:
        default = strat
        def name_for(self, _s): return "ts_momentum"
        def strategy_for(self, _s): return strat
    alerter = Alerter(AlertConfig())
    on_event = session.alert_emitter(alerter, Book(), label="[PAPER]", currency="CAD", emit=lambda _m: print(_m))

    mon = LiveMonitor(broker=paper, market=market, strategy=strat, sizer=PositionSizer(risk_pct=0.01), router=router,
                      account_number="PAPER-001", symbols=symbols, on_event=on_event, account_currency="CAD",
                      overlay_for=overlay, interpret_for=interpret_for, weight_bias_for=bias, persistence_for=gate,
                      risk_model="cvar", heat_aggregation="corr", forced_exits=True)

    # ── install timers ─────────────────────────────────────────────────────────────
    P = prof.patch
    # feed
    P(type(feed), "candles", "feed", "broker candles"); P(type(feed), "quote", "feed", "quotes")
    P(MarketData, "recent", "feed", "bars fetch+parse+cache")
    # selection
    P(type(strat), "generate_signals", "selection", "strategy signals")
    P(PositionSizer, "size", "selection", "position sizing")
    mon.weight_bias_for = prof.wrap(mon.weight_bias_for, "selection", "allocator bias lookup")
    # intel
    mon.overlay_for = prof.wrap(mon.overlay_for, "intel", "overlay scalar")
    mon.interpret_for = prof.wrap(mon.interpret_for, "intel", "interpret theses")
    mon.persistence_for = prof.wrap(mon.persistence_for, "intel", "persistence gate")
    P(LiveMonitor, "_emit_scaled_edge", "intel", "graph edge write")
    # risk
    P(Router, "_gate", "risk", "gate decision (all caps)")
    P(Router, "record_gate", "risk", "gate audit record")
    P(Router, "announce_intent", "risk", "intent audit record")
    P(live_loop, "per_trade_risk", "risk", "per-trade risk (CVaR)")
    P(live_loop, "portfolio_risk", "risk", "portfolio heat (corr)")
    P(LiveMonitor, "_ledger_signal", "risk", "signal audit record")
    from trading_live_claude.audit import recon
    P(recon, "report_order", "risk", "post-trade reconcile (incremental index)")
    from trading_live_claude.execution.journal import OrderJournal
    for m in ("order_intent", "rejected", "fill", "cancel"):
        P(OrderJournal, m, "risk", "order journal")
    if mon._equity_watch is not None:
        mon._equity_watch.observe = prof.wrap(mon._equity_watch.observe, "risk", "equity watch")
    # sim & display
    P(PaperBroker, "place_order", "simdisplay", "paper fill + book accounting")
    P(PaperBroker, "mark_to_market", "simdisplay", "mark-to-market + equity journal")
    P(PaperBroker, "equity", "simdisplay", "equity read")
    mon.on_event = prof.wrap(mon.on_event, "simdisplay", "alert format + output")
    return {"mon": mon, "symbols": symbols, "feed": feed, "ledger": ledger}


# ───────────────────────────── run + report ───────────────────────────── #

def run_step(rig: dict[str, Any], prof: Prof) -> dict[str, Any]:
    prof.reset()
    sink = io.StringIO()
    t0 = time.perf_counter_ns()
    with contextlib.redirect_stdout(sink):
        events = rig["mon"].step()
    wall = time.perf_counter_ns() - t0
    st = {s: sum(v for (a, _), v in prof.excl.items() if a == s) for s in STAGES}
    st["other"] = max(0, wall - sum(st.values()))
    subs = {f"{a}|{b}": v for (a, b), v in prof.excl.items()}
    calls = {f"{a}|{b}": v for (a, b), v in prof.calls.items()}
    return {"wall_ns": wall, "stages_ns": st, "subs_ns": subs, "calls": calls, "events": len(events),
            "fills": calls.get("simdisplay|paper fill + book accounting", 0),
            "intents": calls.get("risk|gate decision (all caps)", 0), "alert_events": len(events)}


def agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
    med = lambda xs: statistics.median(xs)  # noqa: E731
    wall = med([r["wall_ns"] for r in runs])
    stages = {s: med([r["stages_ns"][s] for r in runs]) for s in STAGES + ["other"]}
    tot = sum(stages.values())
    keys = sorted({k for r in runs for k in r["subs_ns"]})
    subs = {k: med([r["subs_ns"].get(k, 0) for r in runs]) for k in keys}
    calls = {k: med([r["calls"].get(k, 0) for r in runs]) for k in keys}
    return {"n": len(runs), "wall_ms": round(wall / 1e6, 2),
            "wall_ms_spread": [round(min(r["wall_ns"] for r in runs) / 1e6, 2), round(max(r["wall_ns"] for r in runs) / 1e6, 2)],
            "fills_per_run": med([r["fills"] for r in runs]), "intents_gated_per_run": med([r["intents"] for r in runs]),
            "stages": {s: {"ms": round(v / 1e6, 3), "pct": round(100 * v / tot, 1)} for s, v in stages.items()},
            "subs": {k: {"ms": round(v / 1e6, 3), "pct_of_wall": round(100 * v / tot, 1), "calls": calls[k]} for k, v in subs.items()}}


def render_md(res: dict[str, Any], path: Path) -> None:
    L: list[str] = []
    w = L.append
    c = res["config"]
    w("# Order-run time composition\n")
    w(f"One *order-run* = one `LiveMonitor.step()` poll over {c['symbols']} symbols. Real strategy (`{c['strategy']}`), sizer, Router, "
      f"audit ledger ({c['ledger']}), PaperBroker, MarketData + candle cache, allocator bias, overlay / interpret / persistence hooks, "
      f"CVaR + correlation heat, and alert formatter, over a synthetic in-process feed. Values are medians over {c['reps']} independent "
      f"rigs (seeded). Generated by `benchmarks/profile_order_run.py`; raw numbers in `results/order_run_composition.json`.\n")
    w("Timing is *exclusive*: when one wrapped stage runs inside another, the inner time is subtracted from the outer, so the "
      "percentages add to 100 %. \"Loop glue\" is whatever inside `step()` is not inside any wrapped function.\n")
    cases = [("fresh_session", "first", "A. First poll, orders placed (cold cache, empty ledger)"),
             ("fresh_session", "rejected", "B. Later poll: entry signal persists, gate re-evaluates, no fill"),
             ("aged_session", "first", f"C. First poll with orders when the ledger already holds {c['aged_ledger_rows']:,} rows (a long session)")]
    rows = []
    for part, key, title in cases:
        v = res[part].get(key)
        if v:
            rows.append((title, v))
    w("## Composition by stage (% of poll wall time)\n")
    w("| Case | Wall ms | Fills / intents gated | " + " | ".join(LABELS[s] for s in STAGES + ["other"]) + " |")
    w("|---|---|---|" + "---|" * (len(STAGES) + 1))
    for title, v in rows:
        w(f"| {title} | {v['wall_ms']:,.0f} | {v['fills_per_run']:.0f} / {v['intents_gated_per_run']:.0f} | "
          + " | ".join(f"{v['stages'][s]['pct']}% ({v['stages'][s]['ms']:,.1f} ms)" for s in STAGES + ["other"]) + " |")
    for title, v in rows:
        w(f"\n### {title}\n")
        w("| Stage | Component | ms | % of wall | Calls |")
        w("|---|---|---|---|---|")
        for k, x in sorted(v["subs"].items(), key=lambda kv: -kv[1]["ms"]):
            if x["ms"] < 0.01:
                continue
            st, sub = k.split("|")
            w(f"| {LABELS[st]} | {sub} | {x['ms']:,.2f} | {x['pct_of_wall']} | {x['calls']:.0f} |")
    b = res["fresh_session"].get("rejected")
    if b:
        q = b["subs"].get("feed|quotes", {}).get("calls", 0) + b["subs"].get("feed|broker candles", {}).get("calls", 0)
        w(f"\n## Sensitivity: what a real feed does to the mix (case B)\n")
        w(f"The feed here is in-process, so the *network* part of market-feed time is zero. Case B makes about **{q:.0f} network-bound calls** "
          "(quotes; bar fetches are served from the candle cache on repeat polls). The rows below ADD an assumed round trip per call to the "
          "measured compute. The round-trip values are **illustrative assumptions, not measurements**; measure yours on a paper IB/Kraken session.\n")
        w("| Assumed RTT per call | Poll wall ms | " + " | ".join(LABELS[s] for s in STAGES + ["other"]) + " |")
        w("|---|---|" + "---|" * (len(STAGES) + 1))
        base = {s: b["stages"][s]["ms"] for s in STAGES + ["other"]}
        for rtt in (0, 20, 100, 300):
            m = dict(base); m["feed"] += q * rtt
            tot = sum(m.values())
            w(f"| {rtt} ms | {tot:,.0f} | " + " | ".join(f"{100*m[s]/tot:.0f}%" for s in STAGES + ["other"]) + " |")
    w("\n## Reading this honestly\n")
    w("- **Not measured:** the WorldMonitor/overlay network fetch (it refreshes on a background thread every 900 s in a real session, so it is off the poll path), "
      "real broker order acknowledgement and fill latency (the paper broker fills in-process), real-terminal display cost, and the Telegram/SMTP send "
      "(alerts here format and print only).")
    w("- \"Sim & display\" is therefore paper-only cost; on a money session that slot becomes broker order round trip, which this suite cannot measure.")
    w("- Case C is a long session. Before the F-1 fix, the post-trade reconcile re-read the whole ledger on every order and took 85 % of this poll (1,239 ms). It now builds its index once from the existing rows (the single first-poll cost visible here) and reads only new bytes afterwards.")
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=12)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--steady", type=int, default=25)
    ap.add_argument("--aged-rows", type=int, default=20000)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "order_run_composition.json"))
    a = ap.parse_args()
    import structlog
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))

    def collect(preload: int) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {"first": [], "rejected": [], "idle": [], "fills": []}
        for rep in range(a.reps):
            tmp = Path(tempfile.mkdtemp(prefix="orderrun_"))
            prof = Prof()
            rig = build_rig(tmp, a.symbols, prof, seed=100 + rep, preload_rows=preload)
            out["first"].append(run_step(rig, prof))          # first poll: cold cache, entries placed
            for _ in range(a.steady):
                r = run_step(rig, prof)
                out["fills" if r["fills"] else "rejected" if r["intents"] else "idle"].append(r)
            for mod in [m for m in list(sys.modules) if m.startswith("trading_live_claude")]:
                del sys.modules[mod]          # class-level wrappers: fresh classes for the next rig
        return out

    fresh = collect(0)
    aged = collect(a.aged_rows)
    res = {"config": {"symbols": a.symbols, "reps": a.reps, "steady_polls_per_rep": a.steady, "strategy": "ts_momentum",
                      "risk_model": "cvar", "heat_aggregation": "corr", "ledger": "on (fsync)", "feed": "synthetic in-process",
                      "bars_per_symbol": 900, "aged_ledger_rows": a.aged_rows},
           "fresh_session": {k: (agg(v) if v else None) for k, v in fresh.items()},
           "aged_session": {k: (agg(v) if v else None) for k, v in aged.items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    render_md(res, ROOT / "benchmarks" / "ORDER_RUN_COMPOSITION.md")
    for part in ("fresh_session", "aged_session"):
        for k, v in res[part].items():
            if v:
                print(part, k, v["wall_ms"], "ms", v["n"], "runs", {x: y["pct"] for x, y in v["stages"].items()})


if __name__ == "__main__":
    main()
