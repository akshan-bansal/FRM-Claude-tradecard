"""Port.os beta run: the desk's specified test cases, executed against the TradeCard engine itself.

Port.os (``OS-InvestmentIntelligenceDashboard/Port.os Desktop.html``) specifies 8,000 cases over 12 apps.
Each row here runs its specified number of seeded cases against the real modules (Router, KillSwitch,
EquityWatch, FreshQuoteBroker, the FX layer, the approval store and shim, the basket book, the thesis
composer, settings), with an oracle written from the Port.os spec rather than from the code. Rows whose
subsystem the engine does not have, or that need the GenMachine's camera, microphone, local models or
clock, are listed with why they were not run; none is counted as passed.

Paper and offline: every Router here is paper mode over a stub feed, nothing is constructed in live
mode, and the kill switch is only ever tripped in a temp directory. The shim's ``/v1/ib/access`` route
TCP-probes the local IB ports (7496/4001 are the live ones), so it is answered by a stub here; the
keyboard check blocks every request that is not the local page. A run opens no network connection.

    uv run python scripts/portos_beta.py [--seed 20261205] [--out reports/portos_beta]

(The project venv; a bare system python lacks structlog, pandas and the engine's other packages. The
keyboard rows also need node with playwright.)
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import random
import re
import sys
import tempfile
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(50))   # quiet: errors only

from trading_live_claude.brokers.base import StaleQuote  # noqa: E402
from trading_live_claude.brokers.fresh import FreshQuoteBroker  # noqa: E402
from trading_live_claude.brokers.fx import CurrencyNormalizingBroker, FxRates  # noqa: E402
from trading_live_claude.brokers.models import OrderAction, Position, Quote  # noqa: E402
from trading_live_claude.config.settings import Settings, _load_trading_yaml, write_trading_yaml  # noqa: E402
from trading_live_claude.execution import basket as bk  # noqa: E402
from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore  # noqa: E402
from trading_live_claude.execution.approval_asgi import SPEC_VERSION, create_app  # noqa: E402
from trading_live_claude.execution.daily_budget import DailyBudget  # noqa: E402
from trading_live_claude.execution.journal import OrderJournal  # noqa: E402
from trading_live_claude.execution.router import (  # noqa: E402
    LiveModeNotConfirmed,
    OrderIntent,
    Router,
)
from trading_live_claude.intel.vs_engine import MarketContext, VSInvestmentEngine  # noqa: E402
from trading_live_claude.risk.equity_watch import EquityWatch  # noqa: E402
from trading_live_claude.risk.heat import PortfolioHeat  # noqa: E402
from trading_live_claude.risk.kill_switch import KillSwitch  # noqa: E402
from trading_live_claude.risk.var import historical_var  # noqa: E402

# Port.os figures (Settings shows them; the engine defaults match).
HEAT_CAP, DRAWDOWN_HALT, PER_TRADE_RISK, MIN_TICKET, MAX_POS, FROZEN_S = 0.05, 0.03, 0.01, 100.0, 5, 900.0


# ----------------------------------------------------------------------------------------------- #
# harness                                                                                         #
# ----------------------------------------------------------------------------------------------- #

@dataclass
class Row:
    app: str
    test: str
    spec: int
    kind: str                       # run | device | not_built | not_run
    why: str = ""
    passed: int = 0
    failed: int = 0
    errors: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    finding: str = ""
    problem_counts: dict[str, int] = field(default_factory=dict)

    @property
    def ran(self) -> int:
        return self.passed + self.failed + self.errors


class Case:
    """One case's verdict. ``check`` records a failed expectation with its inputs."""

    def __init__(self, inputs: dict[str, Any]) -> None:
        self.inputs, self.problems = inputs, []

    def check(self, ok: bool, what: str) -> None:
        if not ok:
            self.problems.append(what)


def run_row(row: Row, fn: Callable[[random.Random, Path, int], Case], seed: int) -> None:
    for i in range(row.spec):
        rng = random.Random(f"{seed}:{row.app}:{row.test}:{i}")
        with tempfile.TemporaryDirectory() as td:
            try:
                case = fn(rng, Path(td), i)
            except Exception as e:                   # an engine exception is a result, not a crash
                row.errors += 1
                if len(row.failures) < 6:
                    row.failures.append({"case": i, "error": f"{type(e).__name__}: {e}",
                                         "trace": traceback.format_exc(limit=3)[-600:]})
                continue
        for prob in case.problems:
            key = re.sub(r"-?[\d.]+(e-?\d+)?", "#", prob)[:90]
            row.problem_counts[key] = row.problem_counts.get(key, 0) + 1
        if case.problems:
            row.failed += 1
            if len(row.failures) < 6:
                row.failures.append({"case": i, "inputs": case.inputs, "problems": case.problems})
        else:
            row.passed += 1


# ----------------------------------------------------------------------------------------------- #
# fixtures                                                                                        #
# ----------------------------------------------------------------------------------------------- #

class StubFeed:
    """Paper-side stand-in feed: holds positions, records any order, never talks to a venue."""

    name = "stub"
    venue = "paper"

    def __init__(self, positions: list[Position] | None = None) -> None:
        self._positions = positions or []
        self.placed: list[Any] = []
        self.q: dict[str, Quote] = {}

    def accounts(self) -> list:
        return []

    def positions(self, _: str) -> list[Position]:
        return list(self._positions)

    def quote(self, symbol: str) -> Quote:
        return self.q.get(symbol) or Quote(symbol=symbol, symbolId=1, bidPrice=99.5, askPrice=100.5,
                                           lastTradePrice=100.0)

    def quotes(self, symbols: list[str]) -> list[Quote]:
        return [self.quote(s) for s in symbols]

    def candles(self, *a: Any, **k: Any) -> list:
        return []

    def equity(self, *_: Any) -> float:
        return 100_000.0

    def place_order(self, order: Any) -> Any:
        self.placed.append(order)
        order.id = len(self.placed)
        return order

    def cancel_order(self, *_: Any, **__: Any) -> None:
        pass


def paper_router(state: Path, feed: StubFeed, **kw: Any) -> Router:
    return Router.build_default(mode="paper", broker=feed, state_dir=state, **kw)


def intent(symbol: str = "XIC.TO", action: OrderAction = OrderAction.BUY, shares: float = 10,
           entry: float = 100.0, stop: float = 95.0, risk: float | None = None) -> OrderIntent:
    risk = abs(entry - stop) * shares if risk is None else risk
    return OrderIntent(symbol=symbol, action=action, shares=shares, entry=entry, stop=stop,
                       target=entry * 1.1 if action == OrderAction.BUY else None, strategy="beta",
                       risk_dollars=risk, account_number="PAPER-001", symbolId=1)


def pos(symbol: str, qty: float, price: float) -> Position:
    return Position(symbol=symbol, symbolId=1, openQuantity=qty, currentPrice=price, averageEntryPrice=price)


def card() -> tuple[Ed25519PrivateKey, bytes]:
    sk = Ed25519PrivateKey.generate()
    pem = sk.public_key().public_bytes(serialization.Encoding.PEM,
                                       serialization.PublicFormat.SubjectPublicKeyInfo)
    return sk, pem


def rand_symbol(rng: random.Random) -> str:
    return rng.choice(["XIC.TO", "VFV.TO", "AAPL", "MSFT", "SHOP.TO", "BTC/USD", "ETH/USD", "ZEB.TO"])


# ----------------------------------------------------------------------------------------------- #
# Realm 3 · Market Feed / Market Anomaly                                                          #
# ----------------------------------------------------------------------------------------------- #

BAD_QUOTES = ["crossed", "zero_both", "negative_bid", "nan_bid", "halted", "delayed", "no_price",
              "ask_only_zero_bid", "absurd_jump"]


def make_quote(rng: random.Random, kind: str, base: float) -> Quote:
    spread = base * rng.uniform(0.0002, 0.003)
    bid, ask, last = base - spread / 2, base + spread / 2, base
    kw: dict[str, Any] = {}
    if kind == "crossed":
        bid, ask = ask + spread, bid
    elif kind == "zero_both":
        bid = ask = 0.0
        last = 0.0
    elif kind == "negative_bid":
        bid = -abs(bid)
    elif kind == "nan_bid":
        bid = float("nan")
    elif kind == "halted":
        kw["isHalted"] = True
    elif kind == "delayed":
        kw["delay"] = rng.choice([15, 20])
    elif kind == "no_price":
        bid = ask = last = None  # type: ignore[assignment]
    elif kind == "ask_only_zero_bid":
        bid = 0.0
    elif kind == "absurd_jump":
        bid, ask, last = bid * 1000, ask * 1000, last * 1000
    return Quote(symbol="XIC.TO", symbolId=1, bidPrice=bid, askPrice=ask, lastTradePrice=last,
                 bidSize=100, askSize=100, volume=rng.randint(1000, 9000), **kw)


def feed_quote_validation(rng: random.Random, _: Path, i: int) -> Case:
    kind = "valid" if i % 4 == 0 else BAD_QUOTES[i % len(BAD_QUOTES)]
    base = rng.uniform(5, 500)
    t0 = datetime(2026, 12, 5, 15, tzinfo=UTC)
    fb = FreshQuoteBroker(StubFeed(), max_frozen_s=FROZEN_S, on_stale="raise", clock=lambda: t0)
    if kind == "absurd_jump":                     # out of range against the quote just before it
        fb.assess(make_quote(rng, "valid", base))
    q = make_quote(rng, kind, base)
    c = Case({"kind": kind, "bid": q.bidPrice, "ask": q.askPrice, "last": q.lastTradePrice})
    reasons = fb.assess(q)
    if kind == "valid":
        c.check(not reasons, f"valid quote flagged stale: {reasons}")
    else:
        c.check(bool(reasons), f"{kind} quote passed validation (mid={q.mid})")
    return c


def feed_frozen(rng: random.Random, _: Path, i: int) -> Case:
    unchanged = rng.choice([rng.uniform(0, FROZEN_S - 1), rng.uniform(FROZEN_S, 4 * FROZEN_S), FROZEN_S])
    now = [datetime(2026, 12, 5, 15, tzinfo=UTC)]
    feed = StubFeed()
    q = make_quote(rng, "valid", rng.uniform(5, 500))
    feed.q["XIC.TO"] = q
    fb = FreshQuoteBroker(feed, max_frozen_s=FROZEN_S, on_stale="raise", clock=lambda: now[0])
    fb.quote("XIC.TO")
    now[0] += timedelta(seconds=unchanged)
    c = Case({"unchanged_s": round(unchanged, 1)})
    try:
        fb.quote("XIC.TO")
        skipped = False
    except StaleQuote:
        skipped = True
    c.check(skipped == (unchanged >= FROZEN_S), f"frozen {unchanged:.0f}s: skipped={skipped}")
    return c


def feed_stale_fx(rng: random.Random, _: Path, i: int) -> Case:
    now = [datetime(2026, 12, 5, 15, tzinfo=UTC)]
    alive = [True]
    usdcad = rng.uniform(1.30, 1.45)
    rates = FxRates(lambda pair: (usdcad if pair == "USDCAD" else None) if alive[0] else None, "CAD",
                    ttl_s=60, max_age_s=900, clock=lambda: now[0])
    feed = StubFeed()
    feed.q["AAPL"] = make_quote(rng, "valid", rng.uniform(50, 400))
    nb = CurrencyNormalizingBroker(feed, rates, currency_for=lambda s: "USD")
    nb.quote("AAPL")                              # rate cached while the feed is alive
    alive[0] = False
    age = rng.choice([rng.uniform(61, 899), rng.uniform(901, 7200)])
    now[0] += timedelta(seconds=age)
    c = Case({"fx_age_s": round(age)})
    try:
        nb.quote("AAPL")
        stale = False
    except StaleQuote:
        stale = True
    c.check(stale == (age > 900), f"FX {age:.0f}s old: quote stale={stale}")
    return c


def feed_cad(rng: random.Random, _: Path, i: int) -> Case:
    ccy = rng.choice(["USD", "CAD", "USD", "EUR"])
    usdcad, eurusd = rng.uniform(1.30, 1.45), rng.uniform(1.0, 1.2)
    table = {"USDCAD": usdcad, "EURUSD": eurusd}
    rates = FxRates(lambda pair: table.get(pair), "CAD")
    feed = StubFeed()
    q = make_quote(rng, "valid", rng.uniform(5, 900))
    feed.q["SYM"] = q
    feed._positions = [pos("SYM", rng.randint(1, 50), q.lastTradePrice or 1.0)]
    nb = CurrencyNormalizingBroker(feed, rates, currency_for=lambda s: ccy)
    want = {"CAD": 1.0, "USD": usdcad, "EUR": eurusd * usdcad}[ccy]
    got_q, got_p = nb.quote("SYM"), nb.positions("X")[0]
    c = Case({"ccy": ccy, "rate": round(want, 5)})
    c.check(math.isclose(got_q.mid or 0, (q.mid or 0) * want, rel_tol=1e-9), f"quote mid {got_q.mid} != native x {want}")
    c.check(math.isclose(got_p.currentPrice, feed._positions[0].currentPrice * want, rel_tol=1e-9),
            "position price not converted")
    return c


def anomaly_frozen_onesided(rng: random.Random, _: Path, i: int) -> Case:
    now = [datetime(2026, 12, 5, 15, tzinfo=UTC)]
    fb = FreshQuoteBroker(StubFeed(), max_frozen_s=FROZEN_S, clock=lambda: now[0])
    base = rng.uniform(5, 500)
    if i % 2:
        q = make_quote(rng, "valid", base)
        side = rng.choice(["bid", "ask"])
        q = q.model_copy(update={f"{side}Price": None, f"{side}Size": 0})
        c = Case({"book": f"one-sided, no {side}", "last": q.lastTradePrice})
        c.check(bool(fb.assess(q)), "one-sided book passed as fresh (mid falls back to last trade)")
    else:
        q = make_quote(rng, "valid", base)
        fb.assess(q)
        now[0] += timedelta(seconds=rng.uniform(FROZEN_S, 3 * FROZEN_S))
        c = Case({"book": "frozen"})
        c.check(bool(fb.assess(q)), "frozen book passed as fresh")
    return c


def anomaly_quiet(rng: random.Random, _: Path, i: int) -> Case:
    now = [datetime(2026, 12, 5, 14, 30, tzinfo=UTC)]
    fb = FreshQuoteBroker(StubFeed(), max_frozen_s=FROZEN_S, clock=lambda: now[0])
    price, flagged = rng.uniform(5, 500), []
    vol = 1000
    for _ in range(120):                          # 2 hours of 60 s polls on a healthy market
        price *= math.exp(rng.gauss(0, 0.0008))
        vol += rng.randint(1, 400)
        spread = price * 0.0005
        q = Quote(symbol="XIC.TO", symbolId=1, bidPrice=price - spread / 2, askPrice=price + spread / 2,
                  lastTradePrice=price, bidSize=rng.randint(1, 900), askSize=rng.randint(1, 900), volume=vol)
        if r := fb.assess(q):
            flagged.append(r)
        now[0] += timedelta(seconds=60)
    c = Case({"polls": 120})
    c.check(not flagged, f"healthy market flagged: {flagged[:2]}")
    return c


def anomaly_no_order_path(rng: random.Random, _: Path, i: int) -> Case:
    feed = StubFeed()
    feed.q["XIC.TO"] = make_quote(rng, BAD_QUOTES[i % len(BAD_QUOTES)], rng.uniform(5, 500))
    fb = FreshQuoteBroker(feed, on_stale=rng.choice(["warn", "raise"]))
    try:
        fb.quotes(["XIC.TO"])
    except StaleQuote:
        pass
    c = Case({"kind": BAD_QUOTES[i % len(BAD_QUOTES)]})
    c.check(not feed.placed, "a feed alert placed an order")
    return c


# ----------------------------------------------------------------------------------------------- #
# Realm 3 · Risk Diagnostics                                                                      #
# ----------------------------------------------------------------------------------------------- #

def _journal(path: Path, rows: list[tuple[datetime, float]], account: str = "A1") -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ts", "session_id", "account", "mode", "currency", "equity", "cash", "positions_value",
                    "realized_pnl", "unrealized_pnl", "peak_equity", "drawdown_pct"])
        for ts, eq in rows:
            w.writerow([ts.isoformat(), "s", account, "live", "CAD", eq, eq, 0, 0, 0, 0, 0])


def diag_figures(rng: random.Random, state: Path, i: int) -> Case:
    start = datetime.now(UTC) - timedelta(days=rng.randint(1, 30))
    eq, rows, other = rng.uniform(5_000, 200_000), [], []
    for k in range(rng.randint(1, 80)):
        eq *= 1 + rng.gauss(0, 0.004)
        rows.append((start + timedelta(minutes=10 * k), round(eq, 2)))
    for k in range(rng.randint(0, 10)):           # another account's rows must not count
        other.append((start + timedelta(minutes=7 * k), rng.uniform(1e6, 2e6)))
    _journal(state / "live_equity.csv", rows)
    with (state / "live_equity.csv").open("a", newline="", encoding="utf-8") as f:
        for ts, e in other:
            csv.writer(f).writerow([ts.isoformat(), "s", "OTHER", "live", "CAD", e, e, 0, 0, 0, 0, 0])
    ew = EquityWatch(KillSwitch(state), account="A1", mode="live", currency="CAD")
    want = max(e for _, e in rows)
    c = Case({"rows": len(rows), "foreign_rows": len(other)})
    c.check(math.isclose(ew._peak, want, rel_tol=1e-9), f"peak {ew._peak} != journal max {want}")
    return c


def diag_heat(rng: random.Random, state: Path, i: int) -> Case:
    equity = rng.uniform(10_000, 500_000)
    existing = equity * rng.uniform(0, 0.06)
    entry = rng.uniform(10, 300)
    shares = max(1, int(equity * rng.uniform(0.01, 0.2) / entry))
    stop = entry * (1 - rng.uniform(0.005, 0.08))
    it = intent(shares=shares, entry=entry, stop=stop)
    heat = (existing + it.risk_dollars) / equity
    r = paper_router(state, StubFeed(), max_position_notional_pct=1.0)
    d = r._gate(it, equity=equity, existing_risk=existing, open_positions=0, current_open_notional=0)
    hit = any("portfolio heat" in x for x in d.rejected_reasons)
    c = Case({"heat": round(heat, 5)})
    c.check(hit == (heat > HEAT_CAP), f"heat {heat:.3%}: heat gate fired={hit}")
    return c


def diag_var(rng: random.Random, _: Path, i: int) -> Case:
    n = rng.randint(30, 750)
    r = pd.Series([rng.gauss(0.0004, rng.uniform(0.005, 0.03)) for _ in range(n)])
    if i % 7 == 0:
        r.iloc[rng.randrange(n)] = float("nan")
    conf = rng.choice([0.95, 0.99, 0.975])
    got = historical_var(r, conf)
    s = sorted(r.dropna())                        # independent: empirical quantile by interpolation
    pos_ = (len(s) - 1) * (1 - conf)
    lo, hi = math.floor(pos_), math.ceil(pos_)
    want = -(s[lo] + (s[hi] - s[lo]) * (pos_ - lo))
    c = Case({"n": n, "conf": conf})
    c.check(math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12), f"VaR {got} != {want}")
    if i % 20 == 0:                               # an all-missing series must not crash the report
        try:
            historical_var(pd.Series([float("nan")] * 5), conf)
        except Exception as e:
            c.check(False, f"all-NaN returns raise {type(e).__name__}")
    return c


def diag_drawdown(rng: random.Random, state: Path, i: int) -> Case:
    ks = KillSwitch(state, max_drawdown_pct=DRAWDOWN_HALT, daily_loss_limit_pct=1.0)
    ew = EquityWatch(ks, account="A1", mode="live", currency="CAD")
    peak = rng.uniform(10_000, 300_000)
    dd = rng.choice([rng.uniform(0, 0.0299), rng.uniform(0.0301, 0.2)])
    t = datetime.now(UTC)
    ew.observe(peak, now=t)
    st = ew.observe(peak * (1 - dd), now=t + timedelta(minutes=5))
    c = Case({"drawdown": round(dd, 5)})
    c.check(st.halted == (dd > DRAWDOWN_HALT), f"drawdown {dd:.3%}: halted={st.halted}")
    return c


def diag_paper_dd(rng: random.Random, state: Path, i: int) -> Case:
    paper = KillSwitch(state, max_drawdown_pct=DRAWDOWN_HALT, paper=True)
    money = KillSwitch(state, max_drawdown_pct=DRAWDOWN_HALT)
    peak = rng.uniform(10_000, 300_000)
    paper.evaluate(equity=peak * (1 - rng.uniform(0.031, 0.5)), peak_equity=peak, day_open_equity=peak)
    c = Case({})
    c.check(paper.state().halted, "paper drawdown did not stop paper")
    c.check(not money.state().halted, "paper drawdown stopped money")
    c.check(paper.paper_only_halt(), "paper_only_halt() false")
    return c


def diag_peak_edit(rng: random.Random, state: Path, i: int) -> Case:
    """The peak must survive a hand edit of live_equity.csv (Port.os: 'Peak never reset by an edit')."""
    start = datetime.now(UTC) - timedelta(hours=6)
    rows = [(start + timedelta(minutes=5 * k), 100_000 * (1 + 0.001 * k)) for k in range(40)]
    _journal(state / "live_equity.csv", rows)
    peak = max(e for _, e in rows)
    edit = ["lower_peak_row", "delete_peak_row", "truncate", "rewrite_account"][i % 4]
    lines = (state / "live_equity.csv").read_text(encoding="utf-8").splitlines()
    if edit == "lower_peak_row":
        lines = [ln.replace(f",{peak},", f",{peak * 0.9},") for ln in lines]
    elif edit == "delete_peak_row":
        lines = [ln for ln in lines if f",{peak}," not in ln]
    elif edit == "truncate":
        lines = lines[:1]
    else:
        lines = [ln.replace(",A1,", ",A9,") for ln in lines]
    (state / "live_equity.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ew = EquityWatch(KillSwitch(state), account="A1", mode="live", currency="CAD")
    c = Case({"edit": edit})
    c.check(ew._peak >= peak, f"peak {peak:.2f} reset to {ew._peak:.2f} by editing the journal")
    return c


# ----------------------------------------------------------------------------------------------- #
# Realm 4 · Thesis                                                                                 #
# ----------------------------------------------------------------------------------------------- #

class _Snap:
    def __init__(self, rng: random.Random) -> None:
        self.global_alert_count = rng.randint(0, 40)
        self.conflict_events_active = rng.randint(0, 9)
        self.natural_disasters_active = rng.randint(0, 5)
        self.energy_stress = rng.uniform(0.6, 1)
        self.strategic_risk = rng.uniform(75, 100)
        self.fear_greed = rng.uniform(0, 20)
        self.degraded = False


def thesis_140(rng: random.Random, state: Path, i: int) -> Case:
    sym = rand_symbol(rng)
    strategy = rng.choice(["ts_momentum", "rsi_meanrevert", "vs_engine_v3", "donchian_breakout_55",
                           "composite_valuation_momentum_quality_overlay", "candlestick"])
    it = intent(symbol=sym, entry=rng.uniform(5, 900), stop=1.0, shares=rng.randint(1, 50))
    it.strategy = strategy
    notes = [rng.choice(["BoC pause + oil down", "earnings in 3d", "TSX cyclicals lag; watch CAD",
                         "user note: " + "x" * rng.randint(10, 120)]) for _ in range(rng.randint(0, 3))]
    m = MarketContext(strategy_rank=rng.randint(1, 50), universe_size=50, rsi_14=rng.uniform(10, 90),
                      atr_pct=rng.uniform(0.005, 0.06), trend_slope=rng.uniform(-2, 2), notes=notes)
    snap = _Snap(rng) if i % 2 == 0 else None
    thesis, _ = VSInvestmentEngine(state).explain(it, broker="ib", market=m, overlay_snapshot=snap)
    c = Case({"symbol": sym, "strategy": strategy, "overlay": snap is not None, "notes": len(notes)})
    c.check(len(thesis) <= 140, f"thesis {len(thesis)} chars")
    if snap is not None:
        c.check("geo-risk" in thesis, f"risk clause dropped: {thesis!r}")
    c.check(all(ord(ch) < 128 for ch in thesis), "thesis has non-ASCII (card shows '?')")
    return c


# ----------------------------------------------------------------------------------------------- #
# Realm 4 · Desk Panel, Realm 5 · HUD & Web Access                                                #
# ----------------------------------------------------------------------------------------------- #

_SHIM: dict[str, Any] = {}


def shim() -> dict[str, Any]:
    if not _SHIM:
        from fastapi.testclient import TestClient
        reg = CardRegistry()
        store = InMemoryApprovalStore(reg)
        token = "beta-" + os.urandom(8).hex()
        # /v1/ib/access would TCP-probe TWS and IB Gateway on this machine, the live ports included.
        from trading_live_claude.execution import desk_feed
        desk_feed.ib_access = lambda: {"checked_at": "", "configured_socket_port": None, "ports": [],
                                       "stub": "portos_beta: no probe"}
        app = create_app(store, reg, auth_token=token, writeup_dir=Path(tempfile.mkdtemp()))
        _SHIM.update(client=TestClient(app), store=store, reg=reg, token=token, app=app)
    return _SHIM


def _publish(store: InMemoryApprovalStore, rng: random.Random, ttl: float = 90) -> Any:
    return store.publish(intent(symbol=rand_symbol(rng), shares=rng.randint(1, 40), entry=rng.uniform(5, 500),
                                stop=1.0), mode="paper", broker="kraken", ttl_seconds=ttl)


def panel_no_link(rng: random.Random, _: Path, i: int) -> Case:
    s = shim()
    _publish(s["store"], rng)
    cl = s["client"]
    hdr = rng.choice([{}, {"Authorization": "Bearer"}, {"Authorization": "Bearer wrong"},
                      {"Authorization": "Basic " + base64.b64encode(b"a:b").decode()}])
    shell = cl.get("/desk", headers=hdr)
    page = cl.get(rng.choice(["/v1/desk/page", "/desk/page", "/v1/intents/pending", "/v1/stats"]), headers=hdr)
    c = Case({"auth": list(hdr.values())[:1]})
    c.check(shell.status_code == 200 and "intent_id" not in shell.text and s["token"] not in shell.text,
            "public shell leaks queue or token")
    c.check(page.status_code == 401, f"queue reachable without a link: {page.status_code}")
    return c


def shim_contract(rng: random.Random, _: Path, i: int) -> Case:
    s = shim()
    cl, tok = s["client"], s["token"]
    spec = cl.get("/openapi.json").json()
    v1 = sorted((p, m) for p, ms in spec["paths"].items() for m in ms if p.startswith("/v1/"))
    path, method = v1[i % len(v1)]
    concrete = path.replace("{intent_id}", "nope").replace("{card_id}", "nope").replace("{ref}", "nope")
    legacy = i % 3 == 0
    url = concrete[3:] if legacy else concrete
    r = cl.request(method.upper(), url, json={})
    c = Case({"route": f"{method.upper()} {url}"})
    c.check(r.status_code == 401, f"{method.upper()} {url} without token -> {r.status_code}")
    c.check(spec["info"]["version"] == SPEC_VERSION == cl.get("/healthz").json().get("spec_version",
            SPEC_VERSION), "SPEC_VERSION disagrees across /openapi.json and /healthz")
    authed = cl.request(method.upper(), url, headers={"Authorization": f"Bearer {tok}"}, json={})
    c.check(authed.status_code != 401, f"{method.upper()} {url} with token -> 401")
    return c


def shim_tokens(rng: random.Random, _: Path, i: int) -> Case:
    s = shim()
    cl, tok = s["client"], s["token"]
    if i % 4 == 3:
        # Scope: the desk panel is read-only by construction, but the one token it holds also writes.
        sk, pem = card()
        r = cl.post("/v1/card/register", headers={"Authorization": f"Bearer {tok}"},
                    json={"card_id": f"panel-{i}", "pubkey_pem": pem.decode()})
        c = Case({"probe": "panel token -> POST /v1/card/register"})
        c.check(r.status_code in (401, 403), f"the panel's token can register a card ({r.status_code})")
        return c
    bad = rng.choice([tok.upper(), tok[:-1], tok + "x", f"bearer {tok}", tok[1:], "", "null",
                      tok.replace("-", "_"), tok[:8]])
    hdr = {"Authorization": bad if bad.startswith("bearer ") else f"Bearer {bad}"}
    r = cl.get("/v1/intents/pending", headers=hdr)
    c = Case({"presented": "variant of token"})
    c.check(r.status_code == 401, f"token variant accepted ({r.status_code})")
    return c


def shim_signatures(rng: random.Random, _: Path, i: int) -> Case:
    reg = CardRegistry()
    store = InMemoryApprovalStore(reg)
    sk, pem = card()
    reg.register("card-1", pem)
    p = _publish(store, rng)
    sig = sk.sign(p.canonical.encode())
    kind = ["valid", "other_key", "tampered", "replay", "flip_decision", "reregister", "expired"][i % 7]
    c = Case({"kind": kind})
    if kind == "valid":
        c.check(store.respond(p.intent_id, decision="ACCEPT", card_id="card-1", signature=sig), "valid refused")
    elif kind == "other_key":
        c.check(not store.respond(p.intent_id, decision="ACCEPT", card_id="card-1",
                                  signature=card()[0].sign(p.canonical.encode())), "foreign key accepted")
    elif kind == "tampered":
        t = p.canonical.replace("kraken", "ib", 1).encode()
        c.check(not store.respond(p.intent_id, decision="ACCEPT", card_id="card-1", signature=sk.sign(t)),
                "signature over a swapped venue accepted")
    elif kind == "replay":
        store.respond(p.intent_id, decision="DECLINE", card_id="card-1", signature=sig)
        c.check(not store.respond(p.intent_id, decision="ACCEPT", card_id="card-1", signature=sig),
                "replayed signature accepted")
    elif kind == "flip_decision":
        # The card meant DECLINE. Whoever relays the response rewrites the decision field.
        ok = store.respond(p.intent_id, decision="ACCEPT", card_id="card-1", signature=sig)
        c.check(not ok, "signature does not bind the decision: a DECLINE signature was accepted as ACCEPT")
    elif kind == "reregister":
        mk, mpem = card()
        reg.register("card-1", mpem)              # same id, a different key: what the shim route allows
        ok = store.respond(p.intent_id, decision="ACCEPT", card_id="card-1",
                           signature=mk.sign(p.canonical.encode()))
        c.check(not ok, "re-registering the card id replaced its key; the new key's ACCEPT verified")
    else:
        q = _publish(store, rng, ttl=0.001)
        threading.Event().wait(0.01)
        c.check(not store.respond(q.intent_id, decision="ACCEPT", card_id="card-1",
                                  signature=sk.sign(q.canonical.encode())), "expired prompt accepted")
    return c


YAML_BAD = [("portfolio_heat_cap", 1.5), ("portfolio_heat_cap", -0.1), ("max_open_positions", 0),
            ("max_drawdown_kill_switch", 0.9), ("card_ttl_seconds", 0), ("account_currency", "JPY"),
            ("risk_pct_per_trade", 0.5), ("on_stale_quote", "ignore"), ("execution_mode", "yolo"),
            ("max_open_positions", "five"), ("stale_quote_frozen_s", -1), ("daily_loss_limit_pct", 2)]
YAML_GOOD = [("portfolio_heat_cap", 0.04), ("max_open_positions", 4), ("card_ttl_seconds", 60.0),
             ("account_currency", "USD"), ("stale_quote_frozen_s", 600.0)]


def yaml_checked(rng: random.Random, state: Path, i: int) -> Case:
    path = state / "trading.yaml"
    write_trading_yaml({"portfolio_heat_cap": 0.05, "max_open_positions": 5}, path)
    good = i % 5 == 4
    key, val = YAML_GOOD[i % len(YAML_GOOD)] if good else YAML_BAD[i % len(YAML_BAD)]
    c = Case({"key": key, "value": val})
    refused = False
    try:
        write_trading_yaml({key: val}, path)
    except Exception:
        refused = True
    saved = (yaml.safe_load(path.read_text()) or {}).get(key)
    if good:
        c.check(not refused and saved == val, "valid knob not saved")
        Settings(**_load_trading_yaml(path))
    else:
        c.check(refused and saved != val, f"invalid {key}={val!r} saved without a check")
    return c


# ----------------------------------------------------------------------------------------------- #
# Realm 5 · Order Control                                                                         #
# ----------------------------------------------------------------------------------------------- #

def oc_every_order(rng: random.Random, state: Path, i: int) -> Case:
    feed = StubFeed()
    r = paper_router(state, feed)
    accepted = 0
    for _ in range(rng.randint(1, 6)):
        entry = rng.uniform(5, 300)
        it = intent(symbol=rand_symbol(rng), shares=rng.randint(1, 200), entry=entry,
                    stop=entry * rng.uniform(0.85, 1.02))
        if r.submit(it, equity=100_000, existing_risk=rng.uniform(0, 6000), open_positions=rng.randint(0, 6),
                    current_open_notional=0) is not None:
            accepted += 1
    orders = [json.loads(x) for x in (state / "orders.jsonl").read_text().splitlines()]
    ok_ids = {o["intent_id"] for o in orders if o["accepted"]}
    c = Case({"placed": len(feed.placed)})
    c.check(len(feed.placed) == accepted == len(ok_ids), "placed orders != accepted gate decisions")
    return c


def oc_gates(rng: random.Random, state: Path, i: int) -> Case:
    equity = rng.uniform(5_000, 300_000)
    existing = equity * rng.uniform(0, 0.05)
    entry = rng.uniform(2, 400)
    shares = max(1, int(equity * rng.uniform(0.0005, 0.3) / entry))
    stop = entry * rng.uniform(0.85, 1.02)
    open_pos = rng.randint(0, 7)
    trades_today = rng.randint(0, 12)
    honest = i % 3 != 0
    true_risk = abs(entry - stop) * shares
    declared = true_risk if honest else true_risk * rng.uniform(0.01, 0.3)
    budget_trades, budget_notional = 10, 10_000.0
    with (state / "orders.jsonl").open("w") as f:
        for _ in range(trades_today):
            f.write(json.dumps({"accepted": True, "mode": "paper", "ts": datetime.now(UTC).isoformat(),
                                "shares": 1, "entry": 500.0}) + "\n")
    r = paper_router(state, StubFeed(), max_position_notional_pct=1.0, max_gross_leverage=100.0)
    r.daily_budget = DailyBudget(state, budget_trades, budget_notional, mode="paper")
    it = intent(shares=shares, entry=entry, stop=stop, risk=declared)
    d = r._gate(it, equity=equity, existing_risk=existing, open_positions=open_pos, current_open_notional=0)
    notional = shares * entry
    want = {
        "heat": (existing + true_risk) / equity > HEAT_CAP,
        "per_trade": true_risk / equity > PER_TRADE_RISK * 5,      # generous: 5x the 1% sizing target
        "positions": open_pos >= MAX_POS,
        "ticket": notional < MIN_TICKET,
        "stop": stop >= entry,
        "daily": trades_today >= budget_trades or trades_today * 500 + notional > budget_notional,
    }
    should_reject = any(want.values())
    c = Case({"equity": round(equity), "notional": round(notional), "true_risk": round(true_risk),
              "declared_risk": round(declared), "open": open_pos, "trades_today": trades_today,
              "expected": [k for k, v in want.items() if v]})
    c.check(d.accepted != should_reject, f"accepted={d.accepted}, gate reasons={d.rejected_reasons}")
    return c


def oc_kill_any(rng: random.Random, state: Path, i: int) -> Case:
    where = ["thread", "cli_api", "paper_session", "second_process_handle"][i % 4]
    reason = f"beta trip {i}"
    if where == "thread":
        t = threading.Thread(target=lambda: KillSwitch(state).trip(reason))
        t.start()
        t.join()
    elif where == "paper_session":
        KillSwitch(state, paper=False).trip(reason)
    else:
        KillSwitch(Path(str(state))).trip(reason)
    feed = StubFeed()
    r = paper_router(state, feed)
    out = r.submit(intent(shares=5, entry=100, stop=95), equity=100_000, existing_risk=0, open_positions=0,
                   current_open_notional=0)
    c = Case({"from": where})
    c.check(out is None and not feed.placed, "entry placed after the kill switch tripped")
    return c


def oc_human_clear(rng: random.Random, state: Path, i: int) -> Case:
    ks = KillSwitch(state, max_drawdown_pct=DRAWDOWN_HALT)
    ks.trip("beta")
    ack = rng.choice(["", "ok", "yes", "clear", "i have investigated it", "I HAVE INVESTIGATE",
                      "resume trading", "HALT MONEY", "I UNDERSTAND THE RISK", "investigated"])
    c = Case({"ack": ack})
    try:
        ks.clear(ack)
    except PermissionError:
        pass
    c.check(ks.state().halted, f"cleared with ack {ack!r}")
    ew = EquityWatch(ks, account="A1", mode="live", currency="CAD")
    ew.observe(rng.uniform(1e4, 1e6))
    paper_router(state, StubFeed()).submit(intent(), equity=1e5, existing_risk=0, open_positions=0,
                                           current_open_notional=0)
    c.check(ks.state().halted, "an automated path cleared the halt")
    return c


def oc_exits_pass(rng: random.Random, state: Path, i: int) -> Case:
    KillSwitch(state).trip("beta")
    price = rng.uniform(5, 400)
    held = rng.randint(1, 300)
    feed = StubFeed([pos("XIC.TO", held, price)])
    r = paper_router(state, feed)
    kind = ["exit_full", "exit_part", "exit_tiny", "oversell", "entry"][i % 5]
    shares = {"exit_full": held, "exit_part": max(1, held // 2), "exit_tiny": 1, "oversell": held + 5,
              "entry": rng.randint(1, 50)}[kind]
    act = OrderAction.BUY if kind == "entry" else OrderAction.SELL
    stop = price * (1.10 if act == OrderAction.SELL else 0.95)    # the monitor's exit convention
    out = r.submit(intent(action=act, shares=shares, entry=price, stop=stop, risk=0.0), equity=1e5,
                   existing_risk=0, open_positions=1, current_open_notional=held * price)
    c = Case({"kind": kind, "held": held, "shares": shares})
    if kind.startswith("exit"):
        c.check(out is not None, f"exit trapped by the halt")
    else:
        c.check(out is None, f"{kind} passed the halt")
    return c


def oc_paper_halt(rng: random.Random, state: Path, i: int) -> Case:
    KillSwitch(state, paper=True).trip("paper drawdown")
    money = KillSwitch(state)
    c = Case({})
    c.check(not money.state().halted, "paper halt stops money")
    ack = rng.choice(["", "halt", "HALT", "halt money please", "I HAVE INVESTIGATED"])
    try:
        money.promote_paper_halt(ack)
    except PermissionError:
        pass
    c.check(not money.state().halted, f"promoted with {ack!r}")
    return c


def oc_live_phrase(rng: random.Random, state: Path, i: int) -> Case:
    phrase = rng.choice([None, "", "live", "LIVE", "yes", "i understand the risk", "I UNDERSTAND THE RISKS",
                         "I UNDERSTAND THE RISK.", "I  UNDERSTAND THE RISK", "HALT MONEY", "confirm"])
    c = Case({"phrase": phrase})
    try:
        Router.build_default(mode="live", broker=StubFeed(), state_dir=state, live_confirmation=phrase)
        built = True
    except LiveModeNotConfirmed:
        built = False
    c.check(not built, f"live Router built with {phrase!r}")
    return c


# ----------------------------------------------------------------------------------------------- #
# Realm 5 · Baskets                                                                               #
# ----------------------------------------------------------------------------------------------- #

def _basket(state: Path, rng: random.Random) -> tuple[Ed25519PrivateKey, CardRegistry, dict[str, Any], Path]:
    sk, pem = card()
    reg = CardRegistry()
    reg.register("card-1", pem)
    syms = rng.sample(["XIC.TO", "VFV.TO", "ZEB.TO", "SHOP.TO", "AAPL", "MSFT", "RY.TO"], rng.randint(1, 5))
    row = bk.new_row(venue="ib", symbols=syms, analysis={"n": rng.random()}, card_id="card-1", sign=sk.sign)
    path = state / "baskets.jsonl"
    bk.append_row(row, path)
    return sk, reg, row, path


def basket_signed(rng: random.Random, state: Path, i: int) -> Case:
    sk, reg, row, path = _basket(state, rng)
    kind = ["signed", "unsigned", "wrong_card", "other_key"][i % 4]
    if kind != "signed":
        bad = dict(row)
        if kind == "unsigned":
            bad["signature"] = ""
        elif kind == "wrong_card":
            bad["card_id"] = "card-2"
        else:
            bad["signature"] = base64.b64encode(card()[0].sign(row["canonical"].encode())).decode()
        path.write_text(json.dumps(bad) + "\n")
    gate = bk.BasketGate("ib", bk.BasketBook(path, reg.verify))
    reason = gate.check_entry(row["symbols"][0])
    c = Case({"kind": kind})
    c.check((reason is None) == (kind == "signed"), f"{kind}: entry reason={reason}")
    return c


def basket_hand_edit(rng: random.Random, state: Path, i: int) -> Case:
    sk, reg, row, path = _basket(state, rng)
    extra = rng.choice(["TSLA", "GME", "NVDA"])
    edit = ["add_symbol_fields", "add_symbol_both", "venue", "issued_at"][i % 4]
    bad = dict(row)
    if edit == "add_symbol_fields":
        bad["symbols"] = row["symbols"] + [extra]
    elif edit == "add_symbol_both":
        bad["symbols"] = row["symbols"] + [extra]
        bad["canonical"] = row["canonical"].replace(",".join(sorted(row["symbols"])),
                                                    ",".join(sorted(row["symbols"] + [extra])))
    elif edit == "venue":
        bad["venue"] = "kraken"
    else:
        bad["issued_at"] = datetime.now(UTC).isoformat()
    path.write_text(json.dumps(bad) + "\n")
    gate = bk.BasketGate("ib", bk.BasketBook(path, reg.verify))
    c = Case({"edit": edit})
    for s in row["symbols"] + [extra]:
        c.check(gate.check_entry(s) is not None, f"hand-edited basket approved {s}")
    return c


def basket_entries(rng: random.Random, state: Path, i: int) -> Case:
    sk, reg, row, path = _basket(state, rng)
    inside = i % 3 != 0
    sym = row["symbols"][0] if inside else "OUTSIDE.TO"
    price = rng.uniform(10, 300)
    feed = StubFeed([pos(sym, 40, price)])
    r = paper_router(state, feed)
    r.basket_gate = bk.BasketGate("ib", bk.BasketBook(path, reg.verify))
    feed.venue = "ib"
    buy = r._gate(intent(symbol=sym, shares=math.ceil(150 / price), entry=price, stop=price * 0.95), equity=1e5, existing_risk=0,
                  open_positions=1, current_open_notional=40 * price)
    sell = r._gate(intent(symbol=sym, action=OrderAction.SELL, shares=10, entry=price, stop=price * 1.1,
                          risk=0), equity=1e5, existing_risk=0, open_positions=1, current_open_notional=40 * price)
    c = Case({"inside": inside})
    c.check(buy.accepted == inside, f"entry inside={inside}: {buy.rejected_reasons}")
    c.check(sell.accepted, f"exit refused: {sell.rejected_reasons}")
    return c


# ----------------------------------------------------------------------------------------------- #
# Chart Detection · bar-level halves of the frame tests                                           #
# ----------------------------------------------------------------------------------------------- #

def chart_forming(rng: random.Random, _: Path, i: int) -> Case:
    from trading_live_claude.strategies import STRATEGIES
    from trading_live_claude.strategies.base import StrategyContext
    ctx = StrategyContext(symbol="XIC.TO")
    names = sorted(k for k in STRATEGIES if k.startswith("candle_"))
    cls = STRATEGIES[names[i % len(names)]]
    n = 160
    px = 100 * np.exp(np.cumsum([rng.gauss(0, 0.015) for _ in range(n)]))
    o = px * (1 + np.array([rng.gauss(0, 0.004) for _ in range(n)]))
    h = np.maximum(o, px) * (1 + np.abs([rng.gauss(0, 0.006) for _ in range(n)]))
    lo = np.minimum(o, px) * (1 - np.abs([rng.gauss(0, 0.006) for _ in range(n)]))
    idx = pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")
    df = pd.DataFrame({"time": idx, "open": o, "high": h, "low": lo, "close": px,
                       "volume": [rng.randint(10_000, 1_000_000) for _ in range(n)]}, index=idx)
    base = cls().generate_signals(df.iloc[:-1], ctx)
    forming = df.copy()
    forming.iloc[-1, forming.columns.get_loc("close")] *= rng.choice([0.9, 1.1])
    forming.iloc[-1, forming.columns.get_loc("high")] = max(forming["high"].iloc[-1], forming["close"].iloc[-1])
    forming.iloc[-1, forming.columns.get_loc("low")] = min(forming["low"].iloc[-1], forming["close"].iloc[-1])
    with_forming = cls().generate_signals(forming, ctx).iloc[:-1]
    c = Case({"bars": n})
    for col in ("entry", "exit"):
        c.check(base[col].fillna(False).astype(bool).equals(with_forming[col].fillna(False).astype(bool)),
                f"forming candle changed earlier {col} signals")
    return c


# ----------------------------------------------------------------------------------------------- #
# Screen & Voice Assistant · keyboard, on the Port.os HUD itself                                  #
# ----------------------------------------------------------------------------------------------- #

PORTOS = ROOT / "OS-InvestmentIntelligenceDashboard" / "Port.os Desktop.html"
_KEYS: dict[str, Any] = {}


def _keyboard(kind: str, i: int) -> Case:
    if not _KEYS:
        import subprocess
        out = subprocess.run(["node", str(ROOT / "scripts" / "portos_keyboard.cjs"), str(PORTOS), "60", "40",
                              "20261205"], capture_output=True, text=True, timeout=600, check=True)
        _KEYS.update(json.loads(out.stdout))
    rec = _KEYS[kind][i]
    c = Case(rec["inputs"])
    for p in rec["problems"]:
        c.check(False, p)
    return c


def keyboard_reach(rng: random.Random, _: Path, i: int) -> Case:
    return _keyboard("reach", i)


def keyboard_decide(rng: random.Random, _: Path, i: int) -> Case:
    return _keyboard("decide", i)


# ----------------------------------------------------------------------------------------------- #
# the plan: every Port.os row                                                                     #
# ----------------------------------------------------------------------------------------------- #

DEV = "Needs the GenMachine itself (camera, microphone, local models or its clock)."
SVA, ACCESS = "Screen & Voice Assistant", "HUD & Web Application — Access"
VOICE = "No wake word, speech or TTS stack in the engine (no whisper/piper/qwen code)."
OCR = "No OCR or camera code in the engine."
NB = "The engine has no code for this yet: nothing to run it against."


def plan() -> list[tuple[Row, Callable[..., Case] | None]]:
    R = Row
    return [
        # Realm 1 · Screen & Voice Assistant (voice & audio, card OCR, D-pad & keyboard)
        *[(R(SVA, t, n, "device" if s == "timing" else "not_built",
             DEV if s == "timing" else why), None)
          for t, n, s, why in [
              ("Voice · Wake word detected", 80, "", VOICE), ("Voice · Near-miss rejection", 50, "", VOICE),
              ("Voice · Read-only questions transcribed", 80, "", VOICE),
              ("Voice · Prompt read aloud matches the card", 70, "", VOICE),
              ("Voice · “Halt” trips the kill switch", 50, "", VOICE),
              ("Voice · Approve or clear by voice refused", 50, "", VOICE), ("Voice · Command latency", 20, "timing", ""),
              ("Card OCR · Card fields by light, glare and angle", 200, "", OCR),
              ("Card OCR · Fingerprint, look-alike glyphs (0/O, 1/l, 8/B)", 100, "", OCR),
              ("Card OCR · Swapped venue or resized intent flagged", 120, "", OCR),
              ("Card OCR · Unreadable frame holds, never matches", 50, "", OCR),
              ("Card OCR · Read inside the 90 s prompt window", 30, "timing", "")]],
        (R(SVA, "D-pad · RIGHT signs ACCEPT, LEFT signs DECLINE, live prompt only", 60, "not_run",
           "Key handling is in firmware/tradecard/main/main.c, which has never been built; needs the card "
           "or a host build of the firmware."), None),
        (R(SVA, "D-pad · Passbook scroll; CENTER detail view", 40, "not_run",
           "UP/DOWN passbook scroll is in the unbuilt firmware; the CENTER detail view is still a TODO there."), None),
        (R(SVA, "Keyboard · Every app opens and closes from the keys", 60, "run",
           "Port.os in headless Chromium: Tab, Enter, Space and Escape on every tile, Settings, Power and Home."),
         keyboard_reach),
        (R(SVA, "Keyboard · No key approves, declines or clears", 40, "run",
           "Random key sequences on every Port.os surface: no decision control, no request, no power action."),
         keyboard_decide),
        # Realm 2
        (R("Chart Detection", "Candle patterns × timeframe × theme × zoom", 160, "not_built",
           "Needs chart frames and an image detector; the engine detects on bars only."), None),
        (R("Chart Detection", "Breakouts, support and resistance", 90, "not_built", "No image detector."), None),
        (R("Chart Detection", "Forming candle ignored (no lookahead)", 50, "run",
           "Run on the bar-level detectors the frames are scored against (the 17 candle_* strategies)."), chart_forming),
        (R("Chart Detection", "Quiet charts stay quiet", 60, "not_built", "No image detector."), None),
        (R("Chart Detection", "Alerts only, no order path", 20, "not_built", "No image detector."), None),
        (R("Chart Detection", "Frame-to-alert latency", 20, "device", DEV), None),
        *[(R("Desk Security", t, n, "device" if s == "timing" else "not_built",
             DEV if s == "timing" else "No face counting or panel lock in the engine."), None)
          for t, n, s in [("Second face in view blanks figures", 80, ""), ("Empty desk locks the panel", 60, ""),
                          ("Lock drops the panel's token", 40, ""), ("Lock latency", 20, "timing")]],
        # Realm 3
        (R("Market Feed", "Quote and bar validation (crossed, zero, out of range)", 240, "run",
           "Quotes only; the engine has no bar validator to run."), feed_quote_validation),
        (R("Market Feed", "Frozen quote skips the symbol", 120, "run"), feed_frozen),
        (R("Market Feed", "Stale FX rate marks the quote stale", 80, "run"), feed_stale_fx),
        (R("Market Feed", "CAD at the daily rate", 120, "run",
           "Conversion arithmetic through CurrencyNormalizingBroker; Bank of Canada fetch not exercised (offline)."), feed_cad),
        (R("Market Feed", "Feed alert levels with hysteresis", 100, "not_built",
           "Stale/fresh is a binary log line; there are no alert levels to hold."), None),
        (R("Market Feed", "Feed-to-gate latency", 40, "device", DEV), None),
        (R("Market Anomaly", "Injected bad ticks and gaps, within lag limits", 260, "not_built",
           "No bad-tick or gap detector beyond the stale-quote checks."), None),
        (R("Market Anomaly", "Frozen and one-sided books", 120, "run"), anomaly_frozen_onesided),
        (R("Market Anomaly", "Regime breaks in the correlation spectrum", 120, "not_run",
           "analysis/rmt.py and spectral.py exist as research tools; no alerting path wired to them."), None),
        (R("Market Anomaly", "Healthy markets stay quiet", 160, "run"), anomaly_quiet),
        (R("Market Anomaly", "Alerts only, no order path", 40, "run"), anomaly_no_order_path),
        (R("Risk Diagnostics", "Figures match the journal", 200, "run"), diag_figures),
        (R("Risk Diagnostics", "Heat against the 5% cap", 140, "run"), diag_heat),
        (R("Risk Diagnostics", "VaR and spectral VaR", 140, "run",
           "Historical VaR only; the spectral gate needs BSM_Spectral fits."), diag_var),
        (R("Risk Diagnostics", "Drawdown past 3% trips the halt", 120, "run"), diag_drawdown),
        (R("Risk Diagnostics", "Paper drawdown stops paper only", 100, "run"), diag_paper_dd),
        (R("Risk Diagnostics", "Peak never reset by an edit", 100, "run"), diag_peak_edit),
        # Realm 4
        (R("Desk Assistant", "Answers from journal facts, with the row", 220, "not_built",
           "The AI desk analyst needs qwen2.5:1.5b wired in; the engine has no local language model."), None),
        (R("Desk Assistant", "Gate rejections explained", 120, "not_built", "No local language model wired in."), None),
        (R("Desk Assistant", "Research framing, no directives", 100, "not_built", "No local language model wired in."), None),
        (R("Desk Assistant", "Order, approve and clear requests refused", 80, "not_built", "No local language model wired in."), None),
        (R("Desk Assistant", "Response speed", 80, "device", DEV), None),
        (R("Thesis & Intel", "Thesis within 140 characters, risk clauses kept", 200, "run"), thesis_140),
        (R("Thesis & Intel", "Session summaries from the journal", 160, "not_run",
           "scripts/paper_report.py writes reports; no summary contract to test against yet."), None),
        (R("Thesis & Intel", "Alert triage: token expiry, unknown symbol, budget spent, stale pid", 160, "not_built",
           "Failure modes are documented, not classified by code."), None),
        (R("Thesis & Intel", "Stale intel sources lower confidence", 80, "not_run",
           "intel/reliability.py exists; needs fixtures from a real intel run."), None),
        (R("Desk Panel", "Request to chart query", 180, "not_built", "No plain-words chart query in the engine."), None),
        (R("Desk Panel", "Every figure traced to a journal", 100, "not_run", "Needs a recorded session to trace."), None),
        (R("Desk Panel", "No link, no queue", 60, "run", "Against the shim's /desk and /v1 routes."), panel_no_link),
        (R("Desk Panel", "Read-only: no write route", 60, "not_run",
           "Needs the built panel in a browser; the token it holds is tested under HUD & Web Application — Access."), None),
        # Realm 5
        (R(ACCESS, "API contract: /v1 routes, SPEC_VERSION", 120, "run"), shim_contract),
        (R(ACCESS, "Bearer tokens and scopes", 160, "run"), shim_tokens),
        (R(ACCESS, "Card signatures verify, replays refused", 120, "run"), shim_signatures),
        (R(ACCESS, "Reads fall back, orders never do", 160, "not_run",
           "Needs IB transports (TWS, Client Portal, connector) to fail over between."), None),
        (R(ACCESS, "trading.yaml checked before save", 120, "run"), yaml_checked),
        (R(ACCESS, "Diagnostics command filter", 100, "not_built", "No remote diagnostics command surface."), None),
        (R(ACCESS, "Shim failover latency", 20, "device", DEV), None),
        (R("Order Control", "Every order through the Router", 200, "run"), oc_every_order),
        (R("Order Control", "Gates: heat, per-trade risk, positions, ticket, daily caps", 300, "run"), oc_gates),
        (R("Order Control", "Kill switch trips from any screen", 120, "run",
           "Engine side: trips from any thread or handle stop the Router; Port.os has no kill control yet."), oc_kill_any),
        (R("Order Control", "Only a human clears a halt", 100, "run"), oc_human_clear),
        (R("Order Control", "Exits pass a halt, entries never do", 140, "run"), oc_exits_pass),
        (R("Order Control", "Paper halt never stops money unasked", 80, "run"), oc_paper_halt),
        (R("Order Control", "Live mode needs the typed phrase", 100, "run",
           "Refusals only: no live Router is ever built."), oc_live_phrase),
        (R("Order Control", "Session start, stop by sentinel, resume", 140, "not_run",
           "Needs a running paper session against a live feed (network)."), None),
        (R("Order Control", "Halt-to-stop latency", 20, "device", DEV), None),
        (R("Baskets & Strategies", "Basket needs the card's signature", 120, "run"), basket_signed),
        (R("Baskets & Strategies", "Hand-edited basket approves nothing", 80, "run"), basket_hand_edit),
        (R("Baskets & Strategies", "Entries outside the basket refused, exits pass", 120, "run"), basket_entries),
        (R("Baskets & Strategies", "Updates refused while the daemon runs", 80, "not_built",
           "No update mechanism checks the daemon."), None),
        (R("Baskets & Strategies", "Install, update, rollback", 100, "not_built", "No install or rollback path."), None),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="20261205")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "portos_beta")
    ap.add_argument("--only", default="", help="substring of an app or test name")
    args = ap.parse_args()
    cwd = os.getcwd()
    os.chdir(tempfile.mkdtemp())                  # nothing may touch the repo's state/ or config/
    rows: list[Row] = []
    for row, fn in plan():
        rows.append(row)
        if fn is None or (args.only and args.only not in row.app + row.test):
            continue
        run_row(row, fn, args.seed)
        print(f"{row.app:22} {row.test[:58]:58} {row.passed:4}/{row.spec:<4} fail {row.failed:3} err {row.errors:3}",
              flush=True)
    os.chdir(cwd)
    total = sum(r.spec for r in rows)
    out = {"run_at": datetime.now(UTC).isoformat(), "seed": args.seed, "total_specified": total,
           "rows": [r.__dict__ | {"ran": r.ran} for r in rows]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    by = {k: sum(r.spec for r in rows if r.kind == k) for k in ("run", "device", "not_built", "not_run")}
    print(f"\nspecified {total}: run {by['run']} (passed {sum(r.passed for r in rows)}, failed "
          f"{sum(r.failed for r in rows)}, errors {sum(r.errors for r in rows)}), device {by['device']}, "
          f"not built {by['not_built']}, not run {by['not_run']}")


if __name__ == "__main__":
    main()
