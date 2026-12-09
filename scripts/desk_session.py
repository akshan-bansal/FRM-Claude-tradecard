"""Record a paper session for the desk panel's tests: real journals, written by the engine itself.

The Desk Panel tests trace every figure the ATLAS tab shows back to a journal row, so they need
journals. This drives the engine on a simulated clock and lets it write them, rather than writing
rows by hand:

* a ``PaperBroker`` over a stub feed (prices on a seeded random walk), traded only through a paper
  ``Router`` with its gates, so ``paper_equity.csv``, ``paper_fills.jsonl`` and ``orders.jsonl`` are
  the broker's own rows;
* a ``SqliteApprovalStore`` (``approval.db``) that publishes prompts and takes ACCEPT and DECLINE
  responses signed by an Ed25519 card, lets some expire and leaves a few waiting at the end.

The clock is simulated by replacing ``datetime`` in the two modules that stamp those journals, for the
duration of the recording only. Paper and offline: no live Router is built, no venue is contacted, and
everything is written under the directory you pass (a temp directory in the tests, never ``state/``).

    uv run python scripts/desk_session.py OUT_DIR [--seed 7] [--hours 6]
"""
from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

from trading_live_claude.brokers.models import OrderAction, Position, Quote  # noqa: E402
from trading_live_claude.brokers.paper import PaperBroker  # noqa: E402
from trading_live_claude.execution.router import OrderIntent, Router  # noqa: E402

SYMBOLS = ("XIC.TO", "VFV.TO", "ZEB.TO", "SHOP.TO")
CARD_ID = "desk-session-card"


class _Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def advance(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)


def _clocked(clock: _Clock) -> type[datetime]:
    class SimDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> SimDatetime:          # type: ignore[override]
            return cls.fromtimestamp(clock.t.timestamp(), tz)

    return SimDatetime


@contextmanager
def simulated_clock(clock: _Clock) -> Iterator[None]:
    """``datetime.now`` reads the simulated clock in the modules that stamp the journals."""
    sim = _clocked(clock)
    with mock.patch("trading_live_claude.brokers.paper.datetime", sim), \
            mock.patch("trading_live_claude.execution.approval_sqlite.datetime", sim):
        yield


class WalkFeed:
    """The paper broker's quote source: a seeded random walk per symbol, nothing on the network."""

    name = "stub"
    venue = "paper"

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.px = {s: rng.uniform(20, 200) for s in SYMBOLS}

    def step(self) -> None:
        for s in self.px:
            self.px[s] = max(1.0, self.px[s] * (1 + self.rng.gauss(0.0, 0.002)))

    def accounts(self) -> list[Any]:
        return []

    def positions(self, _: str) -> list[Position]:
        return []

    def quote(self, symbol: str) -> Quote:
        mid = self.px[symbol]
        half = mid * 0.0004
        return Quote(symbol=symbol, symbolId=1, bidPrice=mid - half, askPrice=mid + half, lastTradePrice=mid,
                     bidSize=100, askSize=100, volume=1000)

    def quotes(self, symbols: list[str]) -> list[Quote]:
        return [self.quote(s) for s in symbols]

    def candles(self, *a: Any, **k: Any) -> list[Any]:
        return []

    def equity(self, *_: Any) -> float:
        return 100_000.0

    def place_order(self, order: Any) -> Any:              # the paper broker fills; the feed never does
        raise AssertionError("the feed was asked to place an order")

    def cancel_order(self, *_: Any, **__: Any) -> None:
        pass


@dataclass
class Recorded:
    """What the recording did, as the recorder saw it: the tests' independent count."""

    state_dir: Path
    session_id: str
    start: datetime
    end: datetime
    submitted: int = 0
    accepted_orders: int = 0
    fills: int = 0
    prompts: int = 0
    verdicts: dict[str, int] = field(default_factory=dict)
    waiting_at_end: int = 0
    marks: int = 0


def record(state_dir: Path, *, seed: int | str = 7, end: datetime | None = None, hours: float = 6.0,
           steps: int = 90) -> Recorded:
    """Drive one paper session over ``hours`` ending at ``end`` and let the engine journal it."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"desk-session:{seed}")
    end = (end or datetime.now(UTC)).astimezone(UTC).replace(microsecond=0)
    start = end - timedelta(hours=hours)
    clock = _Clock(start)
    session_id = f"rec{rng.getrandbits(40):010x}"
    out = Recorded(state_dir=state_dir, session_id=session_id, start=start, end=end)
    feed = WalkFeed(rng)
    sk = Ed25519PrivateKey.generate()
    pem = sk.public_key().public_bytes(serialization.Encoding.PEM,
                                       serialization.PublicFormat.SubjectPublicKeyInfo)
    step_s = hours * 3600 / steps
    with simulated_clock(clock):
        from trading_live_claude.execution.approval_sqlite import (
            SqliteApprovalStore,
            SqliteCardRegistry,
        )
        broker = PaperBroker(feed, journal_dir=state_dir, session_id=session_id,     # type: ignore[arg-type]
                             fill_model="touch")
        router = Router.build_default(mode="paper", broker=broker, state_dir=state_dir,
                                      max_position_notional_pct=0.25)
        db = state_dir / "approval.db"
        registry = SqliteCardRegistry(db)
        store = SqliteApprovalStore(registry, db)
        try:
            registry.register(CARD_ID, pem)
            stops: dict[str, float] = {}
            waiting: list[tuple[str, datetime]] = []
            for k in range(steps):
                clock.advance(step_s * rng.uniform(0.6, 1.0))
                feed.step()
                held = {p.symbol: p for p in broker.positions("PAPER-001")}
                equity = broker.mark_to_market()
                out.marks += 1 if held else 0
                if k % 6 == 2:
                    clock.advance(1)
                    sym = rng.choice(SYMBOLS)
                    px = feed.px[sym]
                    if sym in held and rng.random() < 0.5:
                        qty = held[sym].openQuantity if rng.random() < 0.5 else max(1, int(held[sym].openQuantity // 2))
                        it = OrderIntent(symbol=sym, action=OrderAction.SELL, shares=qty, entry=px, stop=px * 1.10,
                                         target=None, strategy="desk-session", risk_dollars=0.0, account_number="PAPER-001",
                                         symbolId=1)
                    else:
                        shares = max(1, int(equity * rng.uniform(0.02, 0.08) / px))
                        stop = px * rng.uniform(0.96, 0.99)
                        it = OrderIntent(symbol=sym, action=OrderAction.BUY, shares=shares, entry=px, stop=stop,
                                         target=px * 1.05, strategy="desk-session",
                                         risk_dollars=(px - stop) * shares, account_number="PAPER-001",
                                         symbolId=1)
                    existing = sum(max(0.0, (p.currentPrice - stops.get(s, p.currentPrice)) * p.openQuantity)
                                   for s, p in held.items())
                    notional = sum(p.openQuantity * p.currentPrice for p in held.values())
                    out.submitted += 1
                    placed = router.submit(it, equity=equity, existing_risk=existing, open_positions=len(held),
                                           current_open_notional=notional)
                    if placed is not None:
                        out.accepted_orders += 1
                        if it.action == OrderAction.BUY:
                            stops[sym] = float(it.stop)
                    # The card is asked about the same intent: a prompt it answers, declines or lets lapse.
                    clock.advance(1)
                    prompt = store.publish(it, mode="paper", broker="paper", ttl_seconds=90)
                    out.prompts += 1
                    fate = rng.choice(["ACCEPT", "ACCEPT", "DECLINE", "lapse"])
                    if fate in ("ACCEPT", "DECLINE"):
                        clock.advance(rng.uniform(3, 60))
                        sig = sk.sign(prompt.canonical.encode("utf-8"))
                        if store.respond(prompt.intent_id, decision=fate, card_id=CARD_ID, signature=sig):  # type: ignore[arg-type]
                            out.verdicts[fate] = out.verdicts.get(fate, 0) + 1
                    else:
                        out.verdicts["LAPSED"] = out.verdicts.get("LAPSED", 0) + 1
            # A few prompts still on the card's screen when the recording stops.
            clock.t = max(clock.t, end - timedelta(seconds=80))
            for _ in range(rng.randint(0, 3)):
                clock.advance(rng.uniform(1, 20))
                sym = rng.choice(SYMBOLS)
                px = feed.px[sym]
                it = OrderIntent(symbol=sym, action=OrderAction.BUY, shares=rng.randint(1, 40), entry=px,
                                 stop=px * 0.97, target=px * 1.05, strategy="desk-session",
                                 risk_dollars=px * 0.03, account_number="PAPER-001", symbolId=1)
                prompt = store.publish(it, mode="paper", broker="paper", ttl_seconds=90)
                out.prompts += 1
                waiting.append((prompt.intent_id, prompt.expires_at))
            clock.t = end
            feed.step()
            if broker.positions("PAPER-001"):
                broker.mark_to_market()
                out.marks += 1
            out.waiting_at_end = sum(1 for _, exp in waiting if exp > end)
            out.fills = len(broker.fills)
        finally:
            store.close()
            registry.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", default="7")
    ap.add_argument("--hours", type=float, default=6.0)
    args = ap.parse_args()
    import structlog
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(30))
    if args.out.resolve() == (ROOT / "state").resolve():
        sys.exit("refusing to record into the repository's state/: pass a scratch directory")
    rec = record(args.out, seed=args.seed, hours=args.hours)
    print(f"recorded {rec.session_id} into {rec.state_dir}: {rec.fills} fills, {rec.prompts} prompts, "
          f"{rec.verdicts}, {rec.waiting_at_end} waiting at {rec.end.isoformat()}")


if __name__ == "__main__":
    main()
