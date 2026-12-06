"""Run the eigentensor collector by hand (NEXT_SESSION section 18). Places no orders.

    python scripts/tensor_collect.py                       # fetch each venue, append today's row
    python scripts/tensor_collect.py --bars reports/ibkr_connector_2026-11-04/bars --no-fetch
    python scripts/tensor_collect.py --status

Each venue's own feed, read-only: Questrade for US equities (spends a refresh token), IBKR's connector for
international listings (log in once with scripts/ib_connector_login.py), Kraken's public feed for crypto.
A venue that fails is reported and its symbols are left out of that run's row, never filled in.
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from trading_live_claude.analysis import tensor_collector as tc
from trading_live_claude.config import get_settings

# Up to eight names: the eigen-vs-tensor test's five, plus two Kraken pairs. The eighth slot waits for a
# roll-adjusted futures series; a front-month contract's roll would read as a return.
UNIVERSE = {"questrade": ("SPY", "GLD", "TLT"), "ib": ("STW.AX", "BHP.AX"), "kraken": ("BTC/USD", "ETH/USD")}


def _frame(candles: list) -> pd.DataFrame:
    return pd.DataFrame({"time": [c.start for c in candles], "open": [c.open for c in candles],
                         "high": [c.high for c in candles], "low": [c.low for c in candles],
                         "close": [c.close for c in candles], "volume": [c.volume for c in candles]})


def fetch(venue: str, symbols: tuple[str, ...], days: int) -> dict[str, pd.DataFrame]:
    settings = get_settings()
    end, start = datetime.now(UTC), datetime.now(UTC) - timedelta(days=days)
    if venue == "kraken":
        from trading_live_claude.brokers.kraken import to_kraken_pair
        from trading_live_claude.data.kraken_ohlc import kraken_ohlc
        return {s: kraken_ohlc(to_kraken_pair(s)) for s in symbols}
    if venue == "ib":
        from trading_live_claude.brokers.ib_connector import IBConnectorBroker
        feed = IBConnectorBroker.from_state(Path(settings.state_dir), settings.token_encryption_key or "")
        try:
            return {s: _frame(feed.candles(s, start, end, "OneDay")) for s in symbols}
        finally:
            feed.close()
    from trading_live_claude.brokers import QuestradeBroker
    broker = QuestradeBroker.from_settings(refresh_token=settings.questrade_refresh_token or "",
                                           encryption_key=settings.token_encryption_key or "",
                                           state_dir=settings.state_dir)
    return {s: _frame(broker.candles(s, start, end, "OneDay")) for s in symbols}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", type=int, default=tc.MIN_WINDOW)
    ap.add_argument("--days", type=int, default=1900, help="History asked of each feed.")
    ap.add_argument("--bars", type=Path, help="Also take {SYMBOL}.parquet files from this folder.")
    ap.add_argument("--no-fetch", action="store_true", help="Use stored and --bars bars only.")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    store = tc.TensorStore(Path(get_settings().state_dir) / "tensor")
    if args.status:
        for r in store.rows():
            print(r["key"], r["window"], ",".join(r["symbols"]), f"lost {r['join']['lost_share']:.1%}")
        return
    report: dict[str, object] = {"skipped": {}, "added": {}, "revisions": {}}
    symbols = [s for group in UNIVERSE.values() for s in group]
    if args.bars:
        for s in symbols:
            path = args.bars / f"{s}.parquet"
            if path.exists():
                added, revised = store.add_bars(s, pd.read_parquet(path))
                report["added"][s], report["revisions"][s] = added, revised  # type: ignore[index]
    if not args.no_fetch:
        for venue, group in UNIVERSE.items():
            try:
                got = fetch(venue, group, args.days)
            except Exception as e:
                report["skipped"][venue] = f"{type(e).__name__}: {e}"  # type: ignore[index]
                continue
            for s, df in got.items():
                added, revised = store.add_bars(s, df)
                report["added"][s] = report["added"].get(s, 0) + added  # type: ignore[index, union-attr]
                report["revisions"][s] = report["revisions"].get(s, 0) + revised  # type: ignore[index, union-attr]
    bars = {s: b for s in symbols if (b := store.bars(s)) is not None and not b.empty}
    until = datetime.now(UTC).date() - timedelta(days=1)       # the last completed session, never today
    previous = store.previous(sorted(bars), args.window, until.isoformat())
    row = tc.build_row(bars, until, window=args.window, previous=previous) if len(bars) >= 2 else None
    if row is None:
        report["row"] = "none: joined history shorter than the window, or fewer than two symbols"
    else:
        report["row"] = row["key"] if store.append(row) else f"{row['key']} already recorded"
        report["lost_share"] = row["join"]["lost_share"]
        report["pairing"] = row["pairing"]
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
