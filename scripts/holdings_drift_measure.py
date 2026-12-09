"""Measure the trim-only holdings rebalancer on daily closes: how often it fires, what it costs, what it saves.

    python scripts/holdings_drift_measure.py --cache DIR --cap 0.5 --band 0.2 --cost-bps 26

Reads only. DIR holds the daily closes ``rmt_heat_measure.py --fetch`` writes. Each trial buys N random
names at equal weight on a random date, holds ``--days`` bars, and is run twice on the same prices:
untouched, and with ``risk.holdings.plan_trims`` applied every bar (sold back to the cap, proceeds held as
cash, ``--cost-bps`` charged on every sale). It reports how often a trim fired, the largest single-name weight
reached, the book's maximum drawdown, and the net return difference.

This is the mechanism on a stand-in book (equal weight, buy and hold), not the desk's strategies. The real A/B
the spec asks for (two paper books on the same strategy map, ``sortino_over_dd`` net of the extra fills)
needs the desk's paper sessions, which this container does not have.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rmt_heat_measure import load  # noqa: E402

from trading_live_claude.risk.holdings import plan_trims  # noqa: E402


def _closes(cache: Path) -> pd.DataFrame:
    return (1.0 + load(cache)).cumprod()


def run_trial(px: pd.DataFrame, *, cap: float, band: float, cost: float, rebalance: bool) -> dict[str, float]:
    n = px.shape[1]
    shares = (100_000.0 / n) / px.iloc[0]
    cash, trims, max_w, peak, max_dd, sold = 0.0, 0, 0.0, 100_000.0, 0.0, 0.0
    equity = 100_000.0
    for i in range(len(px)):
        p = px.iloc[i]
        equity = cash + float((shares * p).sum())
        max_w = max(max_w, float((shares * p).max() / equity))
        peak = max(peak, equity)
        max_dd = min(max_dd, equity / peak - 1.0)
        if not rebalance:
            continue
        held = {s: (float(shares[s]), float(p[s])) for s in px.columns if shares[s] > 0}
        for d in plan_trims(held, equity=equity, cap_for=lambda _s: cap, band=band):
            if d.action == "trim":
                shares[d.symbol] -= d.sell_shares
                cash += d.sell_shares * d.price * (1.0 - cost)
                sold += d.sell_shares * d.price
                trims += 1
    return {"equity": equity, "max_weight": max_w, "max_dd": max_dd, "trims": float(trims), "sold": sold}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cache" / "kraken_daily_ohlc")
    ap.add_argument("--cap", type=float, default=0.50)
    ap.add_argument("--band", type=float, default=0.20)
    ap.add_argument("--cost-bps", type=float, default=26.0)
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--sizes", default="2,3,4")
    ap.add_argument("--trials", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args(argv)
    px = _closes(a.cache).dropna(axis=1, how="any")
    rng = np.random.default_rng(a.seed)
    print(f"{px.shape[1]} names, {len(px)} bars; cap {a.cap:.0%}, band {a.band:.0%}, cost {a.cost_bps:g} bps, {a.days}-bar holds")
    print("| N | trials | trim fired | trims when fired | max weight: held -> trimmed | max drawdown: held -> trimmed "
          "| net return gap (trimmed - held), mean / when fired |")
    print("|---|---|---|---|---|---|---|")
    for n in [int(x) for x in a.sizes.split(",")]:
        rows = []
        for _ in range(a.trials):
            t0 = int(rng.integers(0, len(px) - a.days))
            book = list(rng.choice(px.columns, size=n, replace=False))
            w = px[book].iloc[t0:t0 + a.days]
            base = run_trial(w, cap=a.cap, band=a.band, cost=a.cost_bps / 1e4, rebalance=False)
            reb = run_trial(w, cap=a.cap, band=a.band, cost=a.cost_bps / 1e4, rebalance=True)
            rows.append({"fired": reb["trims"] > 0, "trims": reb["trims"], "w0": base["max_weight"], "w1": reb["max_weight"],
                         "d0": base["max_dd"], "d1": reb["max_dd"], "gap": (reb["equity"] - base["equity"]) / 100_000.0})
        df = pd.DataFrame(rows)
        f = df[df["fired"]]
        print(f"| {n} | {len(df)} | {df['fired'].mean():.0%} | {f['trims'].mean() if len(f) else 0:.1f} | "
              f"{df['w0'].mean():.2f} -> {df['w1'].mean():.2f} | {df['d0'].mean():.1%} -> {df['d1'].mean():.1%} | "
              f"{df['gap'].mean():+.2%} / {f['gap'].mean() if len(f) else 0:+.2%} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
