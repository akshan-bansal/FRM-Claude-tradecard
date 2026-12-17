"""Backtest of the locked vs floating USD -> EUR -> USD round trip.

Data: ECB daily EUR/USD reference rates (USD per EUR), data/ecb_eurusd_daily.csv.
Illustrative only. No broker, order or trade is involved.

Round trip over H trading days starting at day t0:
  leg 1: USD -> EUR at t0, leg 2: EUR -> USD at t0 + H, each with fee FEE.
  FLOATING: both legs convert at spot (S[t0] and S[t0+H]).
  LOCKED:   both legs convert at the rate fixed at t0 (forward = spot at t0,
            zero carry assumed), so the outcome is known at inception.

Log return of the round trip:
  floating = log(S[t0+H] / S[t0]) + 2*log(1-FEE)
  locked   = 2*log(1-FEE)
"""

import csv
import math
import statistics as st
import os
import sys

FEE = 0.0005   # same proportional fee per leg as the model
H = 20         # holding period in trading days
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "ecb_eurusd_daily.csv")


def load_rates(path):
    rates = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v = row.get("OBS_VALUE", "").strip()
            if v:
                rates.append((row["TIME_PERIOD"], float(v)))
    return rates


def max_drawdown(log_returns):
    equity, peak, worst = 0.0, 0.0, 0.0
    for r in log_returns:
        equity += r
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return worst


def main():
    rates = load_rates(DATA)
    dates = [d for d, _ in rates]
    s = [v for _, v in rates]
    n = len(s)
    fee_leg = 2.0 * math.log(1.0 - FEE)

    floating, locked, starts = [], [], []
    for t0 in range(n - H):
        floating.append(math.log(s[t0 + H] / s[t0]) + fee_leg)
        locked.append(fee_leg)
        starts.append(dates[t0])

    print(f"Data: {DATA}")
    print(f"Range: {dates[0]} .. {dates[-1]}  ({n} daily observations)")
    print(f"Holding period: {H} trading days, {len(floating)} overlapping windows")
    print(f"Fee per leg: {FEE*1e4:.1f} bp\n")

    print("LOCKED (known at inception)")
    print(f"  mean log return  = {st.fmean(locked):+.6f}")
    print(f"  stdev            = {st.pstdev(locked):.3e}\n")

    print("FLOATING (spot at both legs)")
    print(f"  mean log return  = {st.fmean(floating):+.6f}")
    print(f"  stdev            = {st.pstdev(floating):.6f}")
    print(f"  min window       = {min(floating):+.6f}  (start {starts[floating.index(min(floating))]})")
    print(f"  max window       = {max(floating):+.6f}  (start {starts[floating.index(max(floating))]})")
    beats = sum(1 for f in floating if f > locked[0]) / len(floating)
    print(f"  windows beating locked = {beats:.1%}")
    print(f"  windows below locked   = {1 - beats:.1%}")

    # Sequential, non-overlapping windows for a path-level read.
    seq = floating[::H]
    print(f"\nNon-overlapping sequential windows: {len(seq)}")
    print(f"  cumulative floating log return = {sum(seq):+.6f}")
    print(f"  cumulative locked log return   = {locked[0] * len(seq):+.6f}")
    print(f"  floating max drawdown          = {max_drawdown(seq):+.6f}")


if __name__ == "__main__":
    main()
