"""Multi-currency locked vs floating backtest with cross-sectional, multiplex
and rolling 3D eigen-representation checks.

Inputs (from fx_prep_data.py):
  data/fx_closes_daily.csv  Kraken daily closes: EURUSD, GBPUSD, USDJPY, USDCHF
  data/rates_daily.csv      annual decimal rates: EUR, USD, GBP, JPY, CHF

Quote convention: X[c] = units of currency c per 1 USD.
  EUR: 1/EURUSD   GBP: 1/GBPUSD   JPY: USDJPY   CHF: USDCHF

Round trip for currency c, starting day t0, holding H calendar days (tau = H/360):
  FLOATING: buy c at X[c](t0), sell back at X[c](t0+H). log return = log(X0/XT) + 2*log(1-FEE)
  LOCKED:   forward F = X0*(1+r_c*tau)/(1+r_usd*tau) (covered interest parity).
            Sell back at F. log return = log(X0/F) + 2*log(1-FEE)

Illustrative only. No broker, order or trade is involved.
"""

import csv
import math
import os
import statistics as st

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repo root; data/ lives there
DATA = os.path.join(ROOT, "data")

FEE = 0.0005
FEE2 = 2.0 * math.log(1.0 - FEE)
HORIZONS = [20, 60, 120]        # calendar days (Kraken daily bars are calendar days)
CUR = ["EUR", "GBP", "JPY", "CHF"]
CORR_WINDOW = 60                # trailing days for multiplex / eigen correlations
EIGEN_STEP = 90                 # quarterly snapshots
ROT_THRESHOLDS = (20.0, 40.0)   # user's quarterly / crisis thresholds, degrees (unit unconfirmed)


def read_rows(name):
    with open(os.path.join(DATA, name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for rank, i in enumerate(order):
            r[i] = float(rank)
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = st.fmean(ra), st.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else 0.0


def load():
    fx = read_rows("fx_closes_daily.csv")
    rt = read_rows("rates_daily.csv")
    dates = [r["date"] for r in fx]
    assert dates == [r["date"] for r in rt], "fx and rates dates must align"
    X = {
        "EUR": [1.0 / float(r["EURUSD"]) for r in fx],
        "GBP": [1.0 / float(r["GBPUSD"]) for r in fx],
        "JPY": [float(r["USDJPY"]) for r in fx],
        "CHF": [float(r["USDCHF"]) for r in fx],
    }
    r = {c: [float(row[c]) for row in rt] for c in CUR + ["USD"]}
    return dates, X, r


def horizon_study(dates, X, r, H):
    n = len(dates)
    tau = H / 360.0
    per = {c: {"float": [], "locked": [], "carry": [], "dr": [], "cs": []} for c in CUR}
    basket_f, basket_l, sum_gap = [], [], []
    rho_carry_float, rho_dr_float = [], []

    for t0 in range(n - H):
        tT = t0 + H
        ru = r["USD"][t0]
        f_row, cs_row, dr_row = [], [], []
        for c in CUR:
            s0, sT = X[c][t0], X[c][tT]
            rc = r[c][t0]
            fwd = s0 * (1 + rc * tau) / (1 + ru * tau)
            f = math.log(s0 / sT) + FEE2
            carry = math.log(s0 / fwd)          # = log((1+ru*tau)/(1+rc*tau))
            locked = carry + FEE2
            dr = r[c][tT] - r[c][t0]
            cs = rc - ru                         # annual rate differential
            d = per[c]
            d["float"].append(f)
            d["locked"].append(locked)
            d["carry"].append(carry)
            d["dr"].append(dr)
            d["cs"].append(cs)
            f_row.append(f)
            cs_row.append(cs)
            dr_row.append(dr)
        basket_f.append(st.fmean(f_row))
        basket_l.append(st.fmean(per[c]["locked"][-1] for c in CUR))
        sum_gap.append(sum(per[c]["locked"][-1] - per[c]["float"][-1] for c in CUR))
        rho_carry_float.append(spearman(cs_row, f_row))
        rho_dr_float.append(spearman(dr_row, f_row))

    return per, basket_f, basket_l, sum_gap, rho_carry_float, rho_dr_float


def fmt_pct(x):
    return f"{100 * x:+.3f}%"


def print_horizon(H, per, basket_f, basket_l, sum_gap, rho_c, rho_d):
    print(f"\n=== Horizon {H} calendar days, {len(basket_f)} overlapping windows ===")
    print(f"{'ccy':<5}{'float mean':>12}{'float sd':>10}{'locked mean':>13}{'locked sd':>11}{'% float<locked':>16}")
    for c in CUR:
        f, l = per[c]["float"], per[c]["locked"]
        below = sum(1 for a, b in zip(f, l) if a < b) / len(f)
        print(f"{c:<5}{fmt_pct(st.fmean(f)):>12}{100*st.pstdev(f):>9.3f}%"
              f"{fmt_pct(st.fmean(l)):>13}{100*st.pstdev(l):>10.4f}%{100*below:>15.1f}%")
    print(f"Basket (equal-weight): float mean {fmt_pct(st.fmean(basket_f))} sd {100*st.pstdev(basket_f):.3f}%"
          f" | locked mean {fmt_pct(st.fmean(basket_l))} sd {100*st.pstdev(basket_l):.4f}%")
    print(f"Sum over currencies of (locked - float): mean {fmt_pct(st.fmean(sum_gap))} per window,"
          f" max {fmt_pct(max(sum_gap))}, min {fmt_pct(min(sum_gap))}")
    print(f"Cross-section, 4 currencies per window:")
    print(f"  Spearman(rate differential, float return): mean {st.fmean(rho_c):+.3f},"
          f" share > 0 {100*sum(1 for x in rho_c if x > 0)/len(rho_c):.1f}%")
    print(f"  Spearman(rate change, float return):      mean {st.fmean(rho_d):+.3f},"
          f" share > 0 {100*sum(1 for x in rho_d if x > 0)/len(rho_d):.1f}%")
    print("  (4 points per window, so each rank correlation is coarse)")


UNDEFINED = {"count": 0}


def trailing_corr(series, end, W):
    arr = np.array([s[end - W + 1:end + 1] for s in series])
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(arr)
    # A constant series (e.g. a monthly rate with no step in the window) has no
    # correlation. Count those cases and treat them as zero edges.
    bad = np.isnan(C)
    UNDEFINED["count"] += int(bad.sum()) // 2
    C = np.where(bad, 0.0, C)
    np.fill_diagonal(C, 1.0)
    return C


def multiplex_and_eigen(dates, X, r):
    n = len(dates)
    rets = {c: [math.log(X[c][t] / X[c][t - 1]) for t in range(1, n)] for c in CUR}
    rets = {c: [0.0] + v for c, v in rets.items()}
    drs = {c: [0.0] + [r[c][t] - r[c][t - 1] for t in range(1, n)] for c in CUR}
    spot_series = [rets[c] for c in CUR]
    rate_series = [drs[c] for c in CUR]

    print(f"\n=== Multiplex (trailing {CORR_WINDOW} days, nodes = {', '.join(CUR)}) ===")
    overlap, strength_spot, strength_rate = [], [], []
    iu = np.triu_indices(len(CUR), 1)
    for end in range(CORR_WINDOW, n):
        Cs = trailing_corr(spot_series, end, CORR_WINDOW)
        Cr = trailing_corr(rate_series, end, CORR_WINDOW)
        es, er = Cs[iu], Cr[iu]
        strength_spot.append(es.sum())
        strength_rate.append(er.sum())
        if np.std(es) > 0 and np.std(er) > 0:
            overlap.append(float(np.corrcoef(es, er)[0, 1]))
    print(f"Cross-layer edge agreement (spot vs rate edges): mean {st.fmean(overlap):+.3f},"
          f" sd {st.pstdev(overlap):.3f}, n={len(overlap)}")
    print(f"Layer strength (sum of edge correlations): spot mean {st.fmean(strength_spot):+.3f},"
          f" rate mean {st.fmean(strength_rate):+.3f}")
    print(f"Undefined edges set to 0 (constant series in window): {UNDEFINED['count']}")

    print(f"\n=== Rolling 3D eigen representation (spot correlation, step {EIGEN_STEP} d) ===")
    snaps = []
    for end in range(CORR_WINDOW, n, EIGEN_STEP):
        C = trailing_corr(spot_series, end, CORR_WINDOW)
        w, V = np.linalg.eigh(C)
        order = np.argsort(w)[::-1]
        w, V = w[order], V[:, order]
        snaps.append((dates[end], w, V[:, :3]))

    print(f"{'date':<12}{'lam1':>7}{'lam2':>7}{'lam3':>7}{'top3 share':>12}")
    for d, w, _ in snaps:
        print(f"{d:<12}{w[0]:>7.3f}{w[1]:>7.3f}{w[2]:>7.3f}{100*w[:3].sum()/w.sum():>11.1f}%")

    print("\nSubspace rotation between consecutive snapshots (largest principal angle, degrees):")
    rots = []
    for (d1, _, V1), (d2, _, V2) in zip(snaps, snaps[1:]):
        s = np.linalg.svd(V1.T @ V2, compute_uv=False)
        ang = float(np.degrees(np.arccos(np.clip(s.min(), -1, 1))))
        rots.append(ang)
        print(f"  {d1} -> {d2}: {ang:6.2f} deg")
    if rots:
        print(f"Median {st.median(rots):.2f} deg, max {max(rots):.2f} deg")
        for thr in ROT_THRESHOLDS:
            print(f"  snapshots above {thr:.0f} deg: {sum(1 for x in rots if x > thr)} of {len(rots)}")
        print("  (thresholds from memory, unit still to confirm)")

    last_d, last_w, last_V = snaps[-1]
    print(f"\n3D coordinates at {last_d} (top 3 eigenvectors, one row per currency):")
    for c, row in zip(CUR, last_V):
        print(f"  {c}: " + "  ".join(f"{x:+.3f}" for x in row))


def main():
    dates, X, r = load()
    print(f"Span: {dates[0]} .. {dates[-1]} ({len(dates)} days)")
    print(f"Fee per leg: {FEE*1e4:.1f} bp; forwards by covered interest parity")
    for H in HORIZONS:
        per, bf, bl, sg, rc, rd = horizon_study(dates, X, r, H)
        print_horizon(H, per, bf, bl, sg, rc, rd)
    multiplex_and_eigen(dates, X, r)


if __name__ == "__main__":
    main()
