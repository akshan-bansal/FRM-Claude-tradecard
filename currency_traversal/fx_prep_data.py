"""Prepare aligned daily inputs for fx_multi_backtest.py.

Reads raw files in data/raw/ and writes:
  data/fx_closes_daily.csv  date, EURUSD, GBPUSD, USDJPY, USDCHF  (Kraken daily closes)
  data/rates_daily.csv      date, EUR, USD, GBP, JPY, CHF          (annual decimal rates, forward-filled)
  data/check_ecb_vs_kraken.csv  date, ecb_EURUSD, kraken_EURUSD, pct_diff

Sources
  Kraken public OHLC (daily, UTC close). Open bar of today is dropped.
  ECB EXR EUR/USD reference rate (14:15 CET fix), used as a cross-check only.
  EUR: ECB EST B.EU000A2X2A25 (EUR short-term rate, STR), percent.
  USD: FRED SOFR, percent.
  GBP: FRED IUDSOIA (SONIA), percent.
  JPY: FRED IRSTCI01JPM156N (call money, monthly), percent.
  CHF: FRED IR3TIB01CHM156N (3-month interbank, monthly), percent. Proxy for policy rate.
"""

import csv
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repo root; data/ lives there
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data")
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF"]


def read_kraken(pair):
    with open(os.path.join(RAW, f"kraken_{pair}.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    if d.get("error"):
        sys.exit(f"Kraken error for {pair}: {d['error']}")
    rows = next(v for k, v in d["result"].items() if k != "last")
    today = dt.datetime.now(dt.timezone.utc).date()
    out = {}
    for r in rows:
        day = dt.datetime.fromtimestamp(r[0], dt.timezone.utc).date()
        if day >= today:  # open bar, not a close
            continue
        out[day.isoformat()] = float(r[4])
    return out


def read_series(fname, col, scale=1.0):
    """Return {iso date: value/scale} from a FRED- or ECB-style csv."""
    out = {}
    with open(os.path.join(RAW, fname), newline="", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        date_col = "TIME_PERIOD" if "TIME_PERIOD" in rdr.fieldnames else rdr.fieldnames[0]
        val_col = col if col in rdr.fieldnames else rdr.fieldnames[-1]
        for row in rdr:
            v = (row.get(val_col) or "").strip()
            if v and v != ".":
                out[row[date_col][:10]] = float(v) / scale
    return out


def ffill(series, dates):
    filled, last = {}, None
    keys = sorted(series)
    i = 0
    for d in dates:
        while i < len(keys) and keys[i] <= d:
            last = series[keys[i]]
            i += 1
        filled[d] = last
    return filled


def main():
    kr = {p: read_kraken(p) for p in PAIRS}
    common = sorted(set.intersection(*(set(v) for v in kr.values())))
    print(f"Kraken common daily dates: {len(common)} ({common[0]} .. {common[-1]})")

    with open(os.path.join(OUT, "fx_closes_daily.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date"] + PAIRS)
        for d in common:
            w.writerow([d] + [kr[p][d] for p in PAIRS])

    rates = {
        "EUR": read_series("estr.csv", "OBS_VALUE", 100.0),
        "USD": read_series("SOFR.csv", "SOFR", 100.0),
        "GBP": read_series("IUDSOIA.csv", "IUDSOIA", 100.0),
        "JPY": read_series("IRSTCI01JPM156N.csv", "IRSTCI01JPM156N", 100.0),
        "CHF": read_series("IR3TIB01CHM156N.csv", "IR3TIB01CHM156N", 100.0),
    }
    filled = {c: ffill(s, common) for c, s in rates.items()}
    for c, s in rates.items():
        last = max(s)
        print(f"  {c} rate: {len(s)} obs, last {last}, last value {s[last]*100:.3f}%")

    with open(os.path.join(OUT, "rates_daily.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "EUR", "USD", "GBP", "JPY", "CHF"])
        for d in common:
            w.writerow([d] + [filled[c][d] for c in ["EUR", "USD", "GBP", "JPY", "CHF"]])

    ecb = read_series("ecb_USD.csv", "OBS_VALUE")
    ecb_ref = {}
    with open(os.path.join(RAW, "ecb_USD.csv"), newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v = (row.get("OBS_VALUE") or "").strip()
            if v:
                ecb_ref[row["TIME_PERIOD"]] = float(v)
    diffs = []
    with open(os.path.join(OUT, "check_ecb_vs_kraken.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "ecb_EURUSD", "kraken_EURUSD", "pct_diff"])
        for d in common:
            if d in ecb_ref:
                pdiff = 100.0 * (kr["EURUSD"][d] / ecb_ref[d] - 1.0)
                diffs.append(abs(pdiff))
                w.writerow([d, ecb_ref[d], kr["EURUSD"][d], f"{pdiff:.4f}"])
    if diffs:
        diffs.sort()
        print(f"ECB vs Kraken EURUSD: {len(diffs)} common dates, "
              f"median |diff| {diffs[len(diffs)//2]:.3f}%, max {diffs[-1]:.3f}%")


if __name__ == "__main__":
    main()
