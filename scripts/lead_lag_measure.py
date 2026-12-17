"""Measure the heat gate's Dimson lead-lag (``corr_lead_lag``) against same-day correlation, across venues.

    python scripts/lead_lag_measure.py --fred DIR --kraken DIR

Reads only. ``--fred`` holds FRED ``fredgraph.csv`` downloads (NIKKEI225, SP500, NASDAQCOM); ``--kraken``
holds the daily closes ``rmt_heat_measure.py --fetch`` writes. Tokyo closes before New York opens, so
same-day daily correlation understates how the two move together; Dimson lags add the cross terms back.

The score is a forecast one: books of 2-4 names drawn across the venues, risk estimated the way the live loop
does it (trailing 90 daily bars aligned by UTC date, ``portfolio_risk(method="corr", lead_lag=L)``), against
the realised combined risk over the next ``--horizon`` bars measured on non-overlapping weekly returns,
which asynchronous closes barely touch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trading_live_claude.risk.risk_model import portfolio_risk  # noqa: E402


def load_panel(fred: Path, kraken: Path | None) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for p in sorted(fred.glob("*.csv")):
        df = pd.read_csv(p)
        s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        s.index = pd.to_datetime(df.iloc[:, 0], utc=True)
        cols[p.stem] = s.dropna()
    if kraken is not None:
        for p in sorted(kraken.glob("*.csv")):
            df = pd.read_csv(p, parse_dates=["time"])
            s = df.set_index("time")["close"]
            s.index = pd.DatetimeIndex(s.index).tz_convert("UTC").normalize()
            cols[p.stem] = s
    return pd.DataFrame(cols)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fred", type=Path, required=True)
    ap.add_argument("--kraken", type=Path, default=None)
    ap.add_argument("--window", type=int, default=90)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--trials", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args(argv)
    closes = load_panel(a.fred, a.kraken)
    equities = [c for c in ("NIKKEI225", "SP500", "NASDAQCOM") if c in closes]
    crypto = [c for c in closes.columns if c not in equities]

    # The pair the correction is for, read three ways over the overlap.
    both = closes[["NIKKEI225", "SP500"]].dropna()
    r = both.pct_change().dropna()
    wk = both.resample("W-FRI").last().pct_change().dropna()
    x = r.to_numpy() - r.to_numpy().mean(axis=0)
    c0 = (x[:, 0] * x[:, 1]).mean()
    c1 = c0 + (x[1:, 0] * x[:-1, 1]).mean() + (x[:-1, 0] * x[1:, 1]).mean()
    v = x.var(axis=0)
    print(f"NIKKEI225 vs SP500, {len(r)} shared days: same-day {r.corr().iloc[0, 1]:.2f}, "
          f"Dimson lag 1 {c1 / np.sqrt(v[0] * v[1]):.2f}, weekly {wk.corr().iloc[0, 1]:.2f}")

    rets = closes.pct_change(fill_method=None)
    rng = np.random.default_rng(a.seed)
    rows = []
    for _ in range(a.trials):
        n_eq = int(rng.integers(1, len(equities) + 1))
        n_cr = int(rng.integers(0, 3)) if crypto else 0
        if n_eq + n_cr < 2:
            n_cr = 1 if crypto else 0
            if n_eq + n_cr < 2:
                continue
        book = list(rng.choice(equities, n_eq, replace=False)) + (list(rng.choice(crypto, n_cr, replace=False)) if n_cr else [])
        end = int(rng.integers(a.window * 2, len(rets) - a.horizon * 2))
        past = rets[book].iloc[:end].dropna().iloc[-a.window:]
        fwd_px = closes[book].iloc[end:end + a.horizon * 2].dropna().iloc[: a.horizon]
        if len(past) < a.window * 0.9 or len(fwd_px) < a.horizon * 0.8:
            continue
        risks = {s: float(100.0 * np.exp(rng.normal(0.0, 0.4))) for s in book}
        series = {s: past[s] for s in book}
        r0 = portfolio_risk(risks, series, method="corr", lead_lag=0)
        r1 = portfolio_risk(risks, series, method="corr", lead_lag=1)
        weekly = fwd_px.resample("W-FRI").last().pct_change().dropna()
        if len(weekly) < 10:
            continue
        w = np.array([risks[s] for s in book])
        truth = float(np.sqrt(max(w @ weekly.corr().to_numpy() @ w, 0.0)))
        rows.append({"mixed": n_eq >= 1 and (n_cr > 0 or ("NIKKEI225" in book and len(set(book) & {"SP500", "NASDAQCOM"}) > 0)),
                     "r0": r0, "r1": r1, "truth": truth})
    df = pd.DataFrame(rows)
    for label, g in (("all books", df), ("books spanning Tokyo and New York, or equity and crypto", df[df["mixed"]])):
        e0, e1 = (g["r0"] - g["truth"]), (g["r1"] - g["truth"])
        print(f"{label}: {len(g)} books; lag1/lag0 median {np.median(g['r1'] / g['r0']):.3f}; "
              f"error vs weekly truth: MAE {e0.abs().mean():.1f} (lag 0) vs {e1.abs().mean():.1f} (lag 1), "
              f"bias {e0.mean():+.1f} vs {e1.mean():+.1f}; lag 1 closer in {(e1.abs() < e0.abs()).mean():.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
