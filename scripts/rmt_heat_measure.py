"""Measure the heat gate's ``corr`` against ``corr_mp`` (Marchenko-Pastur-denoised) on daily closes.

    python scripts/rmt_heat_measure.py --fetch                 # pull Kraken public daily OHLC first
    python scripts/rmt_heat_measure.py --cache DIR --windows 60,120 --sizes 3,5,8

Reads only: changes no gate and no trim. For random books of N names at equal dollar risk, at
random dates, with the trailing T-bar return panel the live loop would use, it reports

  * how far ``corr_mp`` moves the combined open risk from ``corr`` (ratio, and share of books moved
    by more than 5%), and how often a heat cap (set at the 25th / 50th / 75th percentile of the
    ``corr`` risks) is crossed by only one of the two (a verdict flip);
  * which one forecast the NEXT ``--horizon`` bars better. Risks are lognormal-random per name (a
    real book is never equal-risk). The realised combined risk is ``sqrt(r' rho_fwd r)`` on the
    forward window's own sample correlation, so volatility regime shifts, which neither estimator
    claims to forecast, do not pollute the comparison; both estimates are scored against it.

The forecast comparison is the one that matters: a gate change that moves verdicts is only worth
adopting if it also predicts the book's realised co-movement better.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trading_live_claude.risk.risk_model import portfolio_risk  # noqa: E402

PAIRS = ["XBTUSD", "ETHUSD", "SOLUSD", "XRPUSD", "ADAUSD", "DOGEUSD", "DOTUSD", "LINKUSD", "LTCUSD",
         "AVAXUSD", "ATOMUSD", "XLMUSD", "UNIUSD", "BCHUSD", "ETCUSD", "TRXUSD", "NEARUSD",
         "AAVEUSD", "ALGOUSD", "FILUSD"]
OHLC = "https://api.kraken.com/0/public/OHLC"


def fetch(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30.0) as client:
        for pair in PAIRS:
            r = client.get(OHLC, params={"pair": pair, "interval": 1440}).json()
            if r.get("error"):
                print(f"{pair}: {r['error']}")
                continue
            rows = next(v for k, v in r["result"].items() if k != "last")
            df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "vwap", "v", "n"])
            df["time"] = pd.to_datetime(df["t"], unit="s", utc=True)
            df["close"] = df["c"].astype(float)
            df[["time", "close"]].iloc[:-1].to_csv(cache / f"{pair}.csv", index=False)   # drop the open bar
            print(f"{pair}: {len(df) - 1} daily closes")


def load(cache: Path) -> pd.DataFrame:
    cols = {p.stem: pd.read_csv(p, parse_dates=["time"]).set_index("time")["close"]
            for p in sorted(cache.glob("*.csv"))}
    return pd.DataFrame(cols).pct_change().dropna(how="all")


def run(returns: pd.DataFrame, *, windows: list[int], sizes: list[int], horizon: int,
        trials: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    names = list(returns.columns)
    for t in windows:
        for n in sizes:
            for _ in range(trials):
                end = int(rng.integers(t, len(returns) - horizon))
                book = list(rng.choice(names, size=n, replace=False))
                past = returns[book].iloc[end - t:end].dropna()
                fwd = returns[book].iloc[end:end + horizon].dropna()
                if len(past) < t * 0.9 or len(fwd) < horizon * 0.9:
                    continue
                risks = {s: float(100.0 * np.exp(rng.normal(0.0, 0.5))) for s in book}
                rets = {s: past[s] for s in book}
                raw = portfolio_risk(risks, rets, method="corr")
                mp = portfolio_risk(risks, rets, method="corr_mp")
                r = np.array([risks[s] for s in book])
                realised = float(np.sqrt(max(r @ fwd.corr().to_numpy() @ r, 0.0)))
                out.append({"T": t, "N": n, "corr": raw, "corr_mp": mp, "realised": realised})
    return pd.DataFrame(out)


def summarise(df: pd.DataFrame) -> str:
    lines = ["| T | N | books | median mp/corr | moved >5% | verdict flips (of 3 caps x books) | MAE corr | MAE corr_mp | bias corr | bias corr_mp |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (t, n), g in df.groupby(["T", "N"]):
        ratio = g["corr_mp"] / g["corr"]
        caps = np.quantile(g["corr"], [0.25, 0.5, 0.75])
        flips = int(sum(((g["corr"] > c) != (g["corr_mp"] > c)).sum() for c in caps))
        e_raw, e_mp = g["corr"] - g["realised"], g["corr_mp"] - g["realised"]
        lines.append(f"| {t} | {n} | {len(g)} | {ratio.median():.3f} | {(abs(ratio - 1) > 0.05).mean():.0%} | "
                     f"{flips} ({flips / (3 * len(g)):.2%}) | {e_raw.abs().mean():.1f} | {e_mp.abs().mean():.1f} | "
                     f"{e_raw.mean():+.1f} | {e_mp.mean():+.1f} |")
    allm = df.assign(raw_err=(df["corr"] - df["realised"]).abs(), mp_err=(df["corr_mp"] - df["realised"]).abs())
    lines.append(f"\nall books: {len(df)}; corr_mp has the smaller forecast error in "
                 f"{(allm['mp_err'] < allm['raw_err']).mean():.0%} of them "
                 f"(mean abs error {allm['raw_err'].mean():.1f} corr vs {allm['mp_err'].mean():.1f} corr_mp)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cache" / "kraken_daily_ohlc")
    ap.add_argument("--fetch", action="store_true", help="pull Kraken public daily OHLC into --cache first")
    ap.add_argument("--windows", default="60,120")
    ap.add_argument("--sizes", default="3,5,8,12")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--trials", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    if args.fetch:
        fetch(args.cache)
    returns = load(args.cache)
    print(f"{returns.shape[1]} names, {len(returns)} daily returns "
          f"({returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d})")
    df = run(returns, windows=[int(x) for x in args.windows.split(",")],
             sizes=[int(x) for x in args.sizes.split(",")], horizon=args.horizon,
             trials=args.trials, seed=args.seed)
    print(summarise(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
