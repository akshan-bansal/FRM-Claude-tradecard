"""Diff two daily-bar feeds symbol by symbol. Writes reports/feed_diff_<date>.{csv,md}.

Every walk-forward parameter was fitted on Questrade bars; equities now trade on IB. This says how far the two
feeds disagree, so a re-fit is a decision made on numbers. It judges nothing itself.

    # reference = the Questrade shards already in the local cache; checked = a second cache filled from IB
    python scripts/feed_diff.py --symbols XIU.TO,ENB.TO,VDY.TO,SPY --a-cache data/cache --b-cache data/cache_ib

    # or fetch the checked side from IB now (TWS or the gateway must be up; read-only)
    python scripts/feed_diff.py --symbols XIU.TO,SPY --a-cache data/cache --b-ib --years 5

Warm the IB side into its OWN directory (warm_cache.py writes to data/cache by default, where its shards would sit
beside the Questrade ones under the same file names) before pointing --b-cache at it. No Questrade call is made.
"""
from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from trading_live_claude.analysis.feed_diff import cached_bars, compare, group_of, summarise


def _ib_bars(symbols: list[str], years: int) -> dict[str, pd.DataFrame]:
    from trading_live_claude.config import get_settings
    from trading_live_claude.monitor.session import venue_feed
    feed, _ = venue_feed(get_settings(), "ib", money=False)
    end = datetime.now(UTC)
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            out[s] = feed.candles(s, "OneDay", end - timedelta(days=int(365.25 * years)), end)
        except Exception as e:                   # one symbol failing is a row, not the run
            print(f"[feed_diff] {s}: IB fetch failed: {e}", flush=True)
            out[s] = pd.DataFrame()
    return out


def _md(rows: list[dict], summary: pd.DataFrame, a: str, b: str) -> str:
    df = pd.DataFrame(rows)
    lines = [f"# Feed diff {date.today()}", "", f"Reference (A): {a}. Checked (B): {b}.",
             f"{len(df)} symbols, {int((df['overlap'] > 0).sum()) if 'overlap' in df else 0} with overlapping bars.",
             "A close counts as over when the feeds differ by more than 10 bps. Nothing here is a verdict.", ""]
    if not summary.empty:
        lines += ["## Median by group", "", summary.to_markdown(), ""]
    gaps = df[df.get("overlap", 0) == 0]["symbol"].tolist() if "overlap" in df else df["symbol"].tolist()
    if gaps:
        lines += ["## No overlap (not compared)", "", ", ".join(gaps), ""]
    show = [c for c in ("symbol", "group", "overlap", "only_a", "only_b", "close_offset_bps", "close_mean_abs_bps",
                        "close_max_abs_bps", "close_over", "return_corr", "return_diff_std_bps",
                        "high_mean_abs_bps", "low_mean_abs_bps", "adjustment_drift_bps") if c in df]
    lines += ["## Per symbol", "", df[show].round(3).to_markdown(index=False), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", required=True, help="comma-separated")
    ap.add_argument("--a-cache", type=Path, default=Path("data/cache"), help="reference shards (Questrade)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--b-cache", type=Path, help="a cache directory holding the IB shards")
    src.add_argument("--b-ib", action="store_true", help="fetch the IB side now")
    ap.add_argument("--years", type=int, default=5, help="history for --b-ib")
    ap.add_argument("--out", type=Path, default=Path("reports"))
    args = ap.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    b_frames = _ib_bars(symbols, args.years) if args.b_ib else {}
    rows = []
    for s in symbols:
        a = cached_bars(args.a_cache, s)
        b = b_frames[s] if args.b_ib else cached_bars(args.b_cache, s)
        rows.append({"symbol": s, "group": group_of(s), **compare(a, b)})
    summary = summarise(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"feed_diff_{date.today()}"
    pd.DataFrame(rows).to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text(_md(rows, summary, str(args.a_cache), "IB" if args.b_ib else str(args.b_cache)))
    print(f"[feed_diff] wrote {stem}.csv and .md", flush=True)
    if not summary.empty:
        print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
