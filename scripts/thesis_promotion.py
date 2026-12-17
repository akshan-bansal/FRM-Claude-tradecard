"""Judge the shadow thesis book: which (thesis, action) pairs are ELIGIBLE for the user's approval. Promotes nothing.

    python scripts/thesis_promotion.py                                  # forward rows, closes from the candle cache
    python scripts/thesis_promotion.py --closes <panel.parquet>         # closes from a panel, one column per symbol
    python scripts/thesis_promotion.py --replay                         # replay rows, for information only

Reads the ledger's ``thesis`` stream and daily closes; fetches nothing and writes nothing but the report
(``reports/thesis_promotion_<date>.md``). Bars and method: ``intel/thesis_promotion.py``. Eligible is not promoted: the
user approves a promotion, and phase 6, which would act on one, is not built.
"""
from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trading_live_claude.config.settings import get_settings  # noqa: E402
from trading_live_claude.intel.thesis_promotion import (  # noqa: E402
    PromotionBars,
    evaluate_book,
    evaluate_replay,
    report_markdown,
)
from trading_live_claude.intel.thesis_signal import ThesisBook  # noqa: E402


def closes_from_cache(cache_dir: Path, symbols: set[str]) -> dict[str, pd.Series]:
    """Daily closes per symbol, merged from every cached daily file for it (``data/cache.py`` naming)."""
    out: dict[str, pd.Series] = {}
    for sym in sorted(symbols):
        safe = sym.replace(".", "_").replace("/", "_")
        frames = [pd.read_parquet(p) for p in sorted(cache_dir.glob(f"{safe}_1d_*.parquet"))]
        frames = [f for f in frames if {"time", "close"} <= set(f.columns) and not f.empty]
        if not frames:
            continue
        df = pd.concat(frames).drop_duplicates("time", keep="last").sort_values("time")
        out[sym] = pd.Series(df["close"].to_numpy(float), index=pd.to_datetime(df["time"], utc=True))
    return out


def closes_from_panel(path: Path) -> dict[str, pd.Series]:
    df = pd.read_parquet(path)
    if isinstance(df.columns, pd.MultiIndex):
        df = df["close"]
    return {str(c): df[c].dropna() for c in df.columns}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--closes", type=Path, default=None, help="parquet of daily closes, one column per symbol")
    ap.add_argument("--replay", action="store_true", help="score replay rows instead (never eligible)")
    ap.add_argument("--n-perm", type=int, default=PromotionBars().n_perm)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    book = ThesisBook()
    now = datetime.now(UTC)
    symbols = {str(r.get("symbol")) for r in book.signals(before=now, include_replay=True)}
    settings = get_settings()
    closes = closes_from_panel(args.closes) if args.closes else closes_from_cache(Path(settings.data_cache_dir), symbols)
    missing = sorted(symbols - set(closes))
    bars = PromotionBars(n_perm=args.n_perm)
    rep = (evaluate_replay if args.replay else evaluate_book)(book, closes, now=now, bars=bars)
    text = report_markdown(rep)
    if missing:
        text += f"\nNo daily closes for {len(missing)} symbols: {', '.join(missing[:20])}\n"
    out = args.out or ROOT / "reports" / f"thesis_promotion_{now:%Y-%m-%d}{'_replay' if args.replay else ''}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"[thesis-promotion] report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
