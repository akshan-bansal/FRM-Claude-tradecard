"""Choose the spectral VaR gate's tail index by walk-forward: tune on one split, judge on another.

NEXT_SESSION.md section 12.1. For each symbol in a close panel, runs the engine's walk-forward VaR
backtest (``bsm_event.run_horizon_backtest``: GJR refit every block, ``SemiParamGPD`` on each block's
in-sample residuals, non-overlapping windows) once per tail index, Hill included. Each symbol's test
windows are split in time: the first half tunes, the second half is held out. ``k`` is chosen on the
tuning half only, by the Kupiec LR summed over symbols and levels, then reported on the held-out
half beside the "never weaker than Hill" check: how often the chosen k's 99% VaR is at least Hill's.

At ``--horizon 1`` the ``scaled`` row is exactly the gate's one-day formula. Above one day the gate
runs GJR paths, so the ``path`` row is the gate's and ``scaled`` is the old shortcut, kept to compare.

Panels: a parquet of daily closes, one column per symbol (a ``close`` level of a two-level header is
taken). Symbols are pooled within a panel, but names in one market move together, so the pooled
breach rate is not an independent-sample statistic. Read the per-symbol Kupiec counts beside it.

    python scripts/spectral_tail_k_wf.py --panel reports/rmt_lstm_equities_2026-09-21/panel.parquet
    python scripts/spectral_tail_k_wf.py --panel <closes.parquet> --horizon 5 --ks hill,10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_live_claude.risk.spectral_var import load_engine

LEVELS = (0.95, 0.975, 0.99)


def _closes(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if isinstance(df.columns, pd.MultiIndex):
        df = df["close"]
    return df


def _k(text: str) -> float | None:
    return None if text.strip().lower() == "hill" else float(text)


def _label(k: float | None) -> str:
    return "hill" if k is None else f"{k:g}"


def run(panel: Path, ks: list[float | None], horizon: int, min_train: int, block: int, n_paths: int,
        min_test: int) -> dict[str, dict[str, Any]]:
    """{symbol: {k label: {"hits": {model: (n, levels) bool}, "var": {model: (n, levels)}}}}."""
    be = load_engine()
    out: dict[str, dict[str, Any]] = {}
    df = _closes(panel)
    for sym in df.columns:
        s = df[sym].dropna()
        s = s[s > 0]
        if len(s) < min_train + min_test:
            continue
        dates = [str(d)[:10] for d in s.index]
        for k in ks:
            res = be.run_horizon_backtest(dates, s.to_numpy(float), H=horizon, levels=LEVELS, block=block,
                                          min_train=min_train, tail_k=k, n_paths=n_paths, seed=0,
                                          log=lambda *_a: None)
            hits = {m: np.column_stack([res["hits"][a][m] for a in LEVELS]) for m in res["var"]}
            out.setdefault(str(sym), {})[_label(k)] = {"hits": hits, "var": res["var"]}
        print(f"  {sym}: {len(s)} closes", file=sys.stderr)
    return out


def report(res: dict[str, dict[str, Any]], ks: list[float | None], model: str) -> list[str]:
    be = load_engine()
    labels = [_label(k) for k in ks]
    lines: list[str] = []
    if not res:
        return ["No symbol had enough history."]
    n_test = sorted({len(v[labels[0]]["hits"][model]) for v in res.values()})
    lines.append(f"{len(res)} symbols, {n_test[0]}-{n_test[-1]} test windows each, model `{model}`. "
                 f"Nominal breach % {' / '.join(f'{100 * (1 - a):.2f}' for a in LEVELS)}.")
    score: dict[str, float] = {}
    for part, idx in (("tuning", 0), ("held-out", 1)):
        lines.append("")
        lines.append(f"| {part} | " + " | ".join(f"{a:.3f} breach %" for a in LEVELS)
                     + " | Kupiec LR | 99% Kupiec rejects |")
        lines.append("|---" * (len(LEVELS) + 3) + "|")
        for lab in labels:
            halves = [np.array_split(v[lab]["hits"][model], 2)[idx] for v in res.values()]
            pooled = np.vstack(halves)
            lr = sum(be.kupiec(h[:, j], 1 - a)[0] for h in halves for j, a in enumerate(LEVELS))
            rej = sum(be.kupiec(h[:, -1], 1 - LEVELS[-1])[1] < 0.05 for h in halves)
            if part == "tuning":
                score[lab] = lr
            lines.append(f"| k = {lab} | " + " | ".join(f"{100 * pooled[:, j].mean():.2f}" for j in range(len(LEVELS)))
                         + f" | {lr:.1f} | {rej}/{len(halves)} |")
    best = min(score, key=lambda lab: score[lab])
    lines.append("")
    lines.append(f"Chosen on the tuning split: **k = {best}**.")
    if "hill" in labels:
        for lab in labels:
            if lab == "hill":
                continue
            ge = tot = 0
            lower: list[str] = []
            for sym, v in res.items():
                a = np.array_split(v[lab]["var"][model][:, -1], 2)[1]
                h = np.array_split(v["hill"]["var"][model][:, -1], 2)[1]
                ge, tot = ge + int((a >= h).sum()), tot + len(a)
                if a.mean() < h.mean():
                    lower.append(sym)
            lines.append(f"- k = {lab}: 99% VaR at least Hill's on {100 * ge / tot:.1f}% of held-out windows; "
                         f"lower mean VaR than Hill on {len(lower)} symbols {lower[:8]}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--panel", type=Path, required=True, help="parquet of daily closes, one column per symbol")
    ap.add_argument("--ks", default="hill,3,4,6,10", help="comma-separated tail indices; 'hill' = the Hill estimate")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--min-train", type=int, default=504)
    ap.add_argument("--block", type=int, default=63)
    ap.add_argument("--n-paths", type=int, default=4000, help="GJR paths per window above one day")
    ap.add_argument("--min-test", type=int, default=120, help="skip a symbol with fewer test days than this")
    args = ap.parse_args(argv)
    ks = [_k(t) for t in args.ks.split(",") if t.strip()]
    res = run(args.panel, ks, args.horizon, args.min_train, args.block, args.n_paths, args.min_test)
    print(f"# Spectral VaR tail index, {args.horizon}-day, {args.panel}\n")
    for model in (["scaled"] if args.horizon == 1 else ["path", "scaled"]):
        print("\n".join(report(res, ks, model)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
