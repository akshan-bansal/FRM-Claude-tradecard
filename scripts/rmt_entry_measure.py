"""Measure eigen-aware entry ranking (``entry_diversification``) against plain conviction ranking.

    python scripts/rmt_entry_measure.py --cache DIR --weights 0.5,1.0

Reads only. DIR holds the daily closes ``rmt_heat_measure.py --fetch`` writes. For random dates it
holds 1-2 names, offers 4-6 candidates with random convictions and ``slots`` free positions, lets
``risk.entry_allocation.allocate_entries`` choose with and without the discount (trailing 90 bars,
denoised), and scores the resulting book on the NEXT ``--horizon`` bars:

  * mean pairwise realised correlation of the book (lower = more diversified),
  * combined risk of an equal-risk book, ``sqrt(1' rho 1) / N`` (lower = more diversified),
  * how often the discount changes who gets the slots.

Convictions here are random, so this measures the diversification the discount buys and says
nothing about the return it costs: a high-conviction name can be the correlated one. That half needs
the desk's real signals and realised P&L (``sortino_over_dd``), which this container does not have.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rmt_heat_measure import load  # noqa: E402

from trading_live_claude.risk.entry_allocation import (  # noqa: E402
    EntryCandidate,
    allocate_entries,
    crowding_matrix,
)


def _book_stats(fwd: pd.DataFrame, names: list[str]) -> tuple[float, float]:
    rho = fwd[names].corr().to_numpy()
    n = len(names)
    off = rho[np.triu_indices(n, 1)]
    return float(off.mean()), float(np.sqrt(max(np.ones(n) @ rho @ np.ones(n), 0.0)) / n)


def run(returns: pd.DataFrame, *, weights: list[float], trials: int, horizon: int, window: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(returns.columns)
    rows: list[dict[str, float]] = []
    for _ in range(trials):
        end = int(rng.integers(window, len(returns) - horizon))
        n_held, n_cand, slots = int(rng.integers(1, 3)), int(rng.integers(4, 7)), int(rng.integers(1, 3))
        pick = list(rng.choice(names, size=n_held + n_cand, replace=False))
        held, cands = pick[:n_held], pick[n_held:]
        past, fwd = returns.iloc[end - window:end], returns.iloc[end:end + horizon]
        if past[pick].dropna().shape[0] < window * 0.9 or fwd[pick].dropna().shape[0] < horizon * 0.9:
            continue
        corr = crowding_matrix({s: past[s] for s in pick})
        conv = {s: float(rng.uniform(0.3, 1.0)) for s in cands}
        ec = [EntryCandidate(s, 100.0, 10.0, conv[s]) for s in cands]
        plain = {a.symbol for a in allocate_entries(ec, slots=slots, budget=math.inf) if a.routed}
        rho0, div0 = _book_stats(fwd, held + sorted(plain))
        for w in weights:
            chosen = {a.symbol for a in allocate_entries(ec, slots=slots, budget=math.inf, corr=corr, held=held,
                                                         diversification=w) if a.routed}
            rho1, div1 = _book_stats(fwd, held + sorted(chosen))
            rows.append({"w": w, "changed": float(chosen != plain), "rho_plain": rho0, "rho_div": rho1,
                         "risk_plain": div0, "risk_div": div1})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> str:
    lines = ["| weight | books | slots changed | mean fwd pairwise rho: plain -> diversified | equal-risk combined risk / N: plain -> diversified |",
             "|---|---|---|---|---|"]
    for w, g in df.groupby("w"):
        ch = g[g["changed"] == 1.0]
        lines.append(f"| {w:g} | {len(g)} | {g['changed'].mean():.0%} | {g['rho_plain'].mean():.3f} -> {g['rho_div'].mean():.3f} "
                     f"(changed books {ch['rho_plain'].mean():.3f} -> {ch['rho_div'].mean():.3f}) | "
                     f"{g['risk_plain'].mean():.3f} -> {g['risk_div'].mean():.3f} "
                     f"(changed books {ch['risk_plain'].mean():.3f} -> {ch['risk_div'].mean():.3f}) |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cache" / "kraken_daily_ohlc")
    ap.add_argument("--weights", default="0.5,1.0")
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--window", type=int, default=89)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)
    returns = load(args.cache)
    print(f"{returns.shape[1]} names, {len(returns)} daily returns")
    df = run(returns, weights=[float(x) for x in args.weights.split(",")], trials=args.trials,
             horizon=args.horizon, window=args.window, seed=args.seed)
    print(summarise(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
