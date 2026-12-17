"""Print how overlay class-scalar changes spread between asset classes, from state/intel_overlay.jsonl.

Research only: reads the journal, writes nothing, touches no gate or order. See
src/trading_live_claude/intel/overlay_transmission.py for the method and its limits.

    python scripts/overlay_transmission.py [--journal PATH] [--max-lag-hours 48]
"""
from __future__ import annotations

import argparse

from trading_live_claude.intel.overlay_transmission import MIN_SOURCE_CHANGES, from_journal


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--journal", default=None, help="default: <state_dir>/intel_overlay.jsonl")
    ap.add_argument("--max-lag-hours", type=float, default=48.0)
    a = ap.parse_args()
    pairs = from_journal(a.journal, max_lag_s=a.max_lag_hours * 3600.0)
    if not pairs:
        print("No usable overlay journal (missing, empty, or only degraded reads).")
        return
    print(f"{'source':>16} -> {'target':<16} {'T':>9} {'sources':>8} {'pairs':>7} {'mean w':>7} {'same-read':>9}")
    for p in sorted(pairs, key=lambda p: (p.T is None, -abs(p.T or 0.0))):
        t = f"{p.T:+.4f}" if p.T is not None else "   n/a"
        print(f"{p.source:>16} -> {p.target:<16} {t:>9} {p.n_sources:>8} {p.n_pairs:>7} "
              f"{p.mean_weight:>7.3f} {p.coincident_share:>8.0%}")
    print(f"\nn/a = fewer than {MIN_SOURCE_CHANGES} source changes with a later target move (data-first: no estimate).")
    print("Same-timestamp moves are mechanical (one snapshot feeds every class) and are excluded from T.")


if __name__ == "__main__":
    main()
