"""Measure the thesis gates: today's constants against trailing-percentile gates, on the overlay journal.

    python scripts/thesis_gate_rates.py                       # state/intel_overlay.jsonl
    python scripts/thesis_gate_rates.py --journal path.jsonl  # another journal
    python scripts/thesis_gate_rates.py --write               # also reports/thesis_gate_rates_<date>.md

Reads only; changes no gate and no trim. Real reads only (``is_real_read``).
"""
from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trading_live_claude.intel.history import default_overlay_journal  # noqa: E402
from trading_live_claude.intel.thesis_intensity import load_history  # noqa: E402
from trading_live_claude.intel.trailing_gate import replay, report_markdown  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--journal", type=Path, default=None)
    ap.add_argument("--write", action="store_true", help="also write reports/thesis_gate_rates_<date>.md")
    args = ap.parse_args(argv)
    journal = args.journal or default_overlay_journal()
    reads = load_history(journal, since_hours=10 ** 9)
    if not reads:
        print(f"[thesis-gates] no real reads in {journal}")
        return 1
    text = report_markdown(replay(reads))
    print(text)
    if args.write:
        out = ROOT / "reports" / f"thesis_gate_rates_{datetime.now(UTC):%Y-%m-%d}.md"
        out.parent.mkdir(exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"[thesis-gates] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
