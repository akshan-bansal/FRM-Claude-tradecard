"""Write noise_plan.csv: the background recordings to collect per sector for wake-word training.

  python noise_plan.py

Each row is one environment to record for at least 30 minutes, as 16 kHz mono WAV, into
noise/<sector>/. Record on the GenMachine's own microphone where possible.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sectors import SECTORS  # noqa: E402

MINUTES = 30


def main() -> None:
    rows = [(key, sector["name"], sound, f"noise/{key}/", MINUTES)
            for key, sector in SECTORS.items() for sound in sector["noise"]]
    with (HERE / "noise_plan.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sector", "sector_name", "environment", "folder", "minutes"])
        writer.writerows(rows)
    print(f"Wrote noise_plan.csv: {len(rows)} environments, {len(rows) * MINUTES / 60:.0f} hours of recording")


if __name__ == "__main__":
    main()
