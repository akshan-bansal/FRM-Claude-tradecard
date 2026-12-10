"""Old name of ``scripts/webhud.py``, kept so commands and units written before the rename still run.

The approval shim was renamed WebHUD on 2026-12-10. Same flags, same process: this file only
hands over to ``webhud.py``.
"""
from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("webhud.py")), run_name="__main__")
