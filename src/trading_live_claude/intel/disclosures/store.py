"""Where disclosures and the alerts sent about them are remembered between scans.

SQLite under ``state/disclosures/``. The store is derived and disposable like the ledger projection:
the filings are public, and the ledger holds the permanent record of what the desk saw and said.
Everything orders and windows on ``filed_at``, the moment a filing became knowable.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from .models import Disclosure

_SCHEMA = """
CREATE TABLE IF NOT EXISTS disclosures (
    k TEXT PRIMARY KEY, event_key TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
    filer_id TEXT NOT NULL, filed_at TEXT NOT NULL, amended INTEGER NOT NULL, payload TEXT NOT NULL,
    pending INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_disc_symbol_filed ON disclosures (symbol, filed_at);
CREATE INDEX IF NOT EXISTS ix_disc_event ON disclosures (event_key);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, sent_at TEXT NOT NULL, day TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_alert_symbol ON alerts (symbol, sent_at);
"""


def _k(d: Disclosure) -> str:
    return "|".join(str(p) for p in d.key)


def _ek(d: Disclosure) -> str:
    return "|".join(str(p) for p in d.event_key)


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


class DisclosureStore:
    def __init__(self, state_dir: Path | str) -> None:
        root = Path(state_dir) / "disclosures"
        root.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(root / "disclosures.db")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    # -- disclosures ------------------------------------------------------------------------------

    def add_many(self, disclosures: Iterable[Disclosure]) -> list[Disclosure]:
        """Store what is new, and return only that. A line already held is ignored, however often it is read."""
        fresh: list[Disclosure] = []
        with self._db:
            for d in disclosures:
                cur = self._db.execute(
                    "INSERT OR IGNORE INTO disclosures (k, event_key, symbol, side, filer_id, filed_at, amended, payload) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (_k(d), _ek(d), d.symbol, d.side, d.filer_id, _iso(d.filed_at), int(d.amended), d.model_dump_json()),
                )
                if cur.rowcount:
                    fresh.append(d)
        return fresh

    def mark_pending(self, disclosures: Iterable[Disclosure]) -> None:
        """Keep these for the next scan: an alert about them could not be delivered."""
        with self._db:
            self._db.executemany("UPDATE disclosures SET pending = 1 WHERE k = ?", [(_k(d),) for d in disclosures])

    def take_pending(self) -> list[Disclosure]:
        """Filings whose alert failed last time, handed back once. A failure again must mark them again."""
        with self._db:
            rows = self._db.execute("SELECT payload FROM disclosures WHERE pending = 1 ORDER BY filed_at, k").fetchall()
            self._db.execute("UPDATE disclosures SET pending = 0 WHERE pending = 1")
        return [Disclosure.model_validate_json(p) for (p,) in rows]

    def earlier_report_of(self, d: Disclosure) -> bool:
        """Has the same trade (same filer, symbol, side, day) already been reported in another filing?"""
        row = self._db.execute(
            "SELECT 1 FROM disclosures WHERE event_key = ? AND k != ? LIMIT 1", (_ek(d), _k(d))
        ).fetchone()
        return row is not None

    def window(self, symbol: str, side: str, *, until: datetime, days: int) -> list[Disclosure]:
        """Filings in ``symbol`` of one side that became public in the ``days`` before ``until``.

        This is the only windowing query, and it is on ``filed_at``: a trade's own date cannot place it.
        One row per trade, an amendment collapsing into the report it amends.
        """
        start = until - timedelta(days=days)
        rows = self._db.execute(
            "SELECT payload FROM disclosures WHERE symbol = ? AND side = ? AND filed_at > ? AND filed_at <= ? "
            "ORDER BY filed_at, k",
            (symbol, side, _iso(start), _iso(until)),
        ).fetchall()
        seen: dict[tuple[str, str, str, str, date], Disclosure] = {}
        for (payload,) in rows:
            d = Disclosure.model_validate_json(payload)
            seen[d.event_key] = d
        return list(seen.values())

    # -- alerts sent ------------------------------------------------------------------------------

    def record_alert(self, symbol: str, at: datetime) -> None:
        with self._db:
            self._db.execute("INSERT INTO alerts (symbol, sent_at, day) VALUES (?,?,?)",
                             (symbol, _iso(at), at.astimezone(UTC).date().isoformat()))

    def last_alert(self, symbol: str) -> datetime | None:
        row = self._db.execute("SELECT MAX(sent_at) FROM alerts WHERE symbol = ?", (symbol,)).fetchone()
        return datetime.fromisoformat(row[0]) if row and row[0] else None

    def alerts_on(self, day: date) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM alerts WHERE day = ?", (day.isoformat(),)).fetchone()
        return int(row[0])
