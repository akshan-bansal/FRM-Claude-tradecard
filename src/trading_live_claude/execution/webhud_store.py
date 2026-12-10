"""The WebHUD web app's own state, in a SQL database.

What lives here is what the web app remembers for the person using it, and nothing else:

* ``prefs``        theme, the book a page opens on, how dense tables are;
* ``hud_layouts``  the command centre's saved panel arrangements;
* ``onboarding``   which onboarding steps the person marked done.

Trading facts never do. Equity, positions, fills, prompts and verdicts stay in the journals and the
hash-chained ledger under ``state/`` (CLAUDE.md: ``state/`` files are ground truth), and every page
reads them through the WebHUD's routes. An onboarding *check* (is the kill switch clear, is a card
paired) is derived on each request and never stored; only the person's acknowledgement of a step is.

The database is a SQLite file beside the journals by default, or Postgres when
``TRADECARD_APP_DB_URL`` (or ``--app-db-url``) says ``postgresql+psycopg://...``. SQLAlchemy Core
keeps one code path for both. The schema is versioned: each migration runs once, in a transaction,
and is recorded in ``webhud_schema`` with a checksum of its description, so a database written by a
newer WebHUD is refused rather than misread.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Connection,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    event,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine, make_url

APP_DB_ENV = "TRADECARD_APP_DB_URL"
APP_DB_FILE = "webhud.db"

metadata = MetaData()

schema_table = Table(
    "webhud_schema", metadata,
    Column("version", Integer, primary_key=True),
    Column("description", Text, nullable=False),
    Column("checksum", String(64), nullable=False),
    Column("applied_at", String(40), nullable=False),
)
prefs_table = Table(
    "prefs", metadata,
    Column("key", String(64), primary_key=True),
    Column("value", Text, nullable=False),            # JSON
    Column("updated_at", String(40), nullable=False),
)
layouts_table = Table(
    "hud_layouts", metadata,
    Column("id", String(64), primary_key=True),
    Column("name", String(80), nullable=False),
    Column("panels", Text, nullable=False),           # JSON list of {i, type, x, y, w, h}
    Column("updated_at", String(40), nullable=False),
)
onboarding_table = Table(
    "onboarding", metadata,
    Column("step", String(64), primary_key=True),
    Column("done_at", String(40), nullable=False),
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Migration:
    version: int
    description: str
    apply: Callable[[Connection], None]

    @property
    def checksum(self) -> str:
        return hashlib.sha256(f"{self.version}:{self.description}".encode()).hexdigest()


def _v1(conn: Connection) -> None:
    for t in (prefs_table, layouts_table, onboarding_table):
        t.create(conn, checkfirst=True)


MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "prefs, hud_layouts and onboarding: the web app's own state, no trading facts", _v1),
)
SCHEMA_VERSION = MIGRATIONS[-1].version


class StoreError(ValueError):
    """A request the store refuses: what was wrong, in words a person can act on."""


# ---------------------------------------------------------------------------------------------- #
# validation: what the web app may write                                                         #
# ---------------------------------------------------------------------------------------------- #

PREF_RULES: dict[str, Callable[[Any], bool]] = {
    "theme": lambda v: v in ("system", "dark", "light"),
    "density": lambda v: v in ("comfortable", "compact"),
    "default_book": lambda v: v is None or (isinstance(v, str) and 0 < len(v) <= 64),
    "home": lambda v: isinstance(v, str) and v.startswith("/app") and len(v) <= 80,
}
PREF_DEFAULTS: dict[str, Any] = {"theme": "dark", "density": "comfortable", "default_book": None,
                                 "home": "/app"}
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_PANEL_TYPE = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
MAX_PANELS = 40
ONBOARDING_STEPS = ("start", "connect", "checks", "card", "tour")


def _check_panels(panels: Any) -> list[dict[str, Any]]:
    if not isinstance(panels, list) or not panels:
        raise StoreError("A layout needs at least one panel.")
    if len(panels) > MAX_PANELS:
        raise StoreError(f"A layout holds at most {MAX_PANELS} panels; this one has {len(panels)}.")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in panels:
        if not isinstance(p, dict):
            raise StoreError("Each panel is an object with i, type, x, y, w and h.")
        i, kind = p.get("i"), p.get("type")
        if not isinstance(i, str) or not _ID.match(i) or i in seen:
            raise StoreError(f"Panel id {i!r} is missing, repeated or not lower-case letters and digits.")
        if not isinstance(kind, str) or not _PANEL_TYPE.match(kind):
            raise StoreError(f"Panel {i} has no recognisable type.")
        raw = {k: p.get(k) for k in ("x", "y", "w", "h")}
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in raw.values()):
            raise StoreError(f"Panel {i}: x, y, w and h must be whole numbers.")
        dims: dict[str, int] = {k: int(v) for k, v in raw.items() if isinstance(v, int)}
        if not (0 <= dims["x"] < 12 and 0 <= dims["y"] < 200 and 1 <= dims["w"] <= 12 and 1 <= dims["h"] <= 24):
            raise StoreError(f"Panel {i} sits outside the 12-column grid.")
        seen.add(i)
        out.append({"i": i, "type": kind, **dims})
    return out


# ---------------------------------------------------------------------------------------------- #
# the store                                                                                      #
# ---------------------------------------------------------------------------------------------- #

def default_url(state_dir: Path | None, approval_db: Path | None = None) -> str:
    """SQLite beside the journals; beside the approval database; or in memory (says so in status)."""
    for d in (state_dir, approval_db.parent if approval_db is not None else None):
        if d is not None:
            return f"sqlite:///{(Path(d) / APP_DB_FILE).resolve()}"
    return "sqlite://"


def describe_url(url: str) -> str:
    """Where a store lives, for a person to read: a file, memory, or host:port/db. Never the password."""
    u = make_url(url)
    if u.get_backend_name() == "postgresql":
        return f"{u.host or 'localhost'}:{u.port or 5432}/{u.database or ''}"
    return u.database or "memory"


def open_app_store(url: str | None, state_dir: Path | None = None,
                   approval_db: Path | None = None) -> WebAppStore:
    """The store a WebHUD opens: the URL given (or ``TRADECARD_APP_DB_URL``), else SQLite beside the state."""
    import os
    resolved = url or os.environ.get(APP_DB_ENV) or default_url(state_dir, approval_db)
    return WebAppStore(resolved)


class WebAppStore:
    def __init__(self, url: str) -> None:
        u = make_url(url)
        if u.drivername == "postgresql":     # the plain scheme means psycopg2; the postgres extra ships psycopg 3
            u = u.set(drivername="postgresql+psycopg")
        self.url = u.render_as_string(hide_password=False)
        self.backend = u.get_backend_name()
        if self.backend not in ("sqlite", "postgresql"):
            raise StoreError(f"The app database must be SQLite or Postgres, not {self.backend}.")
        kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}
        if self.backend == "sqlite":
            if u.database:
                Path(u.database).parent.mkdir(parents=True, exist_ok=True)
            kwargs["connect_args"] = {"check_same_thread": False}
            if not u.database:          # in memory: one connection, or every checkout is a new database
                from sqlalchemy.pool import StaticPool
                kwargs["poolclass"] = StaticPool
        self.engine: Engine = create_engine(u, **kwargs)
        if self.backend == "sqlite":
            event.listen(self.engine, "connect", _sqlite_pragmas)
        self.migrate()

    # -- schema ------------------------------------------------------------------------------- #
    def migrate(self) -> int:
        with self.engine.begin() as conn:
            schema_table.create(conn, checkfirst=True)
            applied = {r.version: r.checksum for r in conn.execute(select(schema_table))}
            newer = [v for v in applied if v > SCHEMA_VERSION]
            if newer:
                raise StoreError(f"This database was written by a newer WebHUD (schema {max(newer)}; this one "
                                 f"knows {SCHEMA_VERSION}). Upgrade the WebHUD, or point it at another database.")
            for m in MIGRATIONS:
                if m.version in applied:
                    if applied[m.version] != m.checksum:
                        raise StoreError(f"Schema step {m.version} in this database is not the one this "
                                         "WebHUD ships. Point it at the database it created.")
                    continue
                m.apply(conn)
                conn.execute(insert(schema_table).values(version=m.version, description=m.description,
                                                         checksum=m.checksum, applied_at=_now()))
        return SCHEMA_VERSION

    def status(self) -> dict[str, Any]:
        u = make_url(self.url)
        where = describe_url(self.url)
        with self.engine.connect() as conn:
            version = max((r.version for r in conn.execute(select(schema_table.c.version))), default=0)
        return {"backend": self.backend, "where": where, "schema_version": version,
                "persistent": not (self.backend == "sqlite" and not u.database),
                "holds": ["prefs", "hud_layouts", "onboarding"],
                "never_holds": "trading facts: those stay in the journals and the ledger under state/"}

    # -- prefs -------------------------------------------------------------------------------- #
    def prefs(self) -> dict[str, Any]:
        out = dict(PREF_DEFAULTS)
        with self.engine.connect() as conn:
            for r in conn.execute(select(prefs_table)):
                if r.key in PREF_RULES:
                    out[r.key] = json.loads(r.value)
        return out

    def set_prefs(self, changes: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(changes, dict) or not changes:
            raise StoreError("Send at least one preference to change.")
        for k, v in changes.items():
            rule = PREF_RULES.get(k)
            if rule is None:
                raise StoreError(f"There is no preference called {k!r}. Known: {', '.join(PREF_RULES)}.")
            if not rule(v):
                raise StoreError(f"{v!r} is not a value {k} can take.")
        with self.engine.begin() as conn:
            for k, v in changes.items():
                self._upsert(conn, prefs_table, "key", k, value=json.dumps(v), updated_at=_now())
        return self.prefs()

    # -- layouts ------------------------------------------------------------------------------ #
    def layouts(self) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(layouts_table).order_by(layouts_table.c.name)).all()
        return [{"id": r.id, "name": r.name, "panels": json.loads(r.panels), "updated_at": r.updated_at}
                for r in rows]

    def save_layout(self, layout_id: str, name: Any, panels: Any) -> dict[str, Any]:
        if not _ID.match(layout_id or ""):
            raise StoreError("A layout id is 1 to 64 lower-case letters, digits, dashes or underscores.")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
            raise StoreError("Give the layout a name of 1 to 80 characters.")
        clean = _check_panels(panels)
        with self.engine.begin() as conn:
            self._upsert(conn, layouts_table, "id", layout_id, name=name.strip(),
                         panels=json.dumps(clean), updated_at=_now())
        return next(x for x in self.layouts() if x["id"] == layout_id)

    def delete_layout(self, layout_id: str) -> bool:
        with self.engine.begin() as conn:
            return conn.execute(delete(layouts_table).where(layouts_table.c.id == layout_id)).rowcount > 0

    # -- onboarding --------------------------------------------------------------------------- #
    def onboarding(self) -> dict[str, str | None]:
        with self.engine.connect() as conn:
            done = {r.step: r.done_at for r in conn.execute(select(onboarding_table))}
        return {s: done.get(s) for s in ONBOARDING_STEPS}

    def mark_step(self, step: str, done: bool) -> dict[str, str | None]:
        if step not in ONBOARDING_STEPS:
            raise StoreError(f"There is no onboarding step called {step!r}. Steps: {', '.join(ONBOARDING_STEPS)}.")
        with self.engine.begin() as conn:
            if done:
                self._upsert(conn, onboarding_table, "step", step, done_at=_now())
            else:
                conn.execute(delete(onboarding_table).where(onboarding_table.c.step == step))
        return self.onboarding()

    # -- helpers ------------------------------------------------------------------------------ #
    @staticmethod
    def _upsert(conn: Connection, table: Table, key_col: str, key: str, **values: Any) -> None:
        """Update the row, or insert it. Portable across SQLite and Postgres; the WebHUD is one writer."""
        col = table.c[key_col]
        if conn.execute(update(table).where(col == key).values(**values)).rowcount == 0:
            conn.execute(insert(table).values({key_col: key, **values}))

    def close(self) -> None:
        self.engine.dispose()


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA busy_timeout=5000")
    cur.close()
