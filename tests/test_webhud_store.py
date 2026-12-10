"""The WebHUD's app database: SQLite by default, Postgres by URL, and only the web app's own state.

Postgres runs when ``TRADECARD_TEST_POSTGRES_URL`` names a database the test may write (CI's compose
profile sets one); otherwise those cases skip and the SQLite cases carry the same assertions.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import insert, text

from trading_live_claude.execution.webhud_store import (
    APP_DB_ENV,
    MAX_PANELS,
    ONBOARDING_STEPS,
    PREF_DEFAULTS,
    SCHEMA_VERSION,
    StoreError,
    WebAppStore,
    default_url,
    describe_url,
    open_app_store,
    schema_table,
)

PG = os.environ.get("TRADECARD_TEST_POSTGRES_URL")


@pytest.fixture(params=["file", "memory", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "postgres":
        if not PG:
            pytest.skip("TRADECARD_TEST_POSTGRES_URL is not set")
        s = WebAppStore(PG)
        with s.engine.begin() as conn:    # a clean slate on a shared server
            for t in ("prefs", "hud_layouts", "onboarding"):
                conn.execute(text(f"DELETE FROM {t}"))
    else:
        s = WebAppStore(f"sqlite:///{tmp_path / 'webhud.db'}" if request.param == "file" else "sqlite://")
    yield s
    s.close()


PANELS = [{"i": "equity", "type": "meter", "x": 0, "y": 0, "w": 6, "h": 4},
          {"i": "queue", "type": "pending", "x": 6, "y": 0, "w": 6, "h": 4}]


def test_defaults_before_anything_is_written(store: WebAppStore) -> None:
    assert store.prefs() == PREF_DEFAULTS
    assert store.layouts() == []
    assert store.onboarding() == {s: None for s in ONBOARDING_STEPS}


def test_prefs_round_trip_and_refusals(store: WebAppStore) -> None:
    out = store.set_prefs({"theme": "dark", "density": "compact", "home": "/app/trade-desk"})
    assert out["theme"] == "dark" and out["density"] == "compact" and out["home"] == "/app/trade-desk"
    assert store.prefs() == out
    for bad in ({"theme": "neon"}, {"density": 3}, {"home": "https://elsewhere"}, {"secret": "x"}, {}):
        with pytest.raises(StoreError):
            store.set_prefs(bad)
    assert store.prefs() == out          # a refused write changes nothing


def test_a_refused_batch_writes_none_of_it(store: WebAppStore) -> None:
    with pytest.raises(StoreError):
        store.set_prefs({"theme": "light", "density": "tiny"})
    assert store.prefs()["theme"] == PREF_DEFAULTS["theme"]


def test_layouts_save_replace_delete(store: WebAppStore) -> None:
    saved = store.save_layout("main", "Main desk", PANELS)
    assert saved["panels"] == PANELS and saved["name"] == "Main desk"
    store.save_layout("main", "Main desk", PANELS[:1])
    assert [x["panels"] for x in store.layouts()] == [PANELS[:1]]
    assert store.delete_layout("main") is True
    assert store.delete_layout("main") is False
    assert store.layouts() == []


@pytest.mark.parametrize("panels", [
    [],
    [{"i": "a", "type": "meter", "x": 12, "y": 0, "w": 1, "h": 1}],
    [{"i": "a", "type": "meter", "x": 0, "y": 0, "w": 13, "h": 1}],
    [{"i": "a", "type": "meter", "x": 0, "y": 0, "w": 1, "h": 1}] * 2,
    [{"i": "A B", "type": "meter", "x": 0, "y": 0, "w": 1, "h": 1}],
    [{"i": "a", "type": "<script>", "x": 0, "y": 0, "w": 1, "h": 1}],
    [{"i": "a", "type": "meter", "x": 0.5, "y": 0, "w": 1, "h": 1}],
    [{"i": "a", "type": "meter", "x": True, "y": 0, "w": 1, "h": 1}],
    [{"i": f"p{n}", "type": "meter", "x": 0, "y": n, "w": 1, "h": 1} for n in range(MAX_PANELS + 1)],
])
def test_layouts_refuse_what_the_grid_cannot_hold(store: WebAppStore, panels: list) -> None:
    with pytest.raises(StoreError):
        store.save_layout("main", "Main", panels)
    assert store.layouts() == []


def test_layout_ids_and_names_are_checked(store: WebAppStore) -> None:
    for lid, name in (("Main", "x"), ("", "x"), ("a" * 65, "x"), ("main", ""), ("main", "x" * 81), ("main", 3)):
        with pytest.raises(StoreError):
            store.save_layout(lid, name, PANELS)


def test_onboarding_steps_mark_and_unmark(store: WebAppStore) -> None:
    out = store.mark_step("start", True)
    assert out["start"] is not None and out["connect"] is None
    assert store.mark_step("start", False)["start"] is None
    with pytest.raises(StoreError):
        store.mark_step("skip-the-checks", True)


def test_file_store_survives_a_restart(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'webhud.db'}"
    a = WebAppStore(url)
    a.set_prefs({"theme": "light"})
    a.save_layout("main", "Main", PANELS)
    a.close()
    b = WebAppStore(url)
    assert b.prefs()["theme"] == "light" and b.layouts()[0]["id"] == "main"
    assert b.status()["schema_version"] == SCHEMA_VERSION and b.status()["persistent"] is True


def test_memory_store_says_it_does_not_persist() -> None:
    st = WebAppStore("sqlite://").status()
    assert st["persistent"] is False and st["where"] == "memory"


def test_a_newer_schema_is_refused(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'webhud.db'}"
    s = WebAppStore(url)
    with s.engine.begin() as conn:
        conn.execute(insert(schema_table).values(version=SCHEMA_VERSION + 1, description="future",
                                                 checksum="0" * 64, applied_at="2030-01-01"))
    s.close()
    with pytest.raises(StoreError, match="newer WebHUD"):
        WebAppStore(url)


def test_a_rewritten_migration_is_refused(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'webhud.db'}"
    s = WebAppStore(url)
    with s.engine.begin() as conn:
        conn.execute(text("UPDATE webhud_schema SET checksum = :c WHERE version = 1"), {"c": "f" * 64})
    s.close()
    with pytest.raises(StoreError, match="not the one"):
        WebAppStore(url)


def test_only_sqlite_or_postgres() -> None:
    with pytest.raises(StoreError, match="SQLite or Postgres"):
        WebAppStore("mysql://u@h/db")


def test_postgres_status_never_shows_the_password() -> None:
    where = describe_url("postgresql+psycopg://desk:hunter2@db.internal:5433/webhud")
    assert where == "db.internal:5433/webhud" and "hunter2" not in where and "desk" not in where


def test_default_url_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert default_url(tmp_path).endswith("/webhud.db")
    assert default_url(None, tmp_path / "approval.db") == f"sqlite:///{(tmp_path / 'webhud.db').resolve()}"
    assert default_url(None) == "sqlite://"
    monkeypatch.setenv(APP_DB_ENV, f"sqlite:///{tmp_path / 'from-env.db'}")
    assert open_app_store(None, tmp_path).status()["where"].endswith("from-env.db")
    assert open_app_store(f"sqlite:///{tmp_path / 'given.db'}", tmp_path).status()["where"].endswith("given.db")


def test_the_store_holds_no_trading_tables(tmp_path: Path) -> None:
    s = WebAppStore(f"sqlite:///{tmp_path / 'webhud.db'}")
    with s.engine.connect() as conn:
        names = {r[0] for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))}
    assert names == {"webhud_schema", "prefs", "hud_layouts", "onboarding"}
