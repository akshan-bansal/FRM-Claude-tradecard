"""uvicorn runners for the WebHUD.

The FastAPI app lives in :mod:`.approval_asgi`; this module just spins
uvicorn against it — either blocking (``run_webhud``) or in a daemon
thread (``start_webhud_thread``, used by the paper scripts).

Uvicorn's own ``run()`` installs signal handlers, which requires the
main thread. For the thread-launched variant we build a
``uvicorn.Config`` + ``uvicorn.Server`` manually and run its ``serve()``
coroutine on a fresh event loop inside the thread.
"""
from __future__ import annotations

import asyncio
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..intel.vs_engine import DEFAULT_WRITEUP_DIR
from .approval import CardRegistry, InMemoryApprovalStore
from .approval_asgi import BookRef, create_app
from .approval_asgi import mint_auth_token as mint_auth_token  # re-export

if TYPE_CHECKING:
    from .approval_sqlite import SqliteApprovalStore, SqliteCardRegistry


def _open_app_store(url: str | None, state_dir: Path | None, registry) -> object | None:
    """The app database, or None when SQLAlchemy is missing (the /v1/app writes then answer 503)."""
    try:
        from .webhud_store import open_app_store
    except ImportError:          # the webhud extra is not installed
        sys.stderr.write("[webhud] no app database: install the webhud extra for SQLAlchemy\n")
        return None
    return open_app_store(url, state_dir, getattr(registry, "db_path", None))


def run_webhud(
    store: InMemoryApprovalStore,
    registry: CardRegistry,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    writeup_dir: Path = DEFAULT_WRITEUP_DIR,
    auth_token: str | None = None,
    desk_page: Path | None = None,   # built desk panel served at /desk
    state_dir: Path | None = None,   # journals the panel reads equity and meters from
    session_id: str | None = None,   # the book this WebHUD reports on
    session_started_at: datetime | None = None,   # scopes the live strip's prompt counts
    account_currency: str = "USD",
    books: list[BookRef] | None = None,   # several books on one port
    journal: Any = None,                # Optional OrderJournal for metrics
    router: Any = None,                 # Optional Router for metrics
    metrics_token: str | None = None,   # read scope: /metrics, /v1/device, /v1/hud/page
    hud_page: Path | None = None,       # Port.os page served at /hud
    bridge_token: str | None = None,    # bridge scope: /v1/bridge/prompts (contracts/portos_bridge.v1.json)
    app_store=None,                     # WebAppStore for /v1/app/*; None opens one from app_db_url
    app_db_url: str | None = None,      # sqlite:///... or postgresql+psycopg://...; None -> beside state
    web_app_dir: Path | None = None,    # the built web app (webhud/dist)
) -> None:
    """Blocking uvicorn.run() — call from the main thread only."""
    import uvicorn
    app = create_app(store, registry,
                     writeup_dir=writeup_dir, auth_token=auth_token,
                     desk_page=desk_page, state_dir=state_dir, session_id=session_id,
                     session_started_at=session_started_at,
                     account_currency=account_currency, books=books, journal=journal, router=router,
                     metrics_token=metrics_token, hud_page=hud_page, bridge_token=bridge_token,
                     app_store=app_store if app_store is not None else _open_app_store(app_db_url, state_dir, registry),
                     web_app_dir=web_app_dir)
    sys.stderr.write(
        f"WebHUD listening on http://{host}:{port}"
        f"{' (auth required)' if auth_token else ' (OPEN — loopback only)'}\n"
    )
    uvicorn.run(app, host=host, port=port, log_level="warning",
                access_log=False)


def start_webhud_thread(
    store,                       # InMemoryApprovalStore | SqliteApprovalStore
    registry,                    # CardRegistry | SqliteCardRegistry
    host: str,
    port: int,
    writeup_dir: Path | None = None,
    auth_token: str | None = None,
    desk_page: Path | None = None,   # built desk panel served at /desk
    state_dir: Path | None = None,   # journals the panel reads equity and meters from
    session_id: str | None = None,   # the book this WebHUD is attached to
    session_started_at: datetime | None = None,   # scopes the live strip's prompt counts
    account_currency: str = "USD",
    books: list[BookRef] | None = None,
    journal: Any = None,                # Optional OrderJournal for metrics
    router: Any = None,                 # Optional Router for metrics
    metrics_token: str | None = None,   # read scope: /metrics, /v1/device, /v1/hud/page
    hud_page: Path | None = None,       # Port.os page served at /hud
    bridge_token: str | None = None,    # bridge scope: /v1/bridge/prompts (contracts/portos_bridge.v1.json)
    app_store=None,                     # WebAppStore for /v1/app/*; None opens one from app_db_url
    app_db_url: str | None = None,      # sqlite:///... or postgresql+psycopg://...; None -> beside state
    web_app_dir: Path | None = None,    # the built web app (webhud/dist)
) -> threading.Thread:
    """Daemon-thread wrapper. Runs uvicorn.Server on its own event loop so
    it doesn't compete with the main thread's signal handling.

    When journal and router are provided, metrics endpoints (/v1/stats,
    /v1/conviction-matrix) will use live data; otherwise they fall back
    to demo data or store-only calculations.
    """
    import uvicorn
    resolved = writeup_dir if writeup_dir is not None else DEFAULT_WRITEUP_DIR
    app = create_app(store, registry, writeup_dir=resolved, auth_token=auth_token,
                     desk_page=desk_page, state_dir=state_dir, session_id=session_id,
                     session_started_at=session_started_at,
                     account_currency=account_currency, books=books, journal=journal, router=router,
                     metrics_token=metrics_token, hud_page=hud_page, bridge_token=bridge_token,
                     app_store=app_store if app_store is not None else _open_app_store(app_db_url, state_dir, registry),
                     web_app_dir=web_app_dir)
    config = uvicorn.Config(app, host=host, port=port,
                            log_level="warning", access_log=False,
                            lifespan="off")
    server = uvicorn.Server(config)

    def _serve() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(server.serve())
        except Exception as e:  # pragma: no cover
            sys.stderr.write(f"[webhud] died: {e}\n")
        finally:
            loop.close()

    t = threading.Thread(target=_serve, name="webhud", daemon=True)
    t.start()
    return t


# Names from before 2026-12-10, when the approval shim was renamed WebHUD. Kept so callers written
# against them keep working.
run_shim = run_webhud
start_shim_thread = start_webhud_thread
