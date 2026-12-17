"""Standalone CLI entrypoint for the TradeCard WebHUD.

Installed as ``tradecard-shim`` when the package is installed with the
``[webhud]`` extras group (``pip install trading-live-claude[webhud]``).

Backs the systemd unit / Dockerfile under ``deploy/``; also the thing a
human runs by hand for a quick standalone WebHUD outside the paper
scripts. Not the same as ``scripts/webhud.py``, which stays around
as the source-tree convenience wrapper.

Every flag also reads a ``TRADECARD_*`` environment variable, and the two tokens read a file
(``--auth-token-file``, ``--metrics-token-file``). Prefer either over ``--auth-token``: a flag's value
is visible to anyone who can list processes. The image's entrypoint is this command with no flags.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from ..intel.vs_engine import DEFAULT_WRITEUP_DIR
from .approval import CardRegistry, InMemoryApprovalStore
from .approval_server import run_webhud


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or default

if TYPE_CHECKING:
    from .approval_sqlite import SqliteApprovalStore, SqliteCardRegistry


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="webhud",
        description="TradeCard WebHUD — REST wire between the trading "
                    "engine's ApprovalRouter and a physical Ed25519 card.",
    )
    ap.add_argument("--host", default=_env("TRADECARD_HOST", "127.0.0.1"),
                    help="Bind address. Default: loopback only. Use 0.0.0.0 "
                         "only behind a trusted tunnel (Tailscale / Cloudflare). [TRADECARD_HOST]")
    ap.add_argument("--port", type=int, default=_env("TRADECARD_PORT", "8787"), help="[TRADECARD_PORT]")
    ap.add_argument("--auth-token", default=_env("TRADECARD_AUTH_TOKEN"),
                    help="Require this bearer token on every non-/healthz "
                         "request. Omit for OPEN mode (loopback only). [TRADECARD_AUTH_TOKEN]")
    ap.add_argument("--auth-token-file", type=Path, default=_env("TRADECARD_AUTH_TOKEN_FILE"),
                    help="Read the auth token from this file instead. [TRADECARD_AUTH_TOKEN_FILE]")
    ap.add_argument("--metrics-token", default=_env("TRADECARD_METRICS_TOKEN"),
                    help="A second, read-only token: opens /metrics, /v1/device and /v1/hud/page and "
                         "nothing else. For Prometheus and a wall HUD. [TRADECARD_METRICS_TOKEN]")
    ap.add_argument("--metrics-token-file", type=Path, default=_env("TRADECARD_METRICS_TOKEN_FILE"),
                    help="Read the metrics token from this file instead. [TRADECARD_METRICS_TOKEN_FILE]")
    ap.add_argument("--bridge-token", default=_env("TRADECARD_BRIDGE_TOKEN"),
                    help="A third token for the Port.os device agent: opens /v1/bridge/prompts, the queue as "
                         "the card shows it, and nothing else. [TRADECARD_BRIDGE_TOKEN]")
    ap.add_argument("--bridge-token-file", type=Path, default=_env("TRADECARD_BRIDGE_TOKEN_FILE"),
                    help="Read the bridge token from this file instead. [TRADECARD_BRIDGE_TOKEN_FILE]")
    ap.add_argument("--db", type=Path, default=_env("TRADECARD_DB"),
                    help="Path to a SQLite database for persistent store + "
                         "registry. When omitted, the WebHUD runs with an "
                         "in-memory store that resets every restart. [TRADECARD_DB]")
    ap.add_argument("--writeup-dir", type=Path, default=_env("TRADECARD_WRITEUP_DIR"),
                    help=f"VS-engine writeup directory served by "
                         f"GET /v1/intel/{{ref}}. Default: {DEFAULT_WRITEUP_DIR} [TRADECARD_WRITEUP_DIR]")
    ap.add_argument("--state-dir", type=Path, default=_env("TRADECARD_STATE_DIR"),
                    help="The trading state directory the runners write: the desk routes read its "
                         "journals, /metrics reports its kill-switch sentinels and journal ages, and "
                         "/v1/device reports its disk. [TRADECARD_STATE_DIR]")
    ap.add_argument("--desk-page", type=Path, default=_env("TRADECARD_DESK_PAGE"),
                    help="Built desk panel served at /desk. [TRADECARD_DESK_PAGE]")
    ap.add_argument("--hud-page", type=Path, default=_env("TRADECARD_HUD_PAGE"),
                    help="Port.os page served at /hud. [TRADECARD_HUD_PAGE]")
    ap.add_argument("--app-db-url", default=_env("TRADECARD_APP_DB_URL"),
                    help="The web app's database (preferences, layouts, onboarding; never a trading "
                         "fact): sqlite:///path/webhud.db or postgresql+psycopg://user@host/db. "
                         "Default: webhud.db in --state-dir, else beside --db, else in memory. "
                         "[TRADECARD_APP_DB_URL]")
    ap.add_argument("--web-app", type=Path, default=_env("TRADECARD_WEB_APP"),
                    help="The built web app served at /, /app and the other contract routes. "
                         "Default: webhud/dist. [TRADECARD_WEB_APP]")
    return ap


def _token(ap: argparse.ArgumentParser, value: str | None, path: Path | None, what: str) -> str | None:
    if value and path:
        ap.error(f"give the {what} token or its file, not both")
    if path is None:
        return value
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        ap.error(f"cannot read the {what} token file {path}: {exc}")
    if not token:
        ap.error(f"the {what} token file {path} is empty")
    return token


def main(argv: list[str] | None = None) -> None:
    ap = _build_parser()
    args = ap.parse_args(argv)
    auth_token = _token(ap, args.auth_token, args.auth_token_file, "auth")
    metrics_token = _token(ap, args.metrics_token, args.metrics_token_file, "metrics")
    if metrics_token and not auth_token:
        sys.stderr.write("[webhud] metrics token ignored: with no auth token every route is open\n")
    if metrics_token and metrics_token == auth_token:
        ap.error("the metrics token must differ from the auth token, or it opens every route")
    bridge_token = _token(ap, args.bridge_token, args.bridge_token_file, "bridge")
    if bridge_token and not auth_token:
        sys.stderr.write("[webhud] bridge token ignored: with no auth token every route is open\n")
    if bridge_token and bridge_token == auth_token:
        ap.error("the bridge token must differ from the auth token, or it opens every route")
    if bridge_token and bridge_token == metrics_token:
        ap.error("the bridge token must differ from the metrics token, or each opens the other's routes")

    registry: CardRegistry | SqliteCardRegistry
    store: InMemoryApprovalStore | SqliteApprovalStore
    if args.db is not None:
        # Local import so the module stays importable without SQLite deps
        # in contexts that only care about the in-memory path.
        from .approval_sqlite import SqliteApprovalStore, SqliteCardRegistry
        registry = SqliteCardRegistry(args.db)
        store = SqliteApprovalStore(registry, args.db)
    else:
        registry = CardRegistry()
        store = InMemoryApprovalStore(registry)

    run_webhud(
        store, registry,
        host=args.host, port=args.port,
        writeup_dir=args.writeup_dir or DEFAULT_WRITEUP_DIR,
        auth_token=auth_token,
        metrics_token=metrics_token,
        bridge_token=bridge_token,
        desk_page=args.desk_page,
        hud_page=args.hud_page,
        state_dir=args.state_dir,
        app_db_url=args.app_db_url,
        web_app_dir=args.web_app,
    )


if __name__ == "__main__":
    main()
