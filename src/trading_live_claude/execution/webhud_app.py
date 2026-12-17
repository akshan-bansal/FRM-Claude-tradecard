"""The WebHUD web app: its routes under ``/v1/app`` and the built pages it serves.

``contracts/webhud_routes.v1.json`` lists every page of the app, the token scope it needs and the
WebHUD routes it reads. The web app (``webhud/``) builds its router from that file, and this module
serves the built ``index.html`` for exactly those paths, so the page list and the server cannot drift.

The pages are static and public: like ``/desk``, the bundle carries no journal data and never a token.
Every figure comes from a ``/v1`` route behind the same bearer token the desk uses, held in the tab's
``sessionStorage`` (``tc.webhud.token``), so unlocking the app also unlocks ``/desk`` and ``/hud``.

What this module adds is read-only about trading. ``/v1/app/status`` and ``/v1/app/ledger`` read
sentinels, journals and the ledger; nothing here writes under ``state/`` except the app database,
which holds the person's preferences, saved layouts and onboarding progress and no trading fact
(``webhud_store.py``). It never clears a kill switch, never answers a prompt and never places an order.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from ..risk.equity_watch import EquityWatch
from ..risk.kill_switch import KillSwitch
from .webhud_store import StoreError, WebAppStore

_ROOT = Path(os.environ.get("TRADECARD_ASSET_ROOT") or Path(__file__).resolve().parents[3])
ROUTES_CONTRACT = _ROOT / "contracts" / "webhud_routes.v1.json"
DEFAULT_WEB_APP_DIR = _ROOT / "webhud" / "dist"

# Ledger events the alert and replay pages filter on. Anything else is still listed by /v1/app/ledger.
ALERT_EVENTS = frozenset({"RISK_REJECTED", "RISK_TRIMMED", "KILL_SWITCH_TRIPPED", "KILL_SWITCH_CLEARED",
                          "BROKER_REJECTED", "BROKER_ERROR", "CANCEL_FAILED", "RECON_BREAK", "EXPIRED"})
LEDGER_FIELDS = ("seq", "ts", "stream", "event", "mode", "session_id", "intent_id", "broker_order_id",
                 "strategy_id", "risk_check_version")

# Content-Security-Policy for the app's pages: its own scripts only, styles and fonts from Google Fonts.
APP_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
           "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
           "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'")


def load_contract(path: Path = ROUTES_CONTRACT) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def app_paths(contract: dict[str, Any] | None = None) -> frozenset[str]:
    """Every path the app's router knows: the set this WebHUD answers with ``index.html``."""
    c = contract if contract is not None else load_contract()
    return frozenset(r["path"] for r in c["routes"])


def space_paths(contract: dict[str, Any] | None = None) -> frozenset[str]:
    """The pages that draw in the space (dark) theme: the app itself and the token-gated console and
    admin pages. Every other page, the public site and sign-in and onboarding, draws in the day theme."""
    c = contract if contract is not None else load_contract()
    return frozenset(r["path"] for r in c["routes"]
                     if r["section"] == "app" or (r["section"] == "access" and r["scope"] != "public"))


def _age(path: Path, now: float) -> float | None:
    try:
        return round(max(now - path.stat().st_mtime, 0.0), 1)
    except OSError:
        return None


def _settings_view() -> dict[str, Any]:
    """The non-secret knobs a person needs to see. Never a key, a token or anything from .env's secrets."""
    try:
        from ..config.settings import get_settings
        s = get_settings()
    except Exception as exc:          # a broken trading.yaml is reported, not hidden
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "execution_mode": str(getattr(s, "execution_mode", "")),
        "account_currency": str(getattr(s, "account_currency", "")),
        "require_card": bool(getattr(s, "require_card", False)),
        "autonomous_enabled": bool(getattr(s, "autonomous_enabled", False)),
        "autonomous_account": str(getattr(s, "autonomous_account", "")),
        "autonomous_venue": str(getattr(s, "autonomous_venue", "")),
    }


def mount_web_app(
    app: FastAPI,
    *,
    store: Any,
    registry: Any,
    state_dir: Path | None,
    session_id: str | None,
    books: Callable[[], list[Any]],
    app_store: WebAppStore | None,
    web_app_dir: Path | None,
    auth_token: str | None,
    metrics_token: str | None,
    spec_version: str,
    desk_page: Callable[[], Path | None],
    hud_page: Path,
    auth: Any,
    read_auth: Any,
) -> None:
    contract = load_contract()
    paths = app_paths(contract)
    dist = web_app_dir if web_app_dir is not None else DEFAULT_WEB_APP_DIR
    state = Path(state_dir) if state_dir is not None else None

    def _need_store() -> WebAppStore:
        if app_store is None:
            raise HTTPException(503, "This WebHUD runs without an app database, so it cannot keep preferences, "
                                     "layouts or onboarding progress. Start it with a state directory or "
                                     "--app-db-url.")
        return app_store

    def _refused(exc: StoreError) -> HTTPException:
        return HTTPException(422, str(exc))

    # -------------------------------------------------------------------------------------- #
    # who is asking                                                                          #
    # -------------------------------------------------------------------------------------- #

    @app.get("/v1/app/whoami", tags=["app"])
    def whoami(request: Request) -> JSONResponse:
        """Which scope the presented token opens: full, read (the metrics token), open (this WebHUD runs
        without a token) or none. Public, like /desk's shell: it says whether a token is needed and
        whether the one presented works, nothing about the book."""
        import hmac
        scope = "open"
        if auth_token is not None:
            header = request.headers.get("authorization") or ""
            presented = header[len("Bearer "):].strip() if header.startswith("Bearer ") else ""
            if presented and hmac.compare_digest(presented, auth_token):
                scope = "full"
            elif presented and metrics_token is not None and hmac.compare_digest(presented, metrics_token):
                scope = "read"
            else:
                scope = "none"
        from .webhud_metrics import _version
        return JSONResponse({"scope": scope, "spec_version": spec_version, "version": _version(),
                             "contract": contract["version"], "product": "WebHUD"},
                            headers={"Cache-Control": "no-store"})

    # -------------------------------------------------------------------------------------- #
    # host status: derived on every request, never stored                                    #
    # -------------------------------------------------------------------------------------- #

    def _status() -> dict[str, Any]:
        now = time.time()
        checks: list[dict[str, Any]] = []

        def check(cid: str, label: str, ok: bool | None, detail: str, fix: str = "") -> None:
            checks.append({"id": cid, "label": label, "ok": ok, "detail": detail, "fix": fix})

        kill: dict[str, bool | None] = {"money": None, "paper": None}
        if state is not None and state.is_dir():
            kill = {"money": (state / KillSwitch.SENTINEL_NAME).exists(),
                    "paper": (state / KillSwitch.PAPER_SENTINEL_NAME).exists()}
        settings = _settings_view()
        mode = settings.get("execution_mode", "")
        check("state", "State directory", state is not None and state.is_dir(),
              str(state) if state is not None else "not given",
              "" if state is not None else "Start the WebHUD with --state-dir state (or STATE_DIR) so pages can read journals.")
        check("mode", "Execution mode", None if "error" in settings else mode != "live",
              mode or settings.get("error", "unknown"),
              "Live mode is a runtime decision for the human only; the app never sets it." if mode == "live" else "")
        check("kill_money", "Kill switch (money)", None if kill["money"] is None else not kill["money"],
              "not readable" if kill["money"] is None else ("tripped: state/HALTED exists" if kill["money"] else "clear"),
              "Only a human clears it, on the host: trading clear-kill." if kill["money"] else "")
        check("kill_paper", "Kill switch (paper)", None if kill["paper"] is None else not kill["paper"],
              "not readable" if kill["paper"] is None else ("tripped: state/HALTED_PAPER exists" if kill["paper"] else "clear"),
              "A paper drawdown stops paper. Only a human clears it, on the host." if kill["paper"] else "")
        try:
            cards: int | None = len(registry.card_ids())
        except Exception:
            cards = None
        check("card", "Card paired", None if cards is None else cards > 0,
              "unknown" if cards is None else f"{cards} card(s) registered",
              "" if cards else "Pair the TradeCard, or run scripts/approval_card_sim.py --webhud <this URL> --auth-token <token>.")
        book_list = books()
        check("books", "Books", len(book_list) > 0 if state is not None else None,
              f"{len(book_list)} book(s)" + (f", session {session_id}" if session_id else ""),
              "" if book_list else "Run a paper session (python scripts/paper_kraken.py or paper_ib.py) so a journal exists.")
        dp = desk_page()
        check("desk", "Desk panel built", dp is not None, str(dp) if dp is not None else "not built",
              "" if dp is not None else "python scripts/build_desk_dash.py")
        check("hud", "Port.os HUD page", hud_page.exists(), hud_page.name)
        try:
            from .desk_feed import catalog_rows
            n_meters = len(catalog_rows()[1])
        except Exception:
            n_meters = 0
        check("catalogue", "Meter catalogue", n_meters > 0, f"{n_meters} meters",
              "" if n_meters else "Set TRADECARD_ASSET_ROOT to the folder holding OS-InvestmentIntelligenceDashboard/.")
        check("app_db", "App database", app_store is not None,
              (app_store.status()["backend"] + " · " + app_store.status()["where"]) if app_store is not None else "none",
              "" if app_store is not None else "Give the WebHUD a state directory or --app-db-url.")
        check("web_app", "Web app built", (dist / "index.html").exists(), str(dist),
              "" if (dist / "index.html").exists() else "cd webhud && npm ci && npm run build")
        journals: list[dict[str, Any]] = []
        if state is not None:
            for name in ("paper_equity.csv", EquityWatch.FILENAME, "approval.db"):
                journals.append({"name": name, "age_s": _age(state / name, now)})
            ledger = state / "ledger"
            newest = max((p.stat().st_mtime for p in ledger.glob("*.jsonl")), default=None) if ledger.is_dir() else None
            journals.append({"name": "ledger", "age_s": None if newest is None else round(max(now - newest, 0.0), 1)})
        try:
            pending = len(store.pending()) if hasattr(store, "pending") else None
        except Exception:
            pending = None
        return {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "checks": checks,
                "kill": kill, "settings": settings, "journals": journals, "cards": cards,
                "pending": pending, "session_id": session_id,
                "tokens": {"full": auth_token is not None, "read": metrics_token is not None},
                "app_db": app_store.status() if app_store is not None else None}

    @app.get("/v1/app/status", dependencies=[auth], tags=["app"])
    def status_route() -> JSONResponse:
        """Host checks for onboarding, the console and the desk's status tab. Derived, never stored."""
        return JSONResponse(_status(), headers={"Cache-Control": "no-store"})

    # -------------------------------------------------------------------------------------- #
    # ledger: newest rows across streams, and each stream's chain                            #
    # -------------------------------------------------------------------------------------- #

    @app.get("/v1/app/ledger", dependencies=[auth], tags=["app"])
    def ledger_route(limit: int = 100, event: str | None = None, stream: str | None = None,
                     alerts: bool = False) -> JSONResponse:
        from ..audit.ledger import read_stream, verify_chain
        limit = max(1, min(limit, 500))
        ledger = state / "ledger" if state is not None else None
        if ledger is None or not ledger.is_dir():
            return JSONResponse({"rows": [], "streams": [], "note": "No ledger directory under this WebHUD's "
                                 "state directory yet: no session has written one."})
        wanted = set(event.split(",")) if event else None
        by_stream: dict[str, list[Path]] = {}
        for p in sorted(ledger.glob("*.jsonl")):
            parts = p.name.split(".")
            if len(parts) >= 3:
                by_stream.setdefault(parts[1], []).append(p)
        rows: list[dict[str, Any]] = []
        streams: list[dict[str, Any]] = []
        for name, files in sorted(by_stream.items()):
            all_rows: list[dict[str, Any]] = []
            for f in files:
                all_rows.extend(read_stream(f))
            ok, why = verify_chain(all_rows) if all_rows else (True, "empty")
            streams.append({"stream": name, "rows": len(all_rows), "files": len(files), "chain_ok": ok,
                            "detail": why, "last_ts": all_rows[-1].get("ts") if all_rows else None})
            if stream and name != stream:
                continue
            for r in all_rows:
                if wanted is not None and r.get("event") not in wanted:
                    continue
                if alerts and r.get("event") not in ALERT_EVENTS:
                    continue
                out = {k: r.get(k) for k in LEDGER_FIELDS}
                payload = r.get("payload") or {}
                out["payload"] = {k: v for k, v in payload.items()
                                  if isinstance(v, (str, int, float, bool)) or v is None}
                rows.append(out)
        rows.sort(key=lambda r: str(r.get("ts") or ""), reverse=True)
        return JSONResponse({"rows": rows[:limit], "total": len(rows), "streams": streams},
                            headers={"Cache-Control": "no-store"})

    # -------------------------------------------------------------------------------------- #
    # the AI analyst paper desk: read-only                                                   #
    # -------------------------------------------------------------------------------------- #
    # Research theses analysts filed (intel/analyst_desk.py), derived from the ledger's `thesis` stream on
    # every read. Nothing here files, updates, places or approves anything: filing is `trading analyst`
    # on the host, and an order still needs the Router, the gates and a signature on the card.

    def _analyst_view() -> dict[str, Any]:
        from ..intel.analyst_desk import build_view, desk_rows, stream_ok
        ledger = state / "ledger" if state is not None else None
        if ledger is None:
            return {**build_view([]), "chain": {"ok": True, "detail": "no state directory"},
                    "note": "This WebHUD has no state directory, so no analyst has a ledger to file to."}
        verdicts: dict[str, str] = {}
        try:
            for e in store.passbook(limit=500):
                d = e.to_dict()
                verdicts[str(d.get("intent_id"))] = str(d.get("verdict"))
        except Exception:                      # a store that cannot be read leaves the links without a verdict
            verdicts = {}
        view = build_view(desk_rows(ledger), links=verdicts)
        ok, why = stream_ok(ledger)
        view["chain"] = {"ok": ok, "detail": why}
        if not view["theses"]:
            view["note"] = ("No analyst has filed a thesis on this host. Nothing is shown in its place: "
                            "an analyst files with `trading analyst file`.")
        return view

    @app.get("/v1/analysts", dependencies=[auth], tags=["app"])
    def analysts_route() -> JSONResponse:
        return JSONResponse(_analyst_view(), headers={"Cache-Control": "no-store"})

    @app.get("/v1/analysts/catalysts", dependencies=[auth], tags=["app"])
    def analyst_catalysts_route() -> JSONResponse:
        v = _analyst_view()
        return JSONResponse({"version": v["version"], "as_of": v["as_of"], "framing": v["framing"],
                             "catalysts": v["catalysts"], "chain": v["chain"], "note": v.get("note")},
                            headers={"Cache-Control": "no-store"})

    # -------------------------------------------------------------------------------------- #
    # the app database: prefs, layouts, onboarding                                           #
    # -------------------------------------------------------------------------------------- #

    @app.get("/v1/app/prefs", dependencies=[auth], tags=["app"])
    def get_prefs() -> dict[str, Any]:
        return _need_store().prefs()

    @app.put("/v1/app/prefs", dependencies=[auth], tags=["app"])
    def put_prefs(changes: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
        try:
            return _need_store().set_prefs(changes)
        except StoreError as exc:
            raise _refused(exc) from exc

    @app.get("/v1/app/layouts", dependencies=[auth], tags=["app"])
    def get_layouts() -> dict[str, Any]:
        return {"layouts": _need_store().layouts()}

    @app.put("/v1/app/layouts/{layout_id}", dependencies=[auth], tags=["app"])
    def put_layout(layout_id: str, body: Annotated[dict[str, Any], Body()]) -> dict[str, Any]:
        try:
            return _need_store().save_layout(layout_id, body.get("name"), body.get("panels"))
        except StoreError as exc:
            raise _refused(exc) from exc

    @app.delete("/v1/app/layouts/{layout_id}", dependencies=[auth], tags=["app"])
    def delete_layout(layout_id: str) -> dict[str, Any]:
        if not _need_store().delete_layout(layout_id):
            raise HTTPException(404, f"No layout called {layout_id}.")
        return {"deleted": layout_id}

    @app.get("/v1/app/onboarding", dependencies=[auth], tags=["app"])
    def get_onboarding() -> dict[str, Any]:
        return {"steps": _need_store().onboarding(), "status": _status()}

    @app.put("/v1/app/onboarding/{step}", dependencies=[auth], tags=["app"])
    def put_onboarding(
        step: str, body: Annotated[dict[str, Any] | None, Body()] = None
    ) -> dict[str, Any]:
        # No body marks the step done; {"done": false} reopens it.
        try:
            return {"steps": _need_store().mark_step(step, bool((body or {}).get("done", True)))}
        except StoreError as exc:
            raise _refused(exc) from exc

    # -------------------------------------------------------------------------------------- #
    # the built app: index.html for every contract path, hashed assets beside it             #
    # -------------------------------------------------------------------------------------- #

    space = space_paths(contract)

    def _index(request: Request) -> Response:
        page = dist / "index.html"
        if not page.exists():
            return Response(
                "<!doctype html><meta charset=utf-8><title>WebHUD</title>"
                "<body style='font:16px system-ui;background:#111318;color:#F9FAFB;padding:32px'>"
                "<h1 style='font-size:24px'>The web app has not been built on this host</h1>"
                "<p>Build it, then reload: <code>cd webhud &amp;&amp; npm ci &amp;&amp; npm run build</code></p>"
                "<p>The desk panel is at <a style='color:#22D3EE' href='/desk'>/desk</a> meanwhile.</p>",
                status_code=404, media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-store", "Content-Security-Policy": APP_CSP})
        # The theme is stamped here, not by a script (the CSP allows none inline): a public page opens in
        # the day theme and the app in the space theme, with no flash of the other one. The app then
        # keeps it (lib/theme.ts), and a person's own choice for the app is applied from the saved prefs.
        theme = "dark" if request.url.path in space else "light"
        html = page.read_text(encoding="utf-8").replace("<html lang=\"en\">", f"<html lang=\"en\" data-theme=\"{theme}\">", 1)
        return Response(html, media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-cache", "Content-Security-Policy": APP_CSP,
                                 "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})

    for p in sorted(paths):
        app.add_api_route(p, _index, methods=["GET"], include_in_schema=False)

    @app.get("/assets/{name:path}", include_in_schema=False)
    def asset(name: str) -> Response:
        base = (dist / "assets").resolve()
        target = (base / name).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(target, headers={"Cache-Control": "public, max-age=31536000, immutable",
                                             "X-Content-Type-Options": "nosniff"})
