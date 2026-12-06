"""Control logic: API routing and auth, process state machine, failover, app store, config, command filter."""
from __future__ import annotations

import math
import re

from genmachine import spec
from genmachine.tokens import verify_token


# ── Management API ───────────────────────────────────────────────────────────

def route_request(method: str, path: str, token: str | None, now: float | None = None) -> dict:
    """Order of checks: unknown path 404, wrong method 405, bad token 401, low scope 403."""
    routes = spec.API_ROUTES.get(path)
    if routes is None:
        return {"status": 404}
    if method not in routes:
        return {"status": 405}
    claims = verify_token(token, now)
    if claims is None:
        return {"status": 401}
    status, scope = routes[method]
    if spec.SCOPE_RANK[claims["scope"]] < spec.SCOPE_RANK[scope]:
        return {"status": 403}
    return {"status": status}


# ── Process state machine ────────────────────────────────────────────────────

def process_command(state: str, command: str, role: str, guard_open: bool) -> dict:
    def deny(reason: str) -> dict:
        return {"allowed": False, "state": state, "reason": reason}

    if command == "estop":  # always available, to everyone, from anywhere
        return {"allowed": True, "state": "estop", "reason": None}
    if (state, command) not in spec.TRANSITIONS:
        return deny("invalid_transition")
    nxt, min_role, guarded = spec.TRANSITIONS[(state, command)]
    if spec.ROLE_RANK.get(role, -1) < spec.ROLE_RANK[min_role]:
        return deny("forbidden")
    if guarded and guard_open:
        return deny("guard_open")
    return {"allowed": True, "state": nxt, "reason": None}


# ── Network failover ─────────────────────────────────────────────────────────

def select_link(current: str, gbe_up: bool, gbe_loss: float, gbe_stable_s: float,
                wifi_up: bool, wifi_loss: float, wifi_rssi: float) -> dict:
    f = spec.FAILOVER
    gbe_healthy = gbe_up and gbe_loss < f["gbe_max_loss"]
    wifi_healthy = wifi_up and wifi_loss < f["wifi_max_loss"] and wifi_rssi > f["wifi_min_rssi_dbm"]
    # Stay on GbE while healthy; only move back to it once it has been stable a while.
    if gbe_healthy and (current == "gbe" or gbe_stable_s >= f["gbe_stable_s"]):
        return {"link": "gbe"}
    if wifi_healthy:
        return {"link": "wifi"}
    if gbe_healthy:  # not yet stable, but better than buffering offline
        return {"link": "gbe"}
    return {"link": "offline"}


# ── App store ────────────────────────────────────────────────────────────────

def _version(v: str) -> tuple[int, ...]:
    return tuple(int(part) for part in v.split("."))


def appstore_op(op: str, app: str, installed: str | None, target: str | None, size_mb: int, free_mb: int,
                signature_ok: bool, network_ok: bool) -> dict:
    if op == "rollback":
        if installed is None or target is None:
            return {"result": "nothing_to_rollback"}
        return {"result": "success" if signature_ok else "signature_invalid"}
    if installed is not None and _version(target) < _version(installed):
        return {"result": "downgrade_blocked"}
    if not network_ok:
        return {"result": "download_failed"}
    if free_mb < size_mb:
        return {"result": "insufficient_storage"}
    if not signature_ok:
        return {"result": "signature_invalid"}
    return {"result": "success"}


# ── Configuration ────────────────────────────────────────────────────────────

def validate_config(key: str, value) -> dict:
    schema = spec.CONFIG_SCHEMA.get(key)
    if schema is None:
        return {"code": "unknown_key"}
    kind = schema[0]
    if kind == "enum":
        if not isinstance(value, str):
            return {"code": "wrong_type"}
        return {"code": "ok" if value in schema[1] else "out_of_range"}
    if isinstance(value, bool):
        return {"code": "wrong_type"}
    if kind == "int" and not isinstance(value, int):
        return {"code": "wrong_type"}
    if kind == "float" and not (isinstance(value, (int, float)) and math.isfinite(value)):
        return {"code": "wrong_type"}
    lo, hi = schema[1], schema[2]
    return {"code": "ok" if lo <= value <= hi else "out_of_range"}


# ── Remote diagnostics command filter ────────────────────────────────────────

_METACHARS = set(";&|$`<>\\\n\r(){}*?!'\"")
_SERVICE = re.compile(r"^genmachine-[a-z]+$")
_HOST = re.compile(r"^(?:\d{1,3}(?:\.\d{1,3}){3}|[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?)$")
_EXACT = {("df", "-h"), ("free", "-m"), ("uptime",), ("ip", "addr"), ("ip", "route"), ("sensors",)}


def _int_in(text: str, lo: int, hi: int) -> bool:
    return text.isdigit() and lo <= int(text) <= hi


def sanitize_command(command: str) -> dict:
    """Allow only read-only diagnostics, with bounded arguments. Everything else is refused."""
    if any(ch in _METACHARS for ch in command):
        return {"allowed": False, "reason": "metacharacter"}
    argv = tuple(command.split())
    if not argv:
        return {"allowed": False, "reason": "empty"}
    if argv in _EXACT:
        return {"allowed": True, "reason": None}
    if len(argv) == 4 and argv[:2] == ("ping", "-c") and _int_in(argv[2], 1, 10) and _HOST.match(argv[3]):
        return {"allowed": True, "reason": None}
    if len(argv) == 3 and argv[:2] == ("systemctl", "status") and _SERVICE.match(argv[2]):
        return {"allowed": True, "reason": None}
    if (len(argv) in (5, 6) and argv[0] == "journalctl" and argv[1] == "-u" and _SERVICE.match(argv[2])
            and argv[3] == "-n" and _int_in(argv[4], 1, 1000) and argv[5:] in ((), ("--no-pager",))):
        return {"allowed": True, "reason": None}
    return {"allowed": False, "reason": "not_allowlisted"}
