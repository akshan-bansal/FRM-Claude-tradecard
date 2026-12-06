"""Process Control, Remote Mgmt and App Store logic."""
from __future__ import annotations

import math
import re

from portos_agent import contract


def process_command(state: str, command: str, role: str, guard_open: bool) -> dict:
    """Returns exactly {"allowed", "state", "reason"}."""
    if command == "estop":
        return {"allowed": True, "state": "estop", "reason": None}
    rule = contract.TRANSITIONS.get((state, command))
    if rule is None:
        return {"allowed": False, "state": state, "reason": "invalid_transition"}
    nxt, min_role, guarded = rule
    if contract.ROLE_RANK.get(role, -1) < contract.ROLE_RANK[min_role]:
        return {"allowed": False, "state": state, "reason": "forbidden"}
    if guarded and guard_open:
        return {"allowed": False, "state": state, "reason": "guard_open"}
    return {"allowed": True, "state": nxt, "reason": None}


def select_link(current: str, gbe_up: bool, gbe_loss: float, gbe_stable_s: float, wifi_up: bool,
                wifi_loss: float, wifi_rssi: float, *, gbe_max_loss: float = 0.05,
                wifi_max_loss: float = contract.WIFI_MAX_LOSS, wifi_min_rssi: float = -75,
                stable_after_s: float = 30) -> dict:
    gbe_ok = gbe_up and gbe_loss < gbe_max_loss
    wifi_ok = wifi_up and wifi_loss < wifi_max_loss and wifi_rssi > wifi_min_rssi
    if gbe_ok and (current == "gbe" or gbe_stable_s >= stable_after_s):
        return {"link": "gbe"}
    if wifi_ok:
        return {"link": "wifi"}
    return {"link": "gbe" if gbe_ok else "offline"}


def _version(v: str) -> tuple[int, ...]:
    if not isinstance(v, str) or not contract.SEMVER.match(v):
        raise ValueError(f"not a version: {v!r}")
    return tuple(int(p) for p in v.split("."))


def appstore_op(op: str, app: str, installed: str | None, target: str | None, size_mb: float, free_mb: float,
                signature_ok: bool, network_ok: bool) -> dict:
    if op == "rollback":
        if installed is None or target is None:
            return {"result": "nothing_to_rollback"}
        return {"result": "success" if signature_ok else "signature_invalid"}
    if op not in ("install", "update"):
        return {"result": "unknown_op"}
    try:
        if installed is not None and _version(target) < _version(installed):
            return {"result": "downgrade_blocked"}
        _version(target)
    except ValueError:
        return {"result": "invalid_version"}
    if not network_ok:
        return {"result": "download_failed"}
    if free_mb < size_mb:
        return {"result": "insufficient_storage"}
    if not signature_ok:
        return {"result": "signature_invalid"}
    return {"result": "success"}


def validate_config(key: str, value, schema: dict = contract.CONFIG_SCHEMA) -> dict:
    spec = schema.get(key)
    if spec is None:
        return {"code": "unknown_key"}
    kind = spec[0]
    if kind == "enum":
        if not isinstance(value, str):
            return {"code": "wrong_type"}
        return {"code": "ok" if value in spec[1] else "out_of_range"}
    if isinstance(value, bool):
        return {"code": "wrong_type"}
    if kind == "int" and not isinstance(value, int):
        return {"code": "wrong_type"}
    if kind == "float" and not (isinstance(value, (int, float)) and math.isfinite(value)):
        return {"code": "wrong_type"}
    return {"code": "ok" if spec[1] <= value <= spec[2] else "out_of_range"}


# Remote diagnostics: read-only commands with bounded arguments. Everything else is refused.
_METACHARS = set(";&|$`<>\\\n\r(){}*?!'\"")
SERVICE = re.compile(r"^genmachine-[a-z]+$")
_HOST = re.compile(r"^(?:\d{1,3}(?:\.\d{1,3}){3}|[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?)$")
_EXACT = {("df", "-h"), ("free", "-m"), ("uptime",), ("ip", "addr"), ("ip", "route"), ("sensors",)}


def _count(text: str, lo: int, hi: int) -> bool:
    return text.isdigit() and lo <= int(text) <= hi


def sanitize_command(command: str) -> dict:
    if not isinstance(command, str) or any(ch in _METACHARS for ch in command):
        return {"allowed": False, "reason": "metacharacter"}
    argv = tuple(command.split())
    if not argv:
        return {"allowed": False, "reason": "empty"}
    ok = (
        argv in _EXACT
        or (len(argv) == 4 and argv[:2] == ("ping", "-c") and _count(argv[2], 1, 10) and _HOST.match(argv[3]))
        or (len(argv) == 3 and argv[:2] == ("systemctl", "status") and SERVICE.match(argv[2]))
        or (len(argv) in (5, 6) and argv[0] == "journalctl" and argv[1] == "-u" and SERVICE.match(argv[2])
            and argv[3] == "-n" and _count(argv[4], 1, 1000) and argv[5:] in ((), ("--no-pager",)))
    )
    return {"allowed": True, "reason": None} if ok else {"allowed": False, "reason": "not_allowlisted"}
