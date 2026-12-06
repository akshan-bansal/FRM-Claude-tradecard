"""Host access: metrics, network links, logs, read-only diagnostics, and the gated actuator."""
from __future__ import annotations

import glob
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

log = logging.getLogger("portos_agent")


# ── metrics (Linux /proc and /sys; other hosts report null) ──────────────────

def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _cpu_times() -> tuple[int, int] | None:
    text = _read("/proc/stat")
    if not text:
        return None
    fields = [int(x) for x in text.splitlines()[0].split()[1:]]
    return fields[3] + (fields[4] if len(fields) > 4 else 0), sum(fields)


def cpu_percent(interval: float = 0.2) -> float | None:
    first = _cpu_times()
    if first is None:
        return None
    time.sleep(interval)
    second = _cpu_times()
    idle, total = second[0] - first[0], second[1] - first[1]
    return round(100.0 * (1 - idle / total), 1) if total > 0 else None


def memory() -> dict | None:
    text = _read("/proc/meminfo")
    if not text:
        return None
    info = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if rest.split():
            info[key] = int(rest.split()[0])
    total, avail = info.get("MemTotal"), info.get("MemAvailable")
    if not total or avail is None:
        return None
    return {"total_mb": total // 1024, "used_mb": (total - avail) // 1024}


def temperature_c() -> float | None:
    temps = []
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        raw = _read(path)
        if raw and raw.lstrip("-").isdigit():
            temps.append(int(raw) / 1000)
    return round(max(temps), 1) if temps else None


def disk(path: str) -> dict | None:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None
    return {"total_mb": usage.total // 2**20, "free_mb": usage.free // 2**20}


def free_mb(path) -> int:
    info = disk(str(path))
    return info["free_mb"] if info else 0


def metrics(state_dir: Path) -> dict:
    uptime = _read("/proc/uptime")
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return {
        "hostname": socket.gethostname(),
        "cpu_pct": cpu_percent(),
        "memory": memory(),
        "temperature_c": temperature_c(),
        "disk": disk(str(state_dir)),
        "uptime_s": round(float(uptime.split()[0])) if uptime else None,
        "load": [round(x, 2) for x in load] if load else None,
    }


def links() -> list[dict]:
    out = []
    for iface in sorted(glob.glob("/sys/class/net/*")):
        name = os.path.basename(iface)
        if name != "lo":
            out.append({"name": name, "state": _read(f"{iface}/operstate"),
                        "wireless": os.path.isdir(f"{iface}/wireless")})
    return out


# ── read-only tools ──────────────────────────────────────────────────────────

def journal(unit: str, lines: int) -> list[str] | None:
    """Recent journal lines for a unit, or None when journalctl is not available."""
    if shutil.which("journalctl") is None:
        return None
    proc = subprocess.run(["journalctl", "-u", unit, "-n", str(lines), "--no-pager", "-o", "short-iso"],
                          capture_output=True, text=True, timeout=10)
    return proc.stdout.splitlines()


def run_diagnostic(argv: list[str], timeout: float = 15) -> dict | None:
    """Run an allowlisted read-only command. None when the program is not installed here."""
    if shutil.which(argv[0]) is None:
        return None
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"returncode": None, "stdout": "", "stderr": f"timed out after {timeout:g} s"}
    return {"returncode": proc.returncode, "stdout": proc.stdout[-65536:], "stderr": proc.stderr[-4096:]}


# ── actuator ─────────────────────────────────────────────────────────────────

class NotConfigured(Exception):
    """A state-changing route needs an external command that commands.json does not define."""


DEFAULT_COMMANDS: dict[str, list[str] | None] = {
    "reboot": ["systemctl", "reboot"],
    "ota": None,            # e.g. ["/opt/portos/bin/apply-ota", "{version}"]
    "app_install": None,    # e.g. ["/opt/portos/bin/install-app", "{app}", "{version}"]
    "app_remove": None,     # e.g. ["/opt/portos/bin/remove-app", "{app}"]
    "process": None,        # e.g. ["/opt/portos/bin/plc-command", "{command}"]
    "voice_test": None,     # e.g. ["/opt/portos/bin/say", "--voice", "{voice}"] (text on stdin)
}


class Actuator:
    """Runs the external commands behind state-changing routes.

    Off (the default) it records what it would run and runs nothing, so the agent can be developed
    and tested on any machine. On (--actuate) it runs the argv configured for each action; an
    action with no command configured raises NotConfigured, which the API answers with 501.
    The dry-run header never reaches this class: those requests stop before any action.
    """

    def __init__(self, enabled: bool = False, commands: dict | None = None):
        self.enabled = enabled
        self.commands = {**DEFAULT_COMMANDS, **(commands or {})}
        self.history: list[dict] = []
        self._lock = threading.Lock()

    def run(self, action: str, stdin: str | None = None, delay_s: float = 0.0, **fields) -> dict:
        template = self.commands.get(action)
        argv = [str(part).format(**fields) for part in template] if template else None
        if not self.enabled:
            self._record(action, argv, "simulated")
            log.info("simulated %s: %s", action, argv or "(no command configured)")
            return {"mode": "simulated", "would_run": argv}
        if not argv:
            raise NotConfigured(action)
        if delay_s > 0:
            threading.Timer(delay_s, self._execute, args=(action, argv, stdin)).start()
            self._record(action, argv, "scheduled")
            return {"mode": "scheduled", "argv": argv, "delay_s": delay_s}
        return {"mode": "executed", "argv": argv, **self._execute(action, argv, stdin)}

    def _execute(self, action: str, argv: list[str], stdin: str | None) -> dict:
        try:
            proc = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=600)
            result = {"returncode": proc.returncode, "stderr": proc.stderr[-2000:]}
        except (OSError, subprocess.TimeoutExpired) as err:
            result = {"returncode": None, "stderr": str(err)}
        self._record(action, argv, "executed", result["returncode"])
        log.warning("executed %s: %s -> %s", action, argv, result["returncode"])
        return result

    def _record(self, action: str, argv, mode: str, returncode=None) -> None:
        with self._lock:
            self.history.append({"t": time.time(), "action": action, "argv": argv, "mode": mode,
                                 "returncode": returncode})
            del self.history[:-200]
