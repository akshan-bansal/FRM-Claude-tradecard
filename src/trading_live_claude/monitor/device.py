"""Host readings for the Port.os device card, served by the WebHUD at ``GET /v1/device``.

Linux reads ``/proc`` and ``/sys``; Windows asks the system through ``ctypes`` (CPU time, memory, uptime);
nothing is installed, nothing is shelled out to. Each reading is the device's own or ``None``: a missing
sensor is reported missing, never filled with a plausible number. Windows has no temperature sensor that
needs no driver or admin rights, so it reports none. On another OS the ``/proc`` readings are ``None``
and storage still reads.

Inside a container ``/proc`` and ``/sys`` describe the host's CPU, memory and sensors, and the kernel
is the host's, but the network interfaces are the container's own. ``in_container`` says which view a
reading is, so the card can say so rather than show a bridge address as the device's.

Prometheus gets the same host figures from node_exporter (``deploy/compose.yaml``); this module is for
the HUD, which has no Prometheus in front of it.
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Sensors that measure the CPU package, best first. Matched against the start of the sensor name.
PREFERRED_SENSORS = ("x86_pkg_temp", "coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal",
                     "soc_thermal", "acpitz")
_SIOCGIFADDR = 0x8915


@dataclass(frozen=True)
class _CpuSample:
    busy: int
    total: int
    at: float


def _win_cpu_sample() -> tuple[int, int] | None:
    """(busy, total) 100 ns ticks from GetSystemTimes. Kernel time includes idle time, so busy = kernel + user - idle."""
    import ctypes
    from ctypes import wintypes

    idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):  # type: ignore[attr-defined]
        return None

    def ticks(t: Any) -> int:
        return (int(t.dwHighDateTime) << 32) | int(t.dwLowDateTime)

    total = ticks(kernel) + ticks(user)
    return total - ticks(idle), total


def _win_memory() -> dict[str, int] | None:
    """Physical memory from GlobalMemoryStatusEx: the same total / available / used shape as /proc/meminfo."""
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = _Status()
    st.dwLength = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
        return None
    total, avail = int(st.ullTotalPhys), int(st.ullAvailPhys)
    return {"total_bytes": total, "available_bytes": avail, "used_bytes": total - avail}


def _win_uptime() -> float | None:
    import ctypes

    k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    k32.GetTickCount64.restype = ctypes.c_ulonglong
    return round(int(k32.GetTickCount64()) / 1000.0, 1)


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None


def _read_int(path: Path) -> int | None:
    text = _read(path)
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _kernel_ipv4(name: str) -> str | None:
    """The interface's IPv4 address from the kernel (SIOCGIFADDR), or None."""
    try:
        import fcntl
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            raw = fcntl.ioctl(s.fileno(), _SIOCGIFADDR, struct.pack("256s", name[:15].encode()))
        return socket.inet_ntoa(raw[20:24])
    except (OSError, ImportError, ValueError):
        return None


class DeviceReader:
    """Reads the host. One per process: CPU use is the change between two reads of ``/proc/stat``."""

    def __init__(
        self,
        root: Path = Path("/"),
        storage_path: Path | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        ipv4: Callable[[str], str | None] | None = None,
    ) -> None:
        self.root = root
        self.storage_path = storage_path if storage_path is not None else root
        self._clock = clock
        self._sleep = sleep
        self._ipv4 = ipv4 if ipv4 is not None else (_kernel_ipv4 if root == Path("/") else (lambda _n: None))
        self._last: _CpuSample | None = None
        self._lock = threading.Lock()
        # Windows has no /proc: only the real root is asked the system; a fake root (the tests') reads its tree.
        self._windows = sys.platform == "win32" and root == Path("/")

    def _p(self, rel: str) -> Path:
        return self.root / rel

    # -- CPU ------------------------------------------------------------------------------------- #

    def _cpu_sample(self) -> _CpuSample | None:
        if self._windows:
            w = _win_cpu_sample()
            return None if w is None else _CpuSample(busy=w[0], total=w[1], at=self._clock())
        text = _read(self._p("proc/stat"))
        if not text:
            return None
        parts = text.splitlines()[0].split()
        if not parts or parts[0] != "cpu":
            return None
        try:
            vals = [int(x) for x in parts[1:9]]
        except ValueError:
            return None
        if len(vals) < 4:
            return None
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)       # idle + iowait
        total = sum(vals)                                          # guest time is already inside user
        return _CpuSample(busy=total - idle, total=total, at=self._clock())

    def cpu_ratio(self) -> float | None:
        """Share of CPU time busy since the last read; the first read samples 0.2 s apart."""
        with self._lock:
            now = self._cpu_sample()
            if now is None:
                return None
            prev = self._last
            if prev is None or now.at - prev.at > 60 or now.total <= prev.total:
                self._sleep(0.2)
                prev, again = now, self._cpu_sample()
                if again is None:
                    return None
                now = again
            self._last = now
        span = now.total - prev.total
        if span <= 0:
            return None
        return round(min(max((now.busy - prev.busy) / span, 0.0), 1.0), 4)

    def load(self) -> list[float] | None:
        text = _read(self._p("proc/loadavg"))
        try:
            return [float(x) for x in text.split()[:3]] if text else None
        except ValueError:
            return None

    # -- memory and storage ---------------------------------------------------------------------- #

    def memory(self) -> dict[str, int] | None:
        if self._windows:
            return _win_memory()
        text = _read(self._p("proc/meminfo"))
        if not text:
            return None
        kb: dict[str, int] = {}
        for line in text.splitlines():
            key, _, rest = line.partition(":")
            fields = rest.split()
            if fields and fields[0].isdigit():
                kb[key] = int(fields[0])
        if "MemTotal" not in kb or "MemAvailable" not in kb:
            return None
        total, avail = kb["MemTotal"] * 1024, kb["MemAvailable"] * 1024
        return {"total_bytes": total, "available_bytes": avail, "used_bytes": total - avail}

    def storage(self) -> dict[str, Any] | None:
        try:
            du = shutil.disk_usage(self.storage_path)
        except OSError:
            return None
        return {"path": str(self.storage_path), "total_bytes": du.total, "available_bytes": du.free,
                "used_bytes": du.used}

    # -- temperature ----------------------------------------------------------------------------- #

    def temperatures(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        thermal = self._p("sys/class/thermal")
        for zone in sorted(thermal.glob("thermal_zone*")) if thermal.is_dir() else []:
            milli, kind = _read_int(zone / "temp"), _read(zone / "type")
            if milli is not None and kind:
                out.append({"sensor": kind, "celsius": round(milli / 1000, 1)})
        hwmon = self._p("sys/class/hwmon")
        for hw in sorted(hwmon.glob("hwmon*")) if hwmon.is_dir() else []:
            name = _read(hw / "name") or hw.name
            for inp in sorted(hw.glob("temp*_input")):
                milli = _read_int(inp)
                if milli is None:
                    continue
                label = _read(inp.with_name(inp.name.replace("_input", "_label")))
                out.append({"sensor": f"{name} {label}" if label else name, "celsius": round(milli / 1000, 1)})
        # An absent probe reads 0 or a sentinel; neither is a temperature this box can be at.
        return [r for r in out if r["celsius"] != 0 and -40 <= r["celsius"] <= 150]

    @staticmethod
    def headline(sensors: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The CPU package sensor if there is one, else the hottest reading."""
        for want in PREFERRED_SENSORS:
            hits = [s for s in sensors if str(s["sensor"]).startswith(want)]
            if hits:
                return max(hits, key=lambda s: float(s["celsius"]))
        return max(sensors, key=lambda s: float(s["celsius"])) if sensors else None

    # -- network --------------------------------------------------------------------------------- #

    def network(self) -> list[dict[str, Any]]:
        base = self._p("sys/class/net")
        rows: list[dict[str, Any]] = []
        for d in sorted(base.iterdir()) if base.is_dir() else []:
            if d.name == "lo":
                continue
            wifi = (d / "wireless").exists() or (d / "phy80211").exists()
            physical = (d / "device").exists()
            speed = _read_int(d / "speed")                       # EINVAL while the link is down
            rows.append({
                "name": d.name,
                "kind": "wifi" if wifi else ("ethernet" if physical else "virtual"),
                "up": _read(d / "operstate") == "up",
                "speed_mbps": speed if speed and speed > 0 else None,
                "ipv4": self._ipv4(d.name),
            })
        real = [r for r in rows if r["kind"] != "virtual"]
        return real or rows                                       # a container has only virtual links

    # -- everything ------------------------------------------------------------------------------ #

    def in_container(self) -> bool:
        return self._p(".dockerenv").exists() or self._p("run/.containerenv").exists()

    def uptime(self) -> float | None:
        if self._windows:
            return _win_uptime()
        text = _read(self._p("proc/uptime"))
        try:
            return float(text.split()[0]) if text else None
        except ValueError:
            return None

    def read(self) -> dict[str, Any]:
        sensors = self.temperatures()
        head = self.headline(sensors)
        uname = os.uname() if hasattr(os, "uname") else None
        return {
            "schema_version": 1,
            "read_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "os": platform.system() if self.root == Path("/") else "Linux",
            "kernel": uname.release if uname else None,
            "in_container": self.in_container(),
            "uptime_s": self.uptime(),
            "cpu": {"ratio": self.cpu_ratio(), "cores": os.cpu_count(), "load": self.load()},
            "memory": self.memory(),
            "storage": self.storage(),
            "temperature": {"celsius": head["celsius"] if head else None,
                            "sensor": head["sensor"] if head else None, "sensors": sensors},
            "network": self.network(),
        }
