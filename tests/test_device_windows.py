"""The device card on Windows: real readings through ctypes, and a fake root never reaches them."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from trading_live_claude.monitor.device import DeviceReader

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="reads the Windows system calls")


@windows_only
def test_windows_reads_cpu_memory_and_uptime_and_reports_no_sensor() -> None:
    d = DeviceReader().read()
    assert d["os"] == "Windows" and d["kernel"] is None
    assert 0.0 <= d["cpu"]["ratio"] <= 1.0
    m = d["memory"]
    assert m["total_bytes"] > 0 and m["used_bytes"] + m["available_bytes"] == m["total_bytes"]
    assert d["uptime_s"] > 0
    assert d["temperature"]["celsius"] is None             # no driverless sensor: missing, never invented


def test_a_fake_root_reads_its_own_tree_never_the_system(tmp_path: Path) -> None:
    r = DeviceReader(root=tmp_path)
    assert r._windows is False
    d = r.read()
    assert d["os"] == "Linux" and d["memory"] is None and d["uptime_s"] is None
