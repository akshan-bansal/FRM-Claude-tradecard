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


def test_the_network_list_is_always_well_formed_and_never_raises() -> None:
    """Windows has no /sys/class/net, so its list is empty today: that is reported as empty, not guessed.
    Wherever rows do exist each one carries the whole shape the card reads."""
    rows = DeviceReader().network()
    assert isinstance(rows, list)
    for row in rows:
        assert set(row) == {"name", "kind", "up", "speed_mbps", "ipv4"}
        assert row["kind"] in {"wifi", "ethernet", "virtual"} and row["name"] != "lo"


def test_a_fake_net_tree_skips_loopback_and_prefers_physical_links(tmp_path: Path) -> None:
    net = tmp_path / "sys" / "class" / "net"
    for name, extra in (("lo", []), ("docker0", []), ("eth0", ["device"]), ("wlan0", ["device", "wireless"])):
        (net / name).mkdir(parents=True)
        for e in extra:
            (net / name / e).mkdir()
        (net / name / "operstate").write_text("up\n")
    rows = DeviceReader(root=tmp_path).network()
    assert {r["name"] for r in rows} == {"eth0", "wlan0"}            # loopback and the virtual bridge are out
    assert {r["name"]: r["kind"] for r in rows} == {"eth0": "ethernet", "wlan0": "wifi"}
    assert all(r["up"] for r in rows) and all(r["ipv4"] is None for r in rows)
