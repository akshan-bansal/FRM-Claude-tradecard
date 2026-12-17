"""Port.os operational tests: the device reader over fake host trees, and the shim's token scopes on every route.

Offline and hermetic. ``DeviceReader`` reads a fake ``/`` under ``tmp_path`` (the repo's own seam for it), and
the shim is called in-process through a test client, so no socket is opened. No real card or sensor is involved:
hardware behaviour is covered as far as a host's files can describe it (missing, zero, out-of-range and
malformed readings), and the card itself only against the simulator elsewhere (``test_approval_card_sim.py``).

The rules asserted here are the ones the code and CLAUDE.md state: a missing sensor is ``None``, never a
number; 0 and out-of-range readings are not temperatures; the read scope (``/metrics``, ``/v1/device``,
``/v1/hud/page``) opens with the full token or the metrics token and nothing else does; no token ever travels
in a URL.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore
from trading_live_claude.execution.approval_asgi import create_app
from trading_live_claude.monitor.device import DeviceReader


def _put(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _reader(root: Path, **kw: object) -> DeviceReader:
    return DeviceReader(root, storage_path=root, sleep=kw.pop("sleep", lambda _s: None), **kw)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------ temperatures

TEMP_MILLI = list(range(-60_000, 160_001, 1_000))


def _is_temperature(milli: int) -> bool:
    celsius = round(milli / 1000, 1)
    return celsius != 0 and -40 <= celsius <= 150


@pytest.mark.parametrize("milli", TEMP_MILLI)
@pytest.mark.parametrize("source", ["thermal_zone", "hwmon", "hwmon_labelled"])
def test_a_reading_is_a_temperature_only_inside_what_a_box_can_be_at(tmp_path: Path, milli: int, source: str) -> None:
    if source == "thermal_zone":
        _put(tmp_path, "sys/class/thermal/thermal_zone0/temp", str(milli))
        _put(tmp_path, "sys/class/thermal/thermal_zone0/type", "x86_pkg_temp")
        want = "x86_pkg_temp"
    elif source == "hwmon":
        _put(tmp_path, "sys/class/hwmon/hwmon0/temp1_input", str(milli))
        _put(tmp_path, "sys/class/hwmon/hwmon0/name", "coretemp")
        want = "coretemp"
    else:
        _put(tmp_path, "sys/class/hwmon/hwmon0/temp1_input", str(milli))
        _put(tmp_path, "sys/class/hwmon/hwmon0/temp1_label", "Package id 0")
        _put(tmp_path, "sys/class/hwmon/hwmon0/name", "coretemp")
        want = "coretemp Package id 0"
    got = _reader(tmp_path).temperatures()
    if _is_temperature(milli):
        assert got == [{"sensor": want, "celsius": round(milli / 1000, 1)}]
    else:
        assert got == [], "0 and out-of-range readings are an absent probe, never a temperature"


@pytest.mark.parametrize("junk", ["", "\n", "n/a", "-", "0x1f", "12.5", "NaN", "None", " ", "\x00"])
@pytest.mark.parametrize("type_text", ["x86_pkg_temp", ""])
def test_an_unreadable_temperature_file_is_no_reading(tmp_path: Path, junk: str, type_text: str) -> None:
    _put(tmp_path, "sys/class/thermal/thermal_zone0/temp", junk)
    _put(tmp_path, "sys/class/thermal/thermal_zone0/type", type_text)
    assert _reader(tmp_path).temperatures() == []


@pytest.mark.parametrize("n_zones", range(0, 9))
@pytest.mark.parametrize("bad_at", [None, 0, 1, 3])
def test_one_dead_probe_does_not_hide_the_others(tmp_path: Path, n_zones: int, bad_at: int | None) -> None:
    for i in range(n_zones):
        _put(tmp_path, f"sys/class/thermal/thermal_zone{i}/temp", "0" if i == bad_at else str(40_000 + i * 1_000))
        _put(tmp_path, f"sys/class/thermal/thermal_zone{i}/type", f"zone{i}")
    got = _reader(tmp_path).temperatures()
    assert [r["sensor"] for r in got] == [f"zone{i}" for i in range(n_zones) if i != bad_at]
    assert [r["celsius"] for r in got] == [40.0 + i for i in range(n_zones) if i != bad_at]


@pytest.mark.parametrize("hot", range(30, 111, 10))
@pytest.mark.parametrize("package_first", [True, False])
def test_the_headline_prefers_the_cpu_package_over_a_hotter_sensor(hot: int, package_first: bool) -> None:
    sensors = [{"sensor": "x86_pkg_temp", "celsius": 40.0}, {"sensor": "nvme", "celsius": float(hot)}]
    if not package_first:
        sensors.reverse()
    got = DeviceReader.headline(sensors)
    assert got is not None
    assert got["sensor"] == "x86_pkg_temp"


def test_no_sensors_is_no_headline() -> None:
    assert DeviceReader.headline([]) is None


# ------------------------------------------------------------------------------------------ CPU

def _stat(busy: int, idle: int, iowait: int) -> str:
    """``cpu user nice system idle iowait irq softirq steal``: all busy time is put in ``user``."""
    return f"cpu  {busy} 0 0 {idle} {iowait} 0 0 0\ncpu0 1 1 1 1 1 1 1 1\n"


@pytest.mark.parametrize("busy", range(0, 100, 5))
@pytest.mark.parametrize("idle", range(0, 100, 5))
@pytest.mark.parametrize("iowait_share", [0.0, 0.5, 1.0])
def test_cpu_ratio_is_the_busy_share_of_the_interval_with_iowait_counted_as_idle(
    tmp_path: Path, busy: int, idle: int, iowait_share: float
) -> None:
    iowait = int(idle * iowait_share)
    _put(tmp_path, "proc/stat", _stat(1_000, 1_000, 0))

    def advance(_s: float) -> None:
        _put(tmp_path, "proc/stat", _stat(1_000 + busy, 1_000 + (idle - iowait), iowait))

    got = _reader(tmp_path, sleep=advance).cpu_ratio()
    span = busy + idle
    assert got == (None if span == 0 else round(busy / span, 4))


@pytest.mark.parametrize("text", ["", "\n", "cpu", "cpu a b c d", "intr 1 2 3", "cpu 1 2 3", "cpu1 1 2 3 4 5"])
def test_a_malformed_proc_stat_is_no_cpu_reading(tmp_path: Path, text: str) -> None:
    _put(tmp_path, "proc/stat", text)
    assert _reader(tmp_path).cpu_ratio() is None


def test_no_proc_stat_is_no_cpu_reading(tmp_path: Path) -> None:
    assert _reader(tmp_path).cpu_ratio() is None


# ------------------------------------------------------------------------------------------ memory, load

@pytest.mark.parametrize("total_kb", [1, 1024, 4_000_000, 16_777_216, 67_108_864])
@pytest.mark.parametrize("pct_available", range(0, 101, 5))
def test_memory_is_reported_in_bytes_and_used_is_total_less_available(
    tmp_path: Path, total_kb: int, pct_available: int
) -> None:
    avail_kb = total_kb * pct_available // 100
    _put(tmp_path, "proc/meminfo", f"MemTotal:  {total_kb} kB\nMemFree:  1 kB\nMemAvailable:  {avail_kb} kB\n")
    assert _reader(tmp_path).memory() == {
        "total_bytes": total_kb * 1024, "available_bytes": avail_kb * 1024,
        "used_bytes": (total_kb - avail_kb) * 1024,
    }


@pytest.mark.parametrize("text", [
    "", "MemTotal: 100 kB\n", "MemAvailable: 100 kB\n", "MemTotal: x kB\nMemAvailable: 1 kB\n",
    "MemTotal: kB\nMemAvailable: 1 kB\n", "garbage", "MemTotal 100\nMemAvailable 50\n",
])
def test_meminfo_without_both_totals_is_no_memory_reading(tmp_path: Path, text: str) -> None:
    _put(tmp_path, "proc/meminfo", text)
    assert _reader(tmp_path).memory() is None


@pytest.mark.parametrize("a", ["0.00", "0.52", "3.10", "12.00"])
@pytest.mark.parametrize("b", ["0.00", "1.25", "8.80"])
@pytest.mark.parametrize("c", ["0.01", "2.50", "16.00"])
@pytest.mark.parametrize("tail", ["", " 1/200 4242", " 3/812 99999\n"])
def test_load_is_the_first_three_numbers(tmp_path: Path, a: str, b: str, c: str, tail: str) -> None:
    _put(tmp_path, "proc/loadavg", f"{a} {b} {c}{tail}")
    assert _reader(tmp_path).load() == [float(a), float(b), float(c)]


@pytest.mark.parametrize("text", ["", "   ", "x y z", "1.0 two 3.0"])
def test_a_malformed_loadavg_is_no_load_reading(tmp_path: Path, text: str) -> None:
    _put(tmp_path, "proc/loadavg", text)
    assert _reader(tmp_path).load() is None


def test_storage_reads_and_a_missing_path_is_none(tmp_path: Path) -> None:
    got = _reader(tmp_path).storage()
    assert got is not None and got["total_bytes"] >= got["used_bytes"] >= 0
    assert DeviceReader(tmp_path, storage_path=tmp_path / "nope").storage() is None


def test_an_empty_host_reads_as_missing_everywhere_never_as_zero(tmp_path: Path) -> None:
    got = _reader(tmp_path).read()
    assert got["cpu"]["ratio"] is None and got["cpu"]["load"] is None
    assert got["memory"] is None and got["uptime_s"] is None
    assert got["temperature"] == {"celsius": None, "sensor": None, "sensors": []}
    assert got["network"] == []


# ------------------------------------------------------------------------------------------ shim token scopes

FULL, READ = "full-token", "read-token"
from trading_live_claude.execution.webhud_app import app_paths  # noqa: E402

# The web app's page shells are static and public by design (execution/approval_asgi.py): they carry no journal
# data, and every figure on them comes from a /v1 route behind auth. A new route must be listed here or refuse.
PUBLIC = {"/healthz", "/openapi.json", "/desk", "/hud", "/v1/app/whoami"} | set(app_paths())
READ_SCOPE = {"/metrics", "/v1/device", "/v1/hud/page"}


@pytest.fixture(scope="module")
def shim(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    registry = CardRegistry()
    store = InMemoryApprovalStore(registry)
    state = tmp_path_factory.mktemp("shim")
    return TestClient(create_app(store, registry, auth_token=FULL, metrics_token=READ, state_dir=state))


def _get_routes() -> list[str]:
    registry = CardRegistry()
    app = create_app(InMemoryApprovalStore(registry), registry, auth_token=FULL, metrics_token=READ)
    return sorted({r.path for r in app.routes if "GET" in (getattr(r, "methods", None) or ()) and "{" not in r.path})


ROUTES = _get_routes()
BAD_HEADERS = [
    {}, {"Authorization": ""}, {"Authorization": "Bearer"}, {"Authorization": "Bearer "},
    {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {FULL}"}, {"Authorization": FULL},
    {"Authorization": f"Bearer {FULL}x"}, {"Authorization": f"Bearer x{FULL}"}, {"Authorization": f"Bearer {FULL[:-1]}"},
    {"Authorization": f"Bearer {READ}x"}, {"X-Auth-Token": FULL}, {"Authorization": "Bearer null"},
]


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("headers", BAD_HEADERS, ids=lambda h: str(h.get("Authorization", h))[:24] or "empty")
def test_a_wrong_or_missing_credential_opens_nothing_that_is_not_public(shim: TestClient, path: str, headers: dict) -> None:
    status = shim.get(path, headers=headers).status_code
    if path in PUBLIC:
        assert status != 401
    else:
        assert status == 401


@pytest.mark.parametrize("path", ROUTES)
def test_the_full_token_opens_every_protected_route(shim: TestClient, path: str) -> None:
    assert shim.get(path, headers={"Authorization": f"Bearer {FULL}"}).status_code != 401


@pytest.mark.parametrize("path", ROUTES)
def test_the_read_token_opens_the_read_scope_and_nothing_else(shim: TestClient, path: str) -> None:
    status = shim.get(path, headers={"Authorization": f"Bearer {READ}"}).status_code
    if path in PUBLIC or path in READ_SCOPE:
        assert status != 401
    else:
        assert status == 401


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("param", ["token", "auth_token", "access_token", "key", "authorization"])
@pytest.mark.parametrize("secret", [FULL, READ])
def test_a_token_in_the_url_is_never_accepted(shim: TestClient, path: str, param: str, secret: str) -> None:
    status = shim.get(path, params={param: secret}).status_code
    if path in PUBLIC:
        assert status != 401
    else:
        assert status == 401


@pytest.mark.parametrize("path", sorted(READ_SCOPE))
def test_the_read_scope_never_returns_a_secret(shim: TestClient, path: str) -> None:
    body = shim.get(path, headers={"Authorization": f"Bearer {READ}"}).text
    assert FULL not in body and READ not in body


@pytest.mark.parametrize("path", ["/desk", "/hud"])
def test_the_public_shells_carry_no_token(shim: TestClient, path: str) -> None:
    body = shim.get(path).text
    assert FULL not in body and READ not in body


@pytest.mark.parametrize("path", ROUTES)
def test_an_open_loopback_shim_serves_every_route_without_a_token(path: str, tmp_path: Path) -> None:
    registry = CardRegistry()
    app = create_app(InMemoryApprovalStore(registry), registry, auth_token=None, state_dir=tmp_path)
    assert TestClient(app).get(path).status_code != 401
