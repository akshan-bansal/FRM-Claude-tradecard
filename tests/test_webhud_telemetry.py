"""WebHUD telemetry: GET /metrics, GET /v1/device, the /hud shell and the read-only token scope.

No network, no real sensors: DeviceReader runs over a fake /proc and /sys tree.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from trading_live_claude.execution import approval_cli
from trading_live_claude.execution.approval import CardRegistry, InMemoryApprovalStore
from trading_live_claude.execution.approval_asgi import create_app
from trading_live_claude.execution.webhud_metrics import CONTENT_TYPE
from trading_live_claude.monitor.device import DeviceReader

FULL, READ = "full-token-0123456789", "read-token-9876543210"


def _w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


# --------------------------------------------------------------------------------------------- #
# DeviceReader over a fake tree                                                                 #
# --------------------------------------------------------------------------------------------- #

@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    _w(root / "proc/stat", "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 1 2 3 4\n")
    _w(root / "proc/meminfo", "MemTotal:        8000000 kB\nMemFree:  1000 kB\nMemAvailable:    5000000 kB\n")
    _w(root / "proc/loadavg", "0.50 0.40 0.30 1/200 999\n")
    _w(root / "proc/uptime", "1234.5 999.0\n")
    _w(root / "sys/class/thermal/thermal_zone0/type", "acpitz\n")
    _w(root / "sys/class/thermal/thermal_zone0/temp", "61000\n")      # hotter, but not the CPU package
    _w(root / "sys/class/thermal/thermal_zone1/type", "x86_pkg_temp\n")
    _w(root / "sys/class/thermal/thermal_zone1/temp", "47500\n")
    _w(root / "sys/class/thermal/thermal_zone2/type", "absent_probe\n")
    _w(root / "sys/class/thermal/thermal_zone2/temp", "0\n")           # an absent probe, not 0 °C
    _w(root / "sys/class/hwmon/hwmon0/name", "nvme\n")
    _w(root / "sys/class/hwmon/hwmon0/temp1_input", "38850\n")
    _w(root / "sys/class/hwmon/hwmon0/temp1_label", "Composite\n")
    for name, files in {
        "eth0": {"operstate": "up\n", "speed": "1000\n", "device/x": ""},
        "wlan0": {"operstate": "down\n", "speed": "-1\n", "device/x": "", "wireless/x": ""},
        "docker0": {"operstate": "up\n", "speed": "10000\n"},
        "lo": {"operstate": "unknown\n"},
    }.items():
        for rel, text in files.items():
            _w(root / "sys/class/net" / name / rel, text)
    return root


def test_cpu_is_the_change_between_two_reads(fake_root: Path) -> None:
    stat = fake_root / "proc/stat"
    # 1000 jiffies later, 250 of them busy: 25 %.
    reader = DeviceReader(fake_root, fake_root, sleep=lambda _s: stat.write_text("cpu  200 0 250 1550 0 0 0 0\n"))
    assert reader.cpu_ratio() == 0.25
    stat.write_text("cpu  300 0 250 1950 0 0 0 0\n")                     # next read: 100 of 500 busy
    assert reader.cpu_ratio() == 0.2


def test_readings_from_the_tree(fake_root: Path) -> None:
    reader = DeviceReader(fake_root, fake_root, sleep=lambda _s: None, ipv4=lambda n: {"eth0": "10.0.0.42"}.get(n))
    d = reader.read()
    assert d["memory"] == {"total_bytes": 8_192_000_000, "available_bytes": 5_120_000_000,
                           "used_bytes": 3_072_000_000}
    assert d["cpu"]["load"] == [0.5, 0.4, 0.3] and d["uptime_s"] == 1234.5
    assert d["temperature"]["sensor"] == "x86_pkg_temp" and d["temperature"]["celsius"] == 47.5
    assert {s["sensor"] for s in d["temperature"]["sensors"]} == {"acpitz", "x86_pkg_temp", "nvme Composite"}
    assert d["storage"]["total_bytes"] > 0 and d["storage"]["path"] == str(fake_root)
    nets = {n["name"]: n for n in d["network"]}
    assert set(nets) == {"eth0", "wlan0"}                                  # docker0 is virtual, lo skipped
    assert nets["eth0"] == {"name": "eth0", "kind": "ethernet", "up": True, "speed_mbps": 1000, "ipv4": "10.0.0.42"}
    assert nets["wlan0"]["kind"] == "wifi" and nets["wlan0"]["up"] is False and nets["wlan0"]["speed_mbps"] is None
    assert d["in_container"] is False


def test_a_container_reports_its_own_links_and_says_so(fake_root: Path) -> None:
    import shutil
    for name in ("eth0", "wlan0"):
        shutil.rmtree(fake_root / "sys/class/net" / name)
    _w(fake_root / ".dockerenv", "")
    d = DeviceReader(fake_root, fake_root, sleep=lambda _s: None).read()
    assert [n["name"] for n in d["network"]] == ["docker0"] and d["network"][0]["kind"] == "virtual"
    assert d["in_container"] is True


def test_a_box_without_proc_or_sensors_reads_none_not_numbers(tmp_path: Path) -> None:
    d = DeviceReader(tmp_path, tmp_path, sleep=lambda _s: None).read()
    assert d["cpu"]["ratio"] is None and d["memory"] is None and d["uptime_s"] is None
    assert d["temperature"] == {"celsius": None, "sensor": None, "sensors": []}
    assert d["network"] == []


# --------------------------------------------------------------------------------------------- #
# the routes                                                                                    #
# --------------------------------------------------------------------------------------------- #

def _app(tmp_path: Path, *, auth: str | None = FULL, read: str | None = READ, hud: Path | None = None):
    reg = CardRegistry()
    store = InMemoryApprovalStore(reg)
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    app = create_app(store, reg, auth_token=auth, metrics_token=read, state_dir=state,
                     hud_page=hud, writeup_dir=tmp_path / "writeups")
    return TestClient(app), reg, state


def _h(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_scopes_the_read_token_opens_reads_and_nothing_else(tmp_path: Path) -> None:
    c, _, _ = _app(tmp_path, hud=tmp_path / "hud.html")
    (tmp_path / "hud.html").write_text("<p>hud</p>")
    for path in ("/metrics", "/v1/device", "/v1/hud/page"):
        assert c.get(path).status_code == 401
        assert c.get(path, headers=_h("wrong")).status_code == 401
        assert c.get(path, headers=_h(READ)).status_code == 200, path
        assert c.get(path, headers=_h(FULL)).status_code == 200, path
    pem = Ed25519PrivateKey.generate().public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    # The read token can neither register a card nor read the queue, the stats or the desk.
    assert c.post("/v1/card/register", json={"card_id": "c1", "pubkey_pem": pem}, headers=_h(READ)).status_code == 401
    for path in ("/v1/intents/pending", "/v1/stats", "/v1/passbook", "/v1/desk/page", "/v1/basket"):
        assert c.get(path, headers=_h(READ)).status_code == 401, path


def test_an_open_webhud_serves_metrics_without_a_header(tmp_path: Path) -> None:
    c, _, _ = _app(tmp_path, auth=None, read=None)
    assert c.get("/metrics").status_code == 200


_SAMPLE = re.compile(r'^[a-z_][a-z0-9_]*(\{([a-z_]+="[^"\\]*",?)*\})? -?[0-9.e+]+$')


def test_metrics_exposition_is_valid_and_reads_the_state_dir(tmp_path: Path, capsys) -> None:
    c, reg, state = _app(tmp_path)
    pem = Ed25519PrivateKey.generate().public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    reg.register("card-1", pem)
    (state / "HALTED_PAPER").write_text("paper drawdown")
    (state / "paper_equity.csv").write_text("t,equity\n")
    old = time.time() - 120
    os.utime(state / "paper_equity.csv", (old, old))
    (state / "ledger").mkdir()
    (state / "ledger" / "2026-12-08.kraken.jsonl").write_text("{}\n")
    before = sorted((p.relative_to(state), p.stat().st_mtime) for p in state.rglob("*"))

    r = c.get("/metrics", headers=_h(READ))
    assert r.status_code == 200 and r.headers["content-type"] == CONTENT_TYPE
    lines = r.text.strip().splitlines()
    typed: set[str] = set()
    values: dict[str, float] = {}
    for line in lines:
        if line.startswith("# TYPE "):
            typed.add(line.split()[2])
            continue
        if line.startswith("# HELP "):
            continue
        assert _SAMPLE.match(line), line
        name = line.split("{")[0].split(" ")[0]
        assert name in typed, f"{name} sampled before its TYPE line"
        values[line.rsplit(" ", 1)[0]] = float(line.rsplit(" ", 1)[1])
    assert values["tradecard_cards_registered"] == 1
    assert values["tradecard_prompts_pending"] == 0
    assert values['tradecard_kill_switch_engaged{book="money"}'] == 0
    assert values['tradecard_kill_switch_engaged{book="paper"}'] == 1
    assert 115 <= values['tradecard_journal_age_seconds{journal="paper_equity.csv"}'] <= 300
    assert 'tradecard_journal_age_seconds{journal="ledger"}' in values
    assert 'tradecard_journal_age_seconds{journal="live_equity.csv"}' not in values   # absent, not zero
    assert values["tradecard_state_dir_present"] == 1
    # Read-only: the scrape changed nothing, and /metrics was not rewritten as a legacy path.
    assert sorted((p.relative_to(state), p.stat().st_mtime) for p in state.rglob("*")) == before
    assert "DEPRECATED" not in capsys.readouterr().err


def test_device_route_returns_the_reading_shape(tmp_path: Path) -> None:
    c, _, _ = _app(tmp_path)
    d = c.get("/v1/device", headers=_h(READ)).json()
    assert d["schema_version"] == 1
    assert set(d) >= {"host", "kernel", "cpu", "memory", "storage", "temperature", "network", "in_container"}
    assert d["storage"]["path"].endswith("state")                       # the disk the state dir is on


def test_hud_shell_is_public_and_carries_no_readings(tmp_path: Path) -> None:
    c, _, _ = _app(tmp_path, hud=tmp_path / "missing.html")
    r = c.get("/hud")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert "/v1/hud/page" in r.text and "read-only metrics token is enough" in r.text
    assert "memory" not in r.text and "ratio" not in r.text and FULL not in r.text and READ not in r.text
    missing = c.get("/v1/hud/page", headers=_h(READ))
    assert missing.status_code == 404 and missing.json()["expected"].endswith("missing.html")


def test_the_repo_hud_page_reads_the_device_only_when_served(tmp_path: Path) -> None:
    c, _, _ = _app(tmp_path)                                             # default page: the repo's Port.os
    page = c.get("/v1/hud/page", headers=_h(READ)).text
    assert "fetch('/v1/device'" in page and "if (WEBHUD) {" in page
    assert 'id="dvSrc">Sample<' in page                                 # labelled as sample until a read


# --------------------------------------------------------------------------------------------- #
# the CLI                                                                                       #
# --------------------------------------------------------------------------------------------- #

def _run_cli(monkeypatch, argv: list[str]) -> dict:
    seen: dict = {}
    monkeypatch.setattr(approval_cli, "run_webhud", lambda store, registry, **kw: seen.update(kw))
    approval_cli.main(argv)
    return seen


def test_cli_reads_tokens_from_files_and_env(tmp_path: Path, monkeypatch) -> None:
    for k in list(os.environ):
        if k.startswith("TRADECARD_"):
            monkeypatch.delenv(k)
    (tmp_path / "auth").write_text(FULL + "\n")
    (tmp_path / "read").write_text(READ)
    monkeypatch.setenv("TRADECARD_METRICS_TOKEN_FILE", str(tmp_path / "read"))
    monkeypatch.setenv("TRADECARD_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("TRADECARD_PORT", "9999")
    kw = _run_cli(monkeypatch, ["--auth-token-file", str(tmp_path / "auth")])
    assert kw["auth_token"] == FULL and kw["metrics_token"] == READ
    assert kw["state_dir"] == tmp_path and kw["port"] == 9999 and kw["host"] == "127.0.0.1"


@pytest.mark.parametrize("argv_maker", [
    lambda d: ["--auth-token", "x", "--auth-token-file", str(d / "auth")],     # both
    lambda d: ["--auth-token-file", str(d / "empty")],                         # empty file
    lambda d: ["--auth-token-file", str(d / "nope")],                          # unreadable
    lambda d: ["--auth-token", "same", "--metrics-token", "same"],             # read == full
])
def test_cli_refuses_ambiguous_or_unsafe_tokens(tmp_path: Path, monkeypatch, argv_maker) -> None:
    for k in list(os.environ):
        if k.startswith("TRADECARD_"):
            monkeypatch.delenv(k)
    (tmp_path / "auth").write_text("tok")
    (tmp_path / "empty").write_text("  \n")
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, argv_maker(tmp_path))
