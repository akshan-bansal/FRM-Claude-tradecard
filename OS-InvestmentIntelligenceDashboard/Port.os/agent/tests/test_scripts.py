"""The device scripts in ../scripts, run as subprocesses against temporary directories.

piper, aplay and systemctl are replaced by small Python stubs; signatures use the real openssl
when it is on PATH (the signed-package tests skip otherwise). The full OTA build, which creates a
real venv and installs a real wheel, is opt-in: PORTOS_SLOW_TESTS=1.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import wave
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
OPENSSL = shutil.which("openssl")
needs_openssl = pytest.mark.skipif(OPENSSL is None, reason="openssl is not on PATH")


# ── helpers ──────────────────────────────────────────────────────────────────

def run(script: str, *args: str, cfg: dict, tmp: Path, stdin: str | None = None) -> tuple[int, dict, str]:
    cfg_path = tmp / "scripts.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    env = {**os.environ, "PORTOS_SCRIPTS_CONFIG": str(cfg_path)}
    env.pop("PORTOS_DRY_RUN", None)
    proc = subprocess.run([sys.executable, str(SCRIPTS / script), *args], input=stdin, capture_output=True,
                          text=True, env=env, timeout=600)
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return proc.returncode, (json.loads(lines[-1]) if lines else {}), proc.stderr


def make_tar(path: Path, files: dict[str, bytes], extra: list[tarfile.TarInfo] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for info in extra or []:
            tar.addfile(info, io.BytesIO(b"x" * info.size) if info.isfile() else None)
    path.with_name(path.name + ".sha256").write_text(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n", encoding="utf-8")
    return path


def app_package(repo: Path, app: str, version: str, service: str | None = None,
                overrides: dict | None = None) -> Path:
    manifest = {"app": app, "version": version, **({"service": service} if service else {}), **(overrides or {})}
    return make_tar(repo / app / version / f"{app}-{version}.tar.gz",
                    {"portos-app.json": json.dumps(manifest).encode(), "app/main.py": b"print('hi')\n"})


def stub(tmp: Path, name: str, body: str) -> list[str]:
    path = tmp / f"stub_{name}.py"
    path.write_text(body, encoding="utf-8")
    return [sys.executable, str(path)]


def recorder(tmp: Path, name: str = "calls") -> tuple[list[str], Path]:
    log = tmp / f"{name}.log"
    return stub(tmp, name, f"import sys\nopen({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"), log


@pytest.fixture
def keys(tmp_path):
    if OPENSSL is None:
        pytest.skip("openssl is not on PATH")
    priv, pub = tmp_path / "key.pem", tmp_path / "pub.pem"
    subprocess.run([OPENSSL, "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(priv)],
                   check=True, capture_output=True)
    subprocess.run([OPENSSL, "pkey", "-in", str(priv), "-pubout", "-out", str(pub)], check=True, capture_output=True)
    return priv, pub


def sign(priv: Path, path: Path) -> None:
    subprocess.run([OPENSSL, "dgst", "-sha256", "-sign", str(priv), "-out", str(path) + ".sig", str(path)],
                   check=True, capture_output=True)


# ── shared rules ─────────────────────────────────────────────────────────────

def test_scripts_mirror_the_agent_contract():
    sys.path.insert(0, str(SCRIPTS))
    import _portos_common as C
    from portos_agent import contract

    assert C.APP_ID.pattern == contract.APP_ID.pattern
    assert C.SEMVER.pattern == contract.SEMVER.pattern
    assert set(C.CORE_APPS) == set(contract.CORE_APPS)
    assert tuple(C.PROCESS_COMMANDS) == tuple(contract.PROCESS_COMMANDS)


def test_example_commands_point_at_these_scripts():
    commands = json.loads((SCRIPTS.parent / "commands.example.json").read_text(encoding="utf-8"))
    for action, script in [("ota", "apply-ota"), ("app_install", "install-app"), ("app_remove", "remove-app"),
                           ("process", "plc-command"), ("voice_test", "say")]:
        assert Path(commands[action][0]).name == script
        assert (SCRIPTS / script).exists()


# ── install-app ──────────────────────────────────────────────────────────────

def base_cfg(tmp: Path, **kw) -> dict:
    return {"apps_dir": str(tmp / "apps"), "releases_dir": str(tmp / "releases"), "require_signature": False, **kw}


def test_install_refuses_without_repo(tmp_path):
    code, out, err = run("install-app", "ocr_scanner", "1.0.0", cfg=base_cfg(tmp_path, repo_url=None), tmp=tmp_path)
    assert code == 2 and out["refused"] and "repo_url" in out["error"]


def test_install_rejects_bad_input(tmp_path):
    cfg = base_cfg(tmp_path, repo_url=(tmp_path / "repo").as_uri())
    assert run("install-app", "../etc", "1.0.0", cfg=cfg, tmp=tmp_path)[0] == 2
    assert run("install-app", "ocr_scanner", "1.0", cfg=cfg, tmp=tmp_path)[0] == 2


def test_install_upgrade_prune_and_offline_rollback(tmp_path):
    repo = tmp_path / "repo"
    for v in ("1.0.0", "1.1.0", "1.2.0"):
        app_package(repo, "ocr_scanner", v)
    cfg = base_cfg(tmp_path, repo_url=repo.as_uri())
    app_dir = tmp_path / "apps" / "ocr_scanner"

    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["from"] is None and os.readlink(app_dir / "current") == "1.0.0"
    assert (app_dir / "current" / "app" / "main.py").exists()

    code, out, _ = run("install-app", "ocr_scanner", "1.1.0", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["from"] == "1.0.0" and os.readlink(app_dir / "current") == "1.1.0"

    code, out, _ = run("install-app", "ocr_scanner", "1.2.0", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["pruned"] == ["1.0.0"]                  # keeps current and previous
    assert sorted(p.name for p in app_dir.iterdir() if p.name[0].isdigit()) == ["1.1.0", "1.2.0"]

    shutil.rmtree(repo)                                               # the repository is gone: roll back offline
    code, out, _ = run("install-app", "ocr_scanner", "1.1.0", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["source"] == "cache" and os.readlink(app_dir / "current") == "1.1.0"


def test_install_rejects_checksum_mismatch(tmp_path):
    repo = tmp_path / "repo"
    pkg = app_package(repo, "ocr_scanner", "1.0.0")
    pkg.with_name(pkg.name + ".sha256").write_text("0" * 64, encoding="utf-8")
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=base_cfg(tmp_path, repo_url=repo.as_uri()), tmp=tmp_path)
    assert code == 2 and "checksum" in out["error"]
    assert not (tmp_path / "apps" / "ocr_scanner" / "1.0.0").exists()
    assert not (tmp_path / "apps" / "ocr_scanner" / "current").exists()


def test_install_requires_signature_by_default(tmp_path):
    repo = tmp_path / "repo"
    app_package(repo, "ocr_scanner", "1.0.0")
    cfg = base_cfg(tmp_path, repo_url=repo.as_uri())
    del cfg["require_signature"]
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=cfg, tmp=tmp_path)
    assert code == 2 and "signature" in out["error"]


def test_install_checks_the_signature(tmp_path, keys):
    priv, pub = keys
    repo = tmp_path / "repo"
    pkg = app_package(repo, "ocr_scanner", "1.0.0")
    sign(priv, pkg)
    cfg = base_cfg(tmp_path, repo_url=repo.as_uri(), trusted_key=str(pub), require_signature=True)
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["signed"] is True

    pkg2 = app_package(repo, "ocr_scanner", "1.1.0")
    Path(str(pkg2) + ".sig").write_bytes(Path(str(pkg) + ".sig").read_bytes())   # signature of another file
    code, out, _ = run("install-app", "ocr_scanner", "1.1.0", cfg=cfg, tmp=tmp_path)
    assert code == 2 and "signature check failed" in out["error"]
    assert os.readlink(tmp_path / "apps" / "ocr_scanner" / "current") == "1.0.0"


@pytest.mark.parametrize("member", ["../escape.txt", "/abs.txt", "link"])
def test_install_rejects_unsafe_archives(tmp_path, member):
    repo = tmp_path / "repo"
    manifest = json.dumps({"app": "ocr_scanner", "version": "1.0.0"}).encode()
    if member == "link":
        info = tarfile.TarInfo("evil")
        info.type, info.linkname = tarfile.SYMTYPE, "../../outside"
        make_tar(repo / "ocr_scanner/1.0.0/ocr_scanner-1.0.0.tar.gz", {"portos-app.json": manifest}, [info])
    else:
        make_tar(repo / "ocr_scanner/1.0.0/ocr_scanner-1.0.0.tar.gz", {"portos-app.json": manifest, member: b"x"})
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=base_cfg(tmp_path, repo_url=repo.as_uri()), tmp=tmp_path)
    assert code == 2 and ("unsafe" in out["error"] or "leaves" in out["error"])
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "apps" / "escape.txt").exists()


def test_install_rejects_a_package_for_another_app(tmp_path):
    repo = tmp_path / "repo"
    app_package(repo, "ocr_scanner", "1.0.0", overrides={"app": "security_monitor"})
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=base_cfg(tmp_path, repo_url=repo.as_uri()), tmp=tmp_path)
    assert code == 2 and "not ocr_scanner 1.0.0" in out["error"]


def test_install_restarts_the_app_service(tmp_path):
    repo = tmp_path / "repo"
    app_package(repo, "ocr_scanner", "1.0.0", service="genmachine-app-ocr")
    systemctl, calls = recorder(tmp_path, "systemctl")
    cfg = base_cfg(tmp_path, repo_url=repo.as_uri(), service_cmd=systemctl)
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["restarted"] == "genmachine-app-ocr"
    assert calls.read_text().split() == ["restart", "genmachine-app-ocr"]


def test_install_refuses_foreign_service_names(tmp_path):
    repo = tmp_path / "repo"
    app_package(repo, "ocr_scanner", "1.0.0", service="sshd")
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", cfg=base_cfg(tmp_path, repo_url=repo.as_uri()), tmp=tmp_path)
    assert code == 2 and "genmachine-app-" in out["error"]


def test_install_dry_run_changes_nothing(tmp_path):
    repo = tmp_path / "repo"
    app_package(repo, "ocr_scanner", "1.0.0")
    code, out, _ = run("install-app", "ocr_scanner", "1.0.0", "--dry-run",
                       cfg=base_cfg(tmp_path, repo_url=repo.as_uri()), tmp=tmp_path)
    assert code == 0 and out["dry_run"] and not (tmp_path / "apps").exists()


# ── remove-app ───────────────────────────────────────────────────────────────

def test_remove_refuses_core_apps(tmp_path):
    for app in ("remote_mgmt", "app_store"):
        code, out, _ = run("remove-app", app, cfg=base_cfg(tmp_path), tmp=tmp_path)
        assert code == 2 and "core app" in out["error"]


def test_remove_stops_service_and_deletes(tmp_path):
    repo = tmp_path / "repo"
    app_package(repo, "ocr_scanner", "1.0.0", service="genmachine-app-ocr")
    systemctl, calls = recorder(tmp_path, "systemctl")
    cfg = base_cfg(tmp_path, repo_url=repo.as_uri(), service_cmd=systemctl)
    assert run("install-app", "ocr_scanner", "1.0.0", cfg=cfg, tmp=tmp_path)[0] == 0
    code, out, _ = run("remove-app", "ocr_scanner", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["removed"] and out["stop_service"] == "genmachine-app-ocr"
    assert not (tmp_path / "apps" / "ocr_scanner").exists() and (tmp_path / "apps").exists()
    assert calls.read_text().splitlines()[-1] == "stop genmachine-app-ocr"


def test_remove_missing_app_is_not_an_error(tmp_path):
    code, out, _ = run("remove-app", "ocr_scanner", cfg=base_cfg(tmp_path), tmp=tmp_path)
    assert code == 0 and out["removed"] is False


# ── plc-command ──────────────────────────────────────────────────────────────

def test_plc_refuses_without_a_driver(tmp_path):
    code, out, _ = run("plc-command", "pause", cfg={}, tmp=tmp_path)
    assert code == 2 and "no PLC driver" in out["error"]


def test_plc_rejects_unknown_commands(tmp_path):
    code, out, _ = run("plc-command", "overspeed", cfg={"plc": {"driver": "file", "path": str(tmp_path / "plc.log")}},
                       tmp=tmp_path)
    assert code == 2 and not (tmp_path / "plc.log").exists()


def test_plc_file_driver_records_commands(tmp_path):
    cfg = {"plc": {"driver": "file", "path": str(tmp_path / "plc.log")}}
    for command in ("start", "pause", "estop"):
        code, out, _ = run("plc-command", command, cfg=cfg, tmp=tmp_path)
        assert code == 0 and out["accepted"] and out["driver"] == "file"
    assert [json.loads(line)["command"] for line in (tmp_path / "plc.log").read_text().splitlines()] == \
        ["start", "pause", "estop"]
    code, out, _ = run("plc-command", "stop", "--dry-run", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["dry_run"] and len((tmp_path / "plc.log").read_text().splitlines()) == 3


def test_plc_loads_a_site_driver_and_reports_rejection(tmp_path):
    drivers = tmp_path / "drivers"
    drivers.mkdir()
    (drivers / "site_plc.py").write_text(
        "from plc_drivers import PlcDriver, PlcError\n"
        "class Site(PlcDriver):\n"
        "    name = 'site'\n"
        "    def send(self, command, timeout_s):\n"
        "        if command == 'reset':\n"
        "            return {'accepted': False, 'detail': 'guard open'}\n"
        "        if command == 'estop':\n"
        "            raise PlcError('no ack within %.1f s' % timeout_s)\n"
        "        return {'accepted': True, 'controller_state': command}\n", encoding="utf-8")
    cfg = {"plc": {"driver": "site_plc:Site", "driver_path": str(drivers), "timeout_s": 0.5}}
    code, out, _ = run("plc-command", "pause", cfg=cfg, tmp=tmp_path)
    assert code == 0 and out["controller_state"] == "pause"
    code, out, _ = run("plc-command", "reset", cfg=cfg, tmp=tmp_path)
    assert code == 1 and "guard open" in out["error"]
    code, out, _ = run("plc-command", "estop", cfg=cfg, tmp=tmp_path)
    assert code == 1 and "no ack within 0.5 s" in out["error"]
    code, out, _ = run("plc-command", "pause", cfg={"plc": {"driver": "nope:Nope", "driver_path": str(drivers)}},
                       tmp=tmp_path)
    assert code == 2


# ── say ──────────────────────────────────────────────────────────────────────

FAKE_PIPER = """
import sys, wave, array, math
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
text = sys.stdin.read()
open(args['--output_file'] + '.txt', 'w').write(text)
with wave.open(args['--output_file'], 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
    w.writeframes(array.array('h', [int(20000 * math.sin(i / 10)) for i in range(22050)]).tobytes())
"""


def say_cfg(tmp: Path, **tts) -> dict:
    voices = tmp / "voices"
    voices.mkdir(exist_ok=True)
    (voices / "en_US-amy-medium.onnx").write_bytes(b"model")
    aplay = stub(tmp, "aplay", "import sys, wave, array, shutil\n"
                                "shutil.copy(sys.argv[-1], sys.argv[-1] + '.played.wav')\n"
                                f"shutil.copy(sys.argv[-1] + '.played.wav', {str(tmp / 'played.wav')!r})\n")
    return {"tts": {"piper": stub(tmp, "piper", FAKE_PIPER), "aplay": aplay, "voices_dir": str(voices), **tts}}


def peak(path: Path) -> int:
    import array
    with wave.open(str(path)) as w:
        return max(abs(s) for s in array.array("h", w.readframes(w.getnframes())))


def test_say_synthesizes_and_plays(tmp_path):
    code, out, err = run("say", "--voice", "en_US-amy-medium", cfg=say_cfg(tmp_path), tmp=tmp_path,
                         stdin="Line two\x07 is paused.\n")
    assert code == 0, err
    assert out["sample_rate"] == 22050 and out["seconds"] == 1.0 and out["chars"] == len("Line two is paused.")
    assert peak(tmp_path / "played.wav") > 19000


def test_say_scales_volume(tmp_path):
    code, out, err = run("say", "--voice", "en_US-amy-medium", "--volume", "50", cfg=say_cfg(tmp_path), tmp=tmp_path,
                         stdin="hello")
    assert code == 0, err
    assert 9000 < peak(tmp_path / "played.wav") <= 10000


@pytest.mark.parametrize("voice,text", [("../../etc/passwd", "hi"), ("en_US-amy-medium", "   "),
                                        ("en_GB-alan-medium", "hi"), ("en_US-amy-medium", "x" * 501)])
def test_say_refuses_bad_input(tmp_path, voice, text):
    code, out, _ = run("say", "--voice", voice, cfg=say_cfg(tmp_path), tmp=tmp_path, stdin=text)
    assert code == 2 and not (tmp_path / "played.wav").exists()


def test_say_reports_a_missing_player(tmp_path):
    cfg = say_cfg(tmp_path)
    cfg["tts"]["aplay"] = [str(tmp_path / "no-such-aplay")]
    code, out, _ = run("say", "--voice", "en_US-amy-medium", cfg=cfg, tmp=tmp_path, stdin="hello")
    assert code == 1 and "not installed" in out["error"]


# ── apply-ota ────────────────────────────────────────────────────────────────

def release_layout(tmp: Path, *versions: str, current: str) -> Path:
    releases = tmp / "releases"
    for v in versions:
        (releases / v / "venv").mkdir(parents=True)
        (releases / v / ".portos-complete").write_text("{}", encoding="utf-8")
    os.symlink(current, releases / "current", target_is_directory=True)
    (releases / "history.json").write_text(json.dumps([{"version": v, "at": "", "how": "deploy"} for v in versions]),
                                           encoding="utf-8")
    return releases


def test_ota_refuses_without_release_layout(tmp_path):
    code, out, _ = run("apply-ota", "0.2.0", cfg=base_cfg(tmp_path, ota_url="file:///nowhere"), tmp=tmp_path)
    assert code == 2 and "release layout" in out["error"]


def test_ota_refuses_downgrade_and_missing_url(tmp_path):
    release_layout(tmp_path, "0.2.0", current="0.2.0")
    code, out, _ = run("apply-ota", "0.1.0", cfg=base_cfg(tmp_path, ota_url="file:///nowhere"), tmp=tmp_path)
    assert code == 2 and "older" in out["error"]
    code, out, _ = run("apply-ota", "0.2.0", cfg=base_cfg(tmp_path), tmp=tmp_path)
    assert code == 0 and out["already_current"]
    code, out, _ = run("apply-ota", "0.3.0", cfg=base_cfg(tmp_path), tmp=tmp_path)
    assert code == 2 and "ota_url" in out["error"]


def test_ota_bad_bundle_leaves_the_live_release(tmp_path):
    releases = release_layout(tmp_path, "0.1.0", current="0.1.0")
    updates = tmp_path / "updates"
    make_tar(updates / "portos-0.2.0.tar.gz", {"release.json": json.dumps({"version": "0.3.0"}).encode()})
    code, out, _ = run("apply-ota", "0.2.0", cfg=base_cfg(tmp_path, ota_url=updates.as_uri()), tmp=tmp_path)
    assert code == 2 and "not 0.2.0" in out["error"]
    assert os.readlink(releases / "current") == "0.1.0" and not (releases / "0.2.0").exists()


def test_ota_rollback_and_switch_to_cached(tmp_path):
    releases = release_layout(tmp_path, "0.1.0", "0.2.0", current="0.2.0")
    restart, calls = recorder(tmp_path, "restart")
    code, out, _ = run("apply-ota", "--rollback", "--dry-run", cfg=base_cfg(tmp_path), tmp=tmp_path)
    assert code == 0 and out["dry_run"] and os.readlink(releases / "current") == "0.2.0"
    code, out, _ = run("apply-ota", "--rollback", cfg=base_cfg(tmp_path, restart_agent=restart), tmp=tmp_path)
    assert code == 0 and out["version"] == "0.1.0" and out["restarted"] and calls.exists()
    assert os.readlink(releases / "current") == "0.1.0"
    code, out, _ = run("apply-ota", "0.2.0", cfg=base_cfg(tmp_path), tmp=tmp_path)    # cached: no ota_url needed
    assert code == 0 and out["cached"] and out["restart_required"] and os.readlink(releases / "current") == "0.2.0"


@pytest.fixture(scope="module")
def agent_wheel(tmp_path_factory):
    given = os.environ.get("PORTOS_TEST_WHEEL")
    if given:
        return Path(given)
    out = tmp_path_factory.mktemp("wheel")
    proc = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q", "-w",
                           str(out), str(SCRIPTS.parent)], capture_output=True, text=True)
    wheels = list(out.glob("portos_agent-*.whl"))
    if proc.returncode != 0 or not wheels:
        pytest.skip(f"could not build the agent wheel offline: {proc.stderr[-300:]}")
    return wheels[0]


@pytest.mark.skipif(os.environ.get("PORTOS_SLOW_TESTS") != "1", reason="set PORTOS_SLOW_TESTS=1 (builds a real venv)")
def test_ota_full_build_from_a_signed_bundle(tmp_path, keys, agent_wheel):
    from portos_agent import __version__

    priv, pub = keys
    releases = release_layout(tmp_path, "0.0.9", current="0.0.9")
    updates = tmp_path / "updates"
    bundle = make_tar(updates / f"portos-{__version__}.tar.gz", {
        "release.json": json.dumps({"version": __version__}).encode(),
        f"wheels/{agent_wheel.name}": agent_wheel.read_bytes(),
        "bin/say": (SCRIPTS / "say").read_bytes()})
    sign(priv, bundle)
    cfg = base_cfg(tmp_path, ota_url=updates.as_uri(), trusted_key=str(pub), require_signature=True,
                   python=sys.executable)
    code, out, err = run("apply-ota", __version__, cfg=cfg, tmp=tmp_path)
    assert code == 0, err
    assert out["signed"] and out["restart_required"] and os.readlink(releases / "current") == __version__
    assert (releases / __version__ / ".portos-complete").exists()
    if os.name != "nt":
        assert os.access(releases / __version__ / "bin" / "say", os.X_OK)


# ── tools/make_bundle.py: the build side ────────────────────────────────────

MAKE_BUNDLE = SCRIPTS.parent / "tools" / "make_bundle.py"


def test_make_bundle_app_installs_signed(tmp_path, keys):
    priv, pub = keys
    src = tmp_path / "src"
    (src / "bin").mkdir(parents=True)
    (src / "bin" / "ocr.py").write_text("print('ocr')\n", encoding="utf-8")
    repo = tmp_path / "repo"
    subprocess.run([sys.executable, str(MAKE_BUNDLE), "app", "ocr_scanner", "2.0.0", str(src), str(repo),
                    "--service", "genmachine-app-ocr", "--key", str(priv)], check=True, capture_output=True)
    systemctl, _ = recorder(tmp_path, "systemctl")
    cfg = base_cfg(tmp_path, repo_url=repo.as_uri(), trusted_key=str(pub), require_signature=True,
                   service_cmd=systemctl)
    code, out, err = run("install-app", "ocr_scanner", "2.0.0", cfg=cfg, tmp=tmp_path)
    assert code == 0, err
    assert out["signed"] and out["restarted"] == "genmachine-app-ocr"
    assert (tmp_path / "apps" / "ocr_scanner" / "current" / "bin" / "ocr.py").exists()


@pytest.mark.skipif(os.environ.get("PORTOS_SLOW_TESTS") != "1", reason="set PORTOS_SLOW_TESTS=1 (builds a real venv)")
def test_make_bundle_release_applies(tmp_path, keys, agent_wheel):
    from portos_agent import __version__

    priv, pub = keys
    releases = release_layout(tmp_path, "0.0.9", current="0.0.9")
    updates = tmp_path / "updates"
    subprocess.run([sys.executable, str(MAKE_BUNDLE), "release", str(updates), "--wheel", str(agent_wheel),
                    "--key", str(priv)], check=True, capture_output=True)
    cfg = base_cfg(tmp_path, ota_url=updates.as_uri(), trusted_key=str(pub), require_signature=True,
                   python=sys.executable)
    code, out, err = run("apply-ota", __version__, cfg=cfg, tmp=tmp_path)
    assert code == 0, err
    live = releases / "current"
    assert out["signed"] and os.readlink(live) == __version__
    assert sorted(p.name for p in (live / "bin").iterdir()) == sorted(
        ["_portos_common.py", "plc_drivers.py", "install-app", "remove-app", "apply-ota", "plc-command", "say"])
    # the shipped scripts run from their new home (run() joins an absolute path as-is)
    code, out, _ = run(str((live / "bin" / "plc-command").resolve()), "pause", cfg={}, tmp=tmp_path)
    assert code == 2 and "no PLC driver" in out["error"]
