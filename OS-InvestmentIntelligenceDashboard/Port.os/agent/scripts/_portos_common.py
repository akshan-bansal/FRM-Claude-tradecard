"""Shared helpers for the Port.os device scripts (install-app, remove-app, apply-ota, plc-command, say).

Standard library only, like the agent. The scripts are written for Linux on the GenMachine and are
safe by default: an action that is not configured refuses with exit 2, every download is checked
against a SHA-256 file and, unless the config says otherwise, an OpenSSL signature, and nothing
goes live until it has been fully unpacked and checked.

Exit codes: 0 done, 1 failed while acting, 2 refused (bad input, not configured, policy).
Every script prints one JSON object on stdout; human-readable detail goes to stderr.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CONFIG_ENV = "PORTOS_SCRIPTS_CONFIG"
DEFAULT_CONFIG = "/etc/portos/scripts.json"

# Mirrors portos_agent.contract; tests/test_scripts.py checks they stay identical.
APP_ID = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
SEMVER = re.compile(r"^\d{1,4}\.\d{1,4}\.\d{1,4}$")
CORE_APPS = frozenset({"remote_mgmt", "app_store"})
PROCESS_COMMANDS = ("start", "stop", "pause", "resume", "reset", "estop")

DEFAULTS: dict = {
    "repo_url": None,                 # app packages: https://host/path or file:///media/usb/portos-repo
    "ota_url": None,                  # agent releases: same forms
    "trusted_key": "/etc/portos/release-signing.pub.pem",
    "require_signature": True,
    "allow_http": False,
    "max_download_mb": 1024,
    "apps_dir": "/opt/portos/apps",
    "releases_dir": "/opt/portos/releases",
    "keep_releases": 2,
    "python": "python3",              # interpreter that builds new agent venvs
    "restart_agent": None,            # argv run after a successful OTA, e.g. a systemd-run timer; None: report only
    "service_cmd": ["systemctl"],     # used as <service_cmd> restart|stop <unit> for app services
    "openssl": "openssl",
    "plc": {"driver": "none"},
    "tts": {"piper": ["piper"], "aplay": ["aplay", "-q"], "voices_dir": "/opt/portos/voices", "volume_pct": 100,
            "max_chars": 500, "timeout_s": 60},
}


class Refused(Exception):
    """Policy, configuration or input problem: nothing was changed. Exit 2."""


class Failed(Exception):
    """Something went wrong while acting. Exit 1."""


def log(msg: str) -> None:
    print(f"{Path(sys.argv[0]).name}: {msg}", file=sys.stderr, flush=True)


def load_config() -> dict:
    path = Path(os.environ.get(CONFIG_ENV, DEFAULT_CONFIG))
    cfg = json.loads(json.dumps(DEFAULTS))
    if path.exists():
        try:
            user = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as err:
            raise Refused(f"{path} is not valid JSON: {err}")
        for key, value in user.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    cfg["_path"] = str(path)
    return cfg


def main(run) -> None:
    """Run `run()` and turn its result or exception into one JSON line and an exit code."""
    try:
        result = run()
        print(json.dumps({"ok": True, **(result or {})}))
        sys.exit(0)
    except Refused as err:
        log(f"refused: {err}")
        print(json.dumps({"ok": False, "refused": True, "error": str(err)}))
        sys.exit(2)
    except Failed as err:
        log(f"failed: {err}")
        print(json.dumps({"ok": False, "refused": False, "error": str(err)}))
        sys.exit(1)


def dry_run_requested(args) -> bool:
    return bool(getattr(args, "dry_run", False)) or os.environ.get("PORTOS_DRY_RUN") == "1"


def check_app(app: str) -> str:
    if not APP_ID.match(app or ""):
        raise Refused(f"invalid app id {app!r}")
    return app


def check_version(version: str) -> str:
    if not SEMVER.match(version or ""):
        raise Refused(f"invalid version {version!r} (expected MAJOR.MINOR.PATCH)")
    return version


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


@contextlib.contextmanager
def locked(directory: Path, name: str = ".portos.lock"):
    """Exclusive lock so two installs or updates never interleave. No-op where fcntl is missing."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / name, "a+") as fh:
        try:
            import fcntl
        except ImportError:
            yield
            return
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"another Port.os script holds {directory / name}; try again shortly")
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ── downloads and verification ───────────────────────────────────────────────

def join_url(base: str, *parts: str) -> str:
    return base.rstrip("/") + "/" + "/".join(urllib.parse.quote(p) for p in parts)


def _check_scheme(url: str, cfg: dict) -> None:
    scheme = urllib.parse.urlparse(url).scheme
    if scheme == "http" and cfg.get("allow_http"):
        return
    if scheme not in ("https", "file"):
        raise Refused(f"refusing {scheme or 'plain path'} URL {url}: use https:// or file:// "
                      "(set allow_http only on a closed network, and keep signatures on)")


def fetch(url: str, dest: Path, cfg: dict, required: bool = True) -> bool:
    """Download url to dest with a size cap. False if optional and missing."""
    _check_scheme(url, cfg)
    limit = int(cfg["max_download_mb"]) * 1024 * 1024
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as out:
            total = 0
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise Refused(f"{url} is larger than max_download_mb ({cfg['max_download_mb']} MB)")
                out.write(chunk)
    except (urllib.error.URLError, OSError) as err:
        dest.unlink(missing_ok=True)
        if not required:
            return False
        raise Failed(f"could not download {url}: {getattr(err, 'reason', err)}")
    return True


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(package: Path, sha_file: Path, sig_file: Path | None, cfg: dict) -> dict:
    """Check the SHA-256 (always) and the signature (unless require_signature is false)."""
    words = sha_file.read_text(encoding="utf-8", errors="replace").split()
    expected = words[0].lower() if words else ""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise Refused(f"{sha_file.name} does not hold a SHA-256 digest")
    actual = sha256_of(package)
    if actual != expected:
        raise Refused(f"checksum mismatch for {package.name}: expected {expected[:12]}…, got {actual[:12]}…")
    signed = False
    if sig_file is not None and sig_file.exists():
        key = Path(cfg["trusted_key"])
        if not key.exists():
            raise Refused(f"package is signed but the trusted key {key} is missing")
        openssl = shutil.which(cfg["openssl"]) or cfg["openssl"]
        try:
            proc = subprocess.run([openssl, "dgst", "-sha256", "-verify", str(key), "-signature", str(sig_file),
                                   str(package)], capture_output=True, text=True, timeout=60)
        except OSError as err:
            raise Refused(f"cannot verify the signature, openssl is not available: {err}")
        if proc.returncode != 0:
            raise Refused(f"signature check failed for {package.name}: {proc.stdout.strip() or proc.stderr.strip()}")
        signed = True
    elif cfg.get("require_signature", True):
        raise Refused(f"no signature for {package.name}, and require_signature is on")
    return {"sha256": actual, "signed": signed}


def download_verified(base: str, parts: list[str], workdir: Path, cfg: dict) -> tuple[Path, dict]:
    """Fetch <file>, <file>.sha256 and (if present) <file>.sig, then verify. Returns the package path."""
    name = parts[-1]
    pkg, sha, sig = workdir / name, workdir / (name + ".sha256"), workdir / (name + ".sig")
    url = join_url(base, *parts)
    fetch(url, pkg, cfg)
    fetch(url + ".sha256", sha, cfg)
    has_sig = fetch(url + ".sig", sig, cfg, required=False)
    return pkg, {"url": url, **verify(pkg, sha, sig if has_sig else None, cfg)}


# ── unpacking and switching ──────────────────────────────────────────────────

def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a .tar.gz, refusing absolute paths, '..', links that leave dest, and device files."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            target = (root / m.name).resolve()
            if m.name.startswith(("/", "\\")) or ".." in Path(m.name).parts or not _inside(target, root):
                raise Refused(f"unsafe path in archive: {m.name}")
            if m.islnk() or m.issym():
                link = (target.parent / m.linkname).resolve() if m.issym() else (root / m.linkname).resolve()
                if Path(m.linkname).is_absolute() or not _inside(link, root):
                    raise Refused(f"archive link leaves the package: {m.name} -> {m.linkname}")
            if m.ischr() or m.isblk() or m.isfifo() or m.isdev():
                raise Refused(f"device or fifo in archive: {m.name}")
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(root, members=members, **kwargs)


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def switch_link(link: Path, target: str) -> None:
    """Point `link` at `target` atomically: build a new symlink beside it, then rename over it."""
    tmp = link.with_name(f".{link.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    os.symlink(target, tmp, target_is_directory=True)
    if os.name == "nt" and link.is_symlink():
        link.unlink()          # Windows cannot rename over a directory symlink; dev machines only, not atomic
    os.replace(tmp, link)


def link_target(link: Path) -> str | None:
    try:
        return os.readlink(link)
    except OSError:
        return None


def remove_tree(path: Path, root: Path) -> None:
    """rm -rf, but only strictly inside root and never through a symlink."""
    real_root = root.resolve()
    if path.is_symlink():
        path.unlink()
        return
    real = path.resolve()
    if not (real_root in real.parents):
        raise Refused(f"refusing to delete {path}: it is not inside {root}")
    if real.exists():
        shutil.rmtree(real)


def run_cmd(argv: list[str], timeout: float = 600, stdin: str | None = None) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise Failed(f"{argv[0]} is not installed")
    except subprocess.TimeoutExpired:
        raise Failed(f"{argv[0]} timed out after {timeout:.0f} s")
    if proc.returncode != 0:
        raise Failed(f"{' '.join(argv[:3])} … exited {proc.returncode}: {proc.stderr.strip()[-400:]}")
    return proc


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
