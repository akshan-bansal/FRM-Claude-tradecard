"""Build the files install-app and apply-ota download. Runs on a build machine, not on the GenMachine.

  python tools/make_bundle.py app APP VERSION SRC_DIR OUT_REPO [--service genmachine-app-x] [--key key.pem]
      -> OUT_REPO/APP/VERSION/APP-VERSION.tar.gz (+ .sha256, + .sig with --key)

  python tools/make_bundle.py release OUT_DIR [--wheel portos_agent-X.whl] [--key key.pem]
      -> OUT_DIR/portos-X.tar.gz (+ .sha256, + .sig): release.json, wheels/, bin/ (the device scripts)
      Without --wheel the agent wheel is built with `pip wheel` (needs setuptools and wheel installed).

Signing uses OpenSSL with an RSA or EC private key that never goes on the device:
  openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out release-signing.key.pem
  openssl pkey -in release-signing.key.pem -pubout -out release-signing.pub.pem   # this one goes to /etc/portos/
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
SCRIPTS = AGENT / "scripts"
DEVICE_SCRIPTS = ["_portos_common.py", "plc_drivers.py", "install-app", "remove-app", "apply-ota", "plc-command", "say"]
APP_ID = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
SEMVER = re.compile(r"^\d{1,4}\.\d{1,4}\.\d{1,4}$")


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes, mode: int = 0o644) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mode = len(data), mode
    tar.addfile(info, io.BytesIO(data))


def _finish(path: Path, key: Path | None) -> list[Path]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sha = path.with_name(path.name + ".sha256")
    sha.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    out = [path, sha]
    if key:
        sig = path.with_name(path.name + ".sig")
        subprocess.run(["openssl", "dgst", "-sha256", "-sign", str(key), "-out", str(sig), str(path)], check=True)
        out.append(sig)
    return out


def build_app(app: str, version: str, src: Path, repo: Path, service: str | None, key: Path | None) -> list[Path]:
    if not APP_ID.match(app) or not SEMVER.match(version):
        sys.exit("app must match [a-z][a-z0-9_]{1,40} and version MAJOR.MINOR.PATCH")
    if service and not re.fullmatch(r"genmachine-app-[a-z0-9_-]{1,40}(\.service)?", service):
        sys.exit("service must be named genmachine-app-<name>")
    manifest = {"app": app, "version": version, **({"service": service} if service else {})}
    out = repo / app / version / f"{app}-{version}.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        _add_bytes(tar, "portos-app.json", json.dumps(manifest, indent=1).encode())
        for path in sorted(p for p in src.rglob("*") if p.is_file() and p.name != "portos-app.json"):
            tar.add(path, arcname=path.relative_to(src).as_posix(), recursive=False)
    return _finish(out, key)


def build_release(out_dir: Path, wheel: Path | None, key: Path | None) -> list[Path]:
    with tempfile.TemporaryDirectory() as tmp:
        if wheel is None:
            subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q", "-w", tmp,
                            str(AGENT)], check=True)
            wheel = next(Path(tmp).glob("portos_agent-*.whl"))
        match = re.match(r"portos_agent-(\d+\.\d+\.\d+)-", wheel.name)
        if not match:
            sys.exit(f"{wheel.name} is not a portos_agent wheel")
        version = match.group(1)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"portos-{version}.tar.gz"
        with tarfile.open(out, "w:gz") as tar:
            _add_bytes(tar, "release.json", json.dumps({"version": version, "package": "portos-agent"}, indent=1).encode())
            tar.add(wheel, arcname=f"wheels/{wheel.name}")
            for name in DEVICE_SCRIPTS:
                _add_bytes(tar, f"bin/{name}", (SCRIPTS / name).read_bytes(), 0o755 if "." not in name else 0o644)
    return _finish(out, key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    a = sub.add_parser("app")
    a.add_argument("app")
    a.add_argument("version")
    a.add_argument("src", type=Path)
    a.add_argument("repo", type=Path)
    a.add_argument("--service")
    a.add_argument("--key", type=Path)
    r = sub.add_parser("release")
    r.add_argument("out", type=Path)
    r.add_argument("--wheel", type=Path)
    r.add_argument("--key", type=Path)
    args = ap.parse_args()
    files = (build_app(args.app, args.version, args.src, args.repo, args.service, args.key) if args.kind == "app"
             else build_release(args.out, args.wheel, args.key))
    for f in files:
        print(f)


if __name__ == "__main__":
    main()
