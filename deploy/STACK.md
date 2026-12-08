# Deployment stack: what is pinned, and what is not yet

Every version that decides what runs is written down here and in one file that enforces it. Moving
one is a reviewed change to that file, never something a registry or a runner image does on its own.

## Pinned

| What | Pin | Enforced in |
|---|---|---|
| Python dependencies | 109 packages, exact versions and file hashes | `uv.lock`; CI, the image and the release install with `uv sync --frozen` |
| uv | 0.11.32, every wheel and the sdist hash-checked | `deploy/pins/uv.txt` (CI, release, image build stage) |
| Build backend | hatchling 1.33.0 and its dependencies, hash-checked | `deploy/pins/build.txt` (`uv build --build-constraints … --require-hashes`) |
| Python | 3.13.18 | `setup-python` in `.github/workflows/test.yml` and `release.yml`; the image's base tag |
| Base image | `python:3.13.18-slim-trixie@sha256:168d3a5d…e82a7` | `deploy/Dockerfile` `ARG PYTHON_IMAGE` |
| CI runners | `ubuntu-24.04` (was `ubuntu-latest`) | all three workflows |
| ESP-IDF | v5.2.3, the release the firmware was type-checked against | `firmware/tradecard/main/idf_component.yml` (`idf: "==5.2.3"`) |
| Firmware build image | `espressif/idf:v5.2.3@sha256:9886a69e…3b79a` | `firmware/tradecard/README.md` |

An image is pinned by tag *and* digest: the digest decides what is pulled, the tag says what it is.
The digests are multi-arch index digests, read from the registries on 2026-12-08.

`uv.lock` was re-locked on 2026-12-08: it predated the `graph` extra, so `uv sync --frozen --extra graph`
could not have worked. The re-lock changed no package version, only that extra and some environment
markers. The image's default extras are CI's (`shim quant graph`): `shim` alone cannot start the shim,
because its import chain reaches statsmodels.

## Not pinned yet, and why

| What | State | To close it |
|---|---|---|
| GitHub Actions | On tags (`actions/checkout@v4`, …). A tag can be moved; a commit cannot. | Run `python scripts/pin_actions.py` on a machine that reaches github.com and commit the result. `--check` (offline) fails until then. The session that pinned the rest could not read repositories outside this one. |
| libsodium (firmware) | `^1.0.20` in `idf_component.yml` | The first `idf.py reconfigure` writes `firmware/tradecard/dependencies.lock` with the exact version and hash; commit it. The component registry was not reachable when this was pinned. |
| OS and kernel of the host | Whatever the box runs | Out of the repo's reach. Record the distro release and kernel (`uname -r`) beside the box; the Port.os device card shows the running kernel when served by the shim. |
