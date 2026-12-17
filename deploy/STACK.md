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
| Prometheus | `prom/prometheus:v3.16.0@sha256:e0498764…dd0f06` | `deploy/compose.yaml` |
| node_exporter | `prom/node-exporter:v1.13.1@sha256:7296504d…e16dfe` | `deploy/compose.yaml` |
| Grafana | `grafana/grafana:13.3.2@sha256:81556409…815101` (`grafana-oss` stopped publishing in June 2026) | `deploy/compose.yaml` |
| IB Gateway + IBC | `ghcr.io/gnzsnz/ib-gateway:10.50.1j@sha256:2e024cb0…e956b3` (the `stable` tag on 2026-12-08), override with `IB_GATEWAY_IMAGE` | `deploy/compose.yaml` |

An image is pinned by tag *and* digest: the digest decides what is pulled, the tag says what it is.
The digests are multi-arch index digests, read from the registries on 2026-12-08.
`tests/test_deploy_pins.py` fails if a compose image or a `FROM` loses its digest, a port leaves
loopback, a service sets `EXECUTION_MODE`, or CI stops installing from the lock.

`uv.lock` was re-locked on 2026-12-08: it predated the `graph` extra, so `uv sync --frozen --extra graph`
could not have worked. The re-lock changed no package version, only that extra and some environment
markers. The image's default extras are CI's plus two (`webhud quant graph postgres`; compose adds `ib`): `webhud` alone cannot start the WebHUD,
because its import chain reaches statsmodels.

## Not pinned yet, and why

| What | State | To close it |
|---|---|---|
| GitHub Actions | On tags (`actions/checkout@v4`, …). A tag can be moved; a commit cannot. | Run `python scripts/pin_actions.py` on a machine that reaches github.com and commit the result. `--check` (offline) fails until then. The session that pinned the rest could not read repositories outside this one. |
| libsodium (firmware) | `^1.0.20` in `idf_component.yml` | The first `idf.py reconfigure` writes `firmware/tradecard/dependencies.lock` with the exact version and hash; commit it. The component registry was not reachable when this was pinned. |
| OS and kernel of the host | Whatever the box runs | Out of the repo's reach. Record the distro release and kernel (`uname -r`) beside the box; the Port.os device card shows the running kernel when served by the WebHUD. |

## Noted, not adopted yet

Recorded on 2026-12-08 so the decision is not re-derived each time. None of these is needed by what runs
today; each says what would make it worth doing.

### DuckDB over the existing Parquet and JSONL (research)

The data already sits in files DuckDB reads in place: the candle cache in Parquet (`data/cache.py`), the
journals and the hash-chained ledger in JSONL (`state/ledger/<date>.<stream>.jsonl`), the L2 recorder in
gzipped JSONL (`state/l2/<venue>/<symbol>/<day>.jsonl.gz`). DuckDB would be a query layer over them for
research (fills joined to L2 and theses across sessions, say), not a store: `state/` stays the ground
truth, nothing is copied, and the ledger is only ever read. It would arrive as an optional extra in
`pyproject.toml`, locked in `uv.lock` like the rest. Worth doing when a research question needs joins
across sessions that pandas loads too slowly.

### A React/TypeScript HUD, after the token scopes are fixed

Port.os is one static HTML file the WebHUD serves. A typed, componentised build is worth it once the HUD
grows past a single screen, but only after the WebHUD's tokens are scoped. The read scope added on
2026-12-08 is the first step; still open from the Port.os beta run: one token registers and overwrites
any card's key, the desk panel holds that full token, and the card's signature does not bind the
decision. A React/TypeScript build would need a pinned Node toolchain and lockfile, built into the image
(no CDN at run time), and must keep the HUD read-only by construction: it shows prompts, the card decides.

### Postgres/TimescaleDB, AMDGPU and ROCm, when data or hardware call for them

Today the stores are SQLite (`approval.db`, the graph store, the audit projection), JSONL for the ledger
and journals (anchored daily by a Merkle root in a signed git tag), and Parquet for candles. That fits
one box and a handful of writers. Postgres with TimescaleDB becomes worth it when writers contend on
SQLite, when ledger and L2 volume outgrow scanning files even with DuckDB, or when the desk spans more
than one host. Even then the ledger stays JSONL, the audit record; a database would be a projection of it.

AMDGPU (with Mesa) and ROCm do not apply to the current target: the GenMachine Ren 13-i4 has an Intel
Core i3-4020Y with HD Graphics 4200 and no AMD GPU. What runs on the device runs on CPU (the trading
engine, `models/lstm_transformer.py` on CPU torch, the shipped Port.os classifiers). The GPU work that
exists is training, and it is off the device: `OS-InvestmentIntelligenceDashboard/Port.os/training/`
fine-tunes the LLM, the wake word and the detector on rented CUDA GPUs (Colab or Kaggle runbooks), none
of it run yet. ROCm becomes relevant only if that training moves onto an owned AMD GPU; then pin the
kernel, the GPU firmware and the ROCm release together, as this file pins the rest.
