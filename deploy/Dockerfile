# TradeCard WebHUD — production image.
#
# Build:
#   docker build -f deploy/Dockerfile -t tradecard-webhud:v1.0.0 .
#
# Run (persistent volume for the SQLite db + writeups):
#   docker run --rm -d --name webhud \
#     -p 8787:8787 \
#     -v tradecard-state:/data \
#     -e TRADECARD_AUTH_TOKEN="$(openssl rand -base64 32)" \
#     tradecard-webhud:v1.0.0
#
# The image ships nothing broker-side — no trading engine, no keys, no
# credentials. The WebHUD is the wire between the customer's own engine
# (on-box or LAN-adjacent) and their signing card. Runs as an unprivileged
# user; the /data volume is where the WebHUD persists cards, prompts, and
# passbook rows. Vendor operates nothing here (per the zero-vendor-infra
# decision, NEXT_SESSION.md §11) — this image is published to Docker Hub
# for customer self-hosting.
#
# Every input is pinned (deploy/STACK.md lists them):
#   - the base image by version AND digest: a re-pushed tag cannot change what this builds;
#   - uv from deploy/pins/uv.txt, hash-checked (the same file CI and the release install it from);
#   - the Python dependencies from uv.lock, installed --frozen (exact versions, every file hash-checked);
#   - the build backend from deploy/pins/build.txt (hash-checked), the same as the release workflow.
# To move the base image, change the ARG below (tag and digest together) and rebuild.

ARG PYTHON_IMAGE=python:3.13.18-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG NODE_IMAGE=node:22.21.1-bookworm-slim@sha256:25b3eb23a00590b7499f2a2ce939322727fcce1b15fdd69754fcd09536a3ae2c

# Web stage: the WebHUD web app (webhud/), built from its lockfile with npm ci. Only dist/ leaves this
# stage; Node does not ship in the image. The app imports the route contract from ../contracts, so the
# contract sits at /contracts beside /web, as it sits beside webhud/ in the checkout.
FROM ${NODE_IMAGE} AS web
WORKDIR /web
COPY webhud/package.json webhud/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY webhud/index.html webhud/tsconfig.json webhud/vite.config.ts webhud/tailwind.config.js webhud/postcss.config.js ./
COPY webhud/src ./src
COPY contracts/webhud_routes.v1.json /contracts/webhud_routes.v1.json
RUN npm run build

# Build stage: resolve nothing, install exactly what uv.lock says into /opt/venv.
FROM ${PYTHON_IMAGE} AS build
COPY deploy/pins/uv.txt /tmp/uv.txt
RUN python -m pip install --no-cache-dir --require-hashes --no-deps -r /tmp/uv.txt
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# Locked dependencies first, so a code-only change reuses this layer. EXTRAS defaults to the set CI
# tests (.github/workflows/test.yml), plus `postgres` (psycopg) so the app database can be Postgres
# (deploy/compose.postgres.yaml) as well as SQLite. `webhud` alone is not enough, because the WebHUD imports the VS
# engine, whose import chain reaches statsmodels (quant). The image built from `.[webhud]` before
# 2026-12-08 exited with ModuleNotFoundError on start. deploy/compose.yaml adds `ib` for the IB runner.
ARG EXTRAS="webhud quant graph postgres"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project $(for e in $EXTRAS; do printf -- '--extra %s ' "$e"; done)
# Then the package itself, built as a wheel with the pinned backend and installed without deps
# (they are all in place from the lock).
COPY src ./src
COPY deploy/pins/build.txt ./deploy/pins/build.txt
RUN uv build --wheel --build-constraints deploy/pins/build.txt --require-hashes --out-dir /tmp/dist && \
    uv pip install --python /opt/venv/bin/python --no-deps /tmp/dist/*.whl

FROM ${PYTHON_IMAGE} AS base

# System hardening: no shell login for the app user, no build tools left
# in the final image, no root at runtime.
RUN groupadd --system --gid 10001 tradecard && \
    useradd --system --uid 10001 --gid tradecard --home /home/tradecard \
        --shell /usr/sbin/nologin --create-home tradecard

# The locked virtualenv from the build stage; uv itself does not ship in the image.
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

# The Port.os page the WebHUD serves at /hud (its device card reads /v1/device once served).
COPY ["OS-InvestmentIntelligenceDashboard/Port.os Desktop.html", "/app/pages/portos.html"]
# The atlas's 120-meter catalogue, found through TRADECARD_ASSET_ROOT (the package is a wheel here,
# so the checkout-relative path the code falls back to does not exist).
COPY OS-InvestmentIntelligenceDashboard/meter_catalog.csv /app/OS-InvestmentIntelligenceDashboard/meter_catalog.csv
# The web app the WebHUD serves at /, /app and the other pages of contracts/webhud_routes.v1.json,
# and the contract itself, which the WebHUD reads to know those pages.
COPY --from=web /web/dist /app/webhud/dist
COPY contracts/webhud_routes.v1.json /app/contracts/webhud_routes.v1.json
# The paper runners deploy/compose.yaml starts from this same image (entrypoint overridden there).
# /work is their working directory: logs and the candle cache land there, the state goes to /data.
# World-writable with the sticky bit, because compose runs them as the host user that owns state/.
COPY scripts/paper_kraken.py scripts/paper_ib.py /app/scripts/
RUN mkdir -p /work && chmod 1777 /work

# State volume — SQLite db + writeups live here across restarts.
RUN mkdir -p /data && chown -R tradecard:tradecard /data
VOLUME ["/data"]

USER tradecard
EXPOSE 8787

# TRADECARD_AUTH_TOKEN (or TRADECARD_AUTH_TOKEN_FILE) can be injected at run-time; if unset, the WebHUD
# runs OPEN and prints a loopback-only warning (safe defaults). TRADECARD_METRICS_TOKEN(_FILE) adds the
# read-only token for /metrics, /v1/device and /hud. /data is also the state directory /metrics and
# the device card read (deploy/compose.yaml mounts the repo's state/ there).
ENV TRADECARD_DB=/data/approval.db \
    TRADECARD_WRITEUP_DIR=/data/intel_writeups \
    TRADECARD_STATE_DIR=/data \
    STATE_DIR=/data \
    TRADECARD_ASSET_ROOT=/app \
    TRADECARD_HUD_PAGE=/app/pages/portos.html \
    TRADECARD_WEB_APP=/app/webhud/dist \
    TRADECARD_HOST=0.0.0.0 \
    TRADECARD_PORT=8787

# The atlas routes load Settings for the gate limits, and loading Settings creates its directories
# (state, logs, data/cache, reports, config) relative to the working directory. STATE_DIR=/data keeps
# Settings on the shared state; /work, writable like the runners', takes the rest. From /app, which this
# user cannot write, every /v1/atlas route returned 500 (found by the compose run of 2026-12-10).
WORKDIR /work

# webhud reads every TRADECARD_* variable itself, so the entrypoint is exec form with no
# shell and no flags: PID 1 is the WebHUD (proper SIGTERM handling), and the token never appears in the
# process's argv, where `ps` would show it. (Before 2026-12-08 a sh -c line turned it into a flag.)
ENTRYPOINT ["webhud"]

# Healthcheck hits the public /healthz surface — no auth needed even when
# TRADECARD_AUTH_TOKEN is set.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request, sys; \
        sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8787/healthz', timeout=2).status == 200 else 1)"
