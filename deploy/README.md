# Deployment — TradeCard WebHUD

Three supported ways to run the WebHUD outside a paper-script daemon
thread, and a fourth that runs it with the paper runners and the telemetry stack. All three run the same open-source Python code; the vendor
operates none of them (see `NEXT_SESSION.md` §11: zero-vendor-infra).

## 1. `pipx install` — the developer path

```
pipx install --pip-args='-e .[webhud,quant,graph]' .
webhud --host 127.0.0.1 --port 8787 \
    --db state/approval.db \
    --auth-token "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

Fine for a laptop that stays on during trading hours. Prints the auth
token to stdout — pair the card / simulator with the same string.

The `webhud` extra alone is not enough (`shim` is its old name): the WebHUD imports the VS engine, whose import chain reaches statsmodels
(`quant`). pipx resolves the ranges in `pyproject.toml`; for the exact versions CI tests, install from
the lock instead: `uv sync --frozen --extra webhud --extra quant --extra graph`, then `uv run webhud ...`.

## 2. Docker — the home-server / NAS path

```
docker build -f deploy/Dockerfile -t tradecard-webhud:v1.0.0 .
docker run --rm -d --name webhud \
    -p 8787:8787 \
    -v tradecard-state:/data \
    -e TRADECARD_AUTH_TOKEN="$(openssl rand -base64 32)" \
    tradecard-webhud:v1.0.0
```

Runs unprivileged (uid 10001). `/data` is the persistent volume for
SQLite + writeups. Healthcheck hits `GET /healthz` every 30 s. Every build input is pinned: the base
image by digest, uv and the build backend by hash (`deploy/pins/`), the Python dependencies from
`uv.lock` (`deploy/STACK.md` lists them all). Image
publishes to Docker Hub via the sigstore-signed release workflow
(shipped next commit).

## 3. systemd — the always-on Linux box path

```
sudo pipx install --pip-args='-e .[shim,quant,graph]' /path/to/FRM-Claude
sudo useradd --system --home /var/lib/tradecard --shell /usr/sbin/nologin tradecard
sudo mkdir -p /etc/tradecard /var/lib/tradecard
sudo tee /etc/tradecard/env <<EOF
TRADECARD_HOST=127.0.0.1
TRADECARD_PORT=8787
TRADECARD_DB=/var/lib/tradecard/approval.db
TRADECARD_WRITEUP_DIR=/var/lib/tradecard/intel_writeups
TRADECARD_AUTH_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
EOF
sudo chown -R tradecard:tradecard /etc/tradecard /var/lib/tradecard
sudo chmod 0600 /etc/tradecard/env
sudo cp deploy/webhud.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now webhud
```

The unit hardens the process — no new privs, no writable-executable
memory, private tmp, kernel-tunables locked, capability bounding set
empty. Break-glass edits go in your distro's override drop-in, never
in the shipped unit.

## 4. Compose — the whole desk on one box

```
deploy/mint-secrets.sh                                         # once: two WebHUD tokens, Grafana's password
export TRADECARD_UID=$(id -u) TRADECARD_GID=$(id -g)           # the containers write ../state as you
docker compose -f deploy/compose.yaml up -d --build            # WebHUD + Prometheus + node_exporter + Grafana
docker compose -f deploy/compose.yaml --profile paper up -d    # + the Kraken paper runner
docker compose -f deploy/compose.yaml --profile ib up -d       # + IB Gateway (IBC) and the IB paper runner
```

| Service | What | Reach it at |
|---|---|---|
| `webhud` | this image: card wire, the web app (`/`, `/signup`, `/app`), `/desk`, `/hud`, `/metrics` | `127.0.0.1:8787` |
| `kraken-paper` (profile `paper`) | `scripts/paper_kraken.py`, same image | — |
| `ib-gateway`, `ib-paper` (profile `ib`) | IB Gateway with IBC, paper login, read-only API; `scripts/paper_ib.py --transport socket` | — |
| `prometheus` | scrapes the WebHUD (read-only token) and node_exporter; 30 days kept | `127.0.0.1:9090` |
| `node-exporter` | host CPU, memory, filesystems, sensors | — |
| `grafana` | the TradeCard desk dashboard, provisioned; user `admin`, password in `deploy/secrets/grafana_admin` | `127.0.0.1:3000` |

- **One state directory.** The repo's `state/` (or `TRADECARD_STATE`) is `/data` in the WebHUD and every
  runner, and the WebHUD's database is `/data/approval.db`. The host's `trading kill` stops every
  container; `trading status` on the host reads the same journals. Prometheus and Grafana keep their own
  volumes. Set `TRADECARD_UID`/`TRADECARD_GID`, or the containers (uid 10001) cannot write your `state/`.
- **Paper only.** No service sets `EXECUTION_MODE`; the runners' PaperBroker simulates every fill; the
  gateway is fixed to `TRADING_MODE=paper` with `READ_ONLY_API=yes`. The autonomous daemon is not part of
  the stack. `tests/test_deploy_pins.py` holds these, and every image's digest, in place.
- **The desk page.** `/desk` serves `pwa/desk.html`, built on the host from the journals:
  `python scripts/build_desk_dash.py`. The WebHUD reads it through a read-only mount of `pwa/`, so a
  rebuild shows on the next load; until it exists, `/desk` says the page is not built yet.
- **Tokens.** The HUD and Prometheus hold `deploy/secrets/metrics_token` (read scope only); the card and
  the desk hold `deploy/secrets/webhud_token`. Both reach the WebHUD as files, never as flags.
- **The card.** Runners start without it. Add it with
  `KRAKEN_PAPER_ARGS="--interval 60 --require-card --card-attach"` (the WebHUD owns the port and the
  store). Known and unfixed: an attached runner releases an ACCEPTed order when the prompt's TTL runs
  out (90 s by default), not when the card answers.
- **IB.** `TWS_USERID` from your shell; the paper password in `deploy/secrets/ib_password` (mode 0644,
  the directory stays 0700). The gateway image is a community build, pinned by digest; it receives your
  login, so read it first or set `IB_GATEWAY_IMAGE` to one you build. `IB_HOST`/`IB_PAPER_PORT` reach the
  runner as environment, which `config/trading.yaml` overrides if it sets them.

Verified 2026-12-08 on this stack (paper, a scratch state directory): the default services start and
stay healthy; Prometheus scrapes the WebHUD and node_exporter; a sentinel written on the host appears in
`/metrics` and on the dashboard within one scrape; the Grafana password works and `admin:admin` does
not; the dashboard page asks no outside host for anything. Not verified there: the Kraken runner past
its pre-flight (the sandbox had no route to Kraken, and the runner refused to start without candles, as
it should) and the `ib` profile (the gateway image's registry was not reachable; its configuration was
validated with `docker compose config`).

## 5. The web app and its database

The WebHUD serves a web app beside the desk panel: a public site (`/`, `/platform`, `/security`, ...),
token unlock and onboarding (`/login`, `/signup`), and the desk itself under `/app` (Command centre,
Books, Trade desk, Analytics, Simulations, Execution, Data, Hardware, Settings). Its source is
`webhud/` (React, Vite, TypeScript); the image builds it in a Node stage and serves `webhud/dist`. Outside
Docker, build it once with `cd webhud && npm ci && npm run build`, or point `--web-app`
(`TRADECARD_WEB_APP`) at a build elsewhere. Until it is built, `/app` says how to build it and links `/desk`.

- **One list of pages.** `contracts/webhud_routes.v1.json` names all 48 pages, the module each sits in,
  the scope it needs (public, read, full) and every `/v1` route and atlas meter it reads. The server
  serves `index.html` for exactly those paths, and the app builds its router from the same file;
  `tests/test_webhud_routes.py` fails if the two drift, or if a page reads a route the WebHUD does not serve.
- **Read-only.** The trade desk shows the card's queue, the fingerprint and the signed bytes for
  comparison with the card's screen; the decision is a signature made on the card. The app's only
  writes are its own state: `PUT /v1/app/prefs`, `PUT`/`DELETE /v1/app/layouts/{id}` and
  `PUT /v1/app/onboarding/{step}`. Live mode, clearing a kill switch and placing an order stay with the
  human on the host.
- **The app database holds no trading fact.** Preferences, saved Command centre layouts and onboarding
  progress live in SQL through SQLAlchemy (`execution/webhud_store.py`), with versioned, checksummed
  migrations; a database written by a newer WebHUD, or a migration rewritten after it ran, is refused.
  By default it is `webhud.db` (SQLite) beside the approval database. For Postgres, set `--app-db-url`
  (`TRADECARD_APP_DB_URL=postgresql+psycopg://user@host:5432/db`, the `postgres` extra) and keep the
  password in a pgpass file (`PGPASSFILE`), never in the URL. Journals, the ledger, the kill-switch
  sentinels and the approval store stay in the state directory whichever database the app uses.
- **Compose with Postgres.** `deploy/compose.postgres.yaml` adds a pinned `postgres:17.6-alpine` on the
  compose network only (no published port) and points the WebHUD at it; `deploy/mint-secrets.sh` writes
  `appdb_password` and `appdb_pgpass`:

  ```
  docker compose -f deploy/compose.yaml -f deploy/compose.postgres.yaml up -d --build
  ```

- **Who the tab is.** `GET /v1/app/whoami` is public and answers only the scope a token opens (`full`,
  `read`, `none`, or `open` when the WebHUD runs without a token), so the app can route without a 401 in
  the console. `GET /v1/app/status` (full scope) lists the host checks onboarding walks through, each with
  how to fix it.

Verified 2026-12-10 on this image (paper, a scratch state directory, with the Postgres overlay): the
WebHUD and Postgres start healthy; `/signup`, `/app` and `/app/trade-desk` serve the built page and its
hashed assets; `/v1/app/status` reports the database as `postgresql · appdb:5432/webhud`, schema 1; a
preference written through `PUT /v1/app/prefs` reads back after the WebHUD container is recreated; the
legacy `/device` still answers the host readings as JSON beside the `/tradecard` page. In a browser (re-run 2026-12-11 on the rebuilt app, 48 pages, not on the image), all 48 pages at 375 and 1280 px
(with a token, and the public ones without) showed no sideways scroll, no console error and no text
under 12 px.

## Choosing among the three

| | pipx | Docker | systemd |
|---|---|---|---|
| Laptop, ad-hoc | ✓ | | |
| NAS / Synology / home server | | ✓ | |
| Small always-on Linux box | | ✓ | ✓ |
| Bundled RPi-class appliance (mfg allies) | | | ✓ |

The bundled-device path is what most non-technical customers will
use — the manufacturing allies pre-flash a small box with systemd + the
unit above, so the customer plugs USB and pairs a card, nothing else.

## Telemetry and the HUD

The WebHUD serves four read-only surfaces beside the card wire:

| Route | What | Auth |
|---|---|---|
| `GET /metrics` | Prometheus text: pending prompts, registered cards, the kill-switch sentinels (`HALTED`, `HALTED_PAPER`) and how long since each journal was written | read scope |
| `GET /v1/device` | This host's CPU, memory, storage, temperature and links, for the Port.os device card | read scope |
| `GET /hud` | Public shell that loads the Port.os page (`/v1/hud/page`) and keeps the token in the tab | shell public, page read scope |
| `GET /v1/bridge/prompts` | The queue as the card shows it, for the Port.os agent (`docs/PORTOS_BRIDGE.md`) | bridge scope |

The **read scope** opens with the full token or with a second, read-only `--metrics-token`
(`TRADECARD_METRICS_TOKEN`, or `--metrics-token-file`). That token opens nothing else: it cannot
register a card, read the queue or the desk, or answer a prompt. Give it to Prometheus and to a
wall-mounted HUD; keep the full token for the card and the desk. The **bridge scope** opens with the full
token or a third `--bridge-token` (`TRADECARD_BRIDGE_TOKEN[_FILE]`), which opens only `/v1/bridge/prompts`;
give it to the Port.os agent. This stack does not mint one yet. Host figures for Prometheus come from
node_exporter (`deploy/compose.yaml`), so the WebHUD's `/metrics` does not repeat them.

Every flag of `webhud` (also installed under its old name, `tradecard-shim`) also reads a `TRADECARD_*` variable, and both tokens read a file
(`--auth-token-file`, `--metrics-token-file`). Prefer either to `--auth-token`: a flag's value shows in
the process list. The image's entrypoint passes no flags for that reason.

## What the WebHUD needs and doesn't need

Needs:
- A writable directory for the SQLite database and the writeup JSON files.
- One TCP port (default 8787).
- An auth token (recommended in all cases; strictly required off-loopback).

Does not need:
- Broker API keys. The WebHUD never talks to a broker. The trading engine
  running elsewhere in the same box (or on the customer's laptop, on
  LAN) is what holds broker credentials.
- Outbound internet, unless firmware OTA delivery is enabled — and even
  then only to GitHub Releases (see the sigstore workflow).
- Root. Every install path above drops to an unprivileged user.
