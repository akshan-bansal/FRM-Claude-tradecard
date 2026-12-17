# Port.os device agent

The service that runs on the GenMachine Ren 13-i4 and backs the Port.os apps. It serves:

- **the management API**: 20 routes for status, sensors, alerts, apps, settings, process control,
  network, logs, diagnostics, models, voice and system actions
- **live sensor ingestion**: `POST /v1/sensors/readings`, with per-sensor anomaly detection and
  alert levels with hysteresis
- **the decision logic**: `POST /v1/logic/<name>`, the 11 functions the apps use, so the test suite
  can check them over HTTP
- **two trained classifiers**: `triage_alert` (URGENT / WARNING / INFO) and `classify_intent`, trained
  across ten sectors in [../training](../training/README.md) and shipped as JSON in `portos_agent/models/`

It uses only the Python standard library (3.9+), so it installs on the device with nothing else.

## Run it

```bash
cd agent
python -m portos_agent serve --test-secret
```

The agent listens on `http://127.0.0.1:8700` and keeps settings and the app registry in `./state`.
`--test-secret` uses the public test signing secret. That is fine on your own machine and wrong anywhere else.

Mint a token and call it:

```bash
python -m portos_agent token --scope admin --test-secret
```

```bash
curl -H "Authorization: Bearer <token>" http://127.0.0.1:8700/v1/status
```

## Three ways a request can run

| Mode | How | State changes | External commands |
|---|---|---|---|
| Dry run | header `X-GenMachine-Dry-Run: 1` | none, answers with a plan | none |
| Simulate | agent started without `--actuate` (default) | yes | logged, not run |
| Actuate | agent started with `--actuate` | yes | run as configured |

External commands are the integration points with the device: reboot, OTA updates, app install and
removal, the process (PLC) driver and the speaker. Each is an argv list in a JSON file passed with
`--commands` (see [commands.example.json](commands.example.json)). The agent ships with only
`systemctl reboot`. An action with no command configured answers **501**.
The scripts the example file names are in [scripts/](scripts/README.md): `install-app`, `remove-app`,
`apply-ota`, `plc-command` and `say`. They verify signed packages, switch versions atomically, and
refuse until configured. The PLC driver is a stub with a documented interface, so no command reaches
a machine until you add a driver for your controller.

`--actuate` refuses to start with `--test-secret`.

## Checks, in order

`404` unknown path → `405` wrong method → `401` missing, malformed, forged or expired token →
`403` scope too low → `400` invalid body. Then policy answers can follow, such as `409 downgrade_blocked`,
`507 insufficient_storage`, `409 guard_open` or `403 forbidden` from the process state machine.

Scopes: `viewer` reads, `operator` runs the line, acks alerts and runs diagnostics, `admin` changes
settings, apps and the system. For process control an admin acts as maintenance, which is the only
role that can reset an e-stop.

## Test it

```bash
cd agent
python -m pytest -q
```

Then run the contract suite against a live agent. Logic, sensors, process control and the management
API run over HTTP; speech, vision and LLM tests skip until their tools and recordings are on the device:

```bash
python -m portos_agent serve --test-secret --quiet
```

```bash
cd ../genmachine-tests
python runner.py --backend device --realm 2 --realm 3 --realm 5
```

## Deploy on the device

1. Build a release bundle with `python tools/make_bundle.py release out/ --key <private key>` and install it
   in the release layout described in [scripts/README.md](scripts/README.md#device-layout-and-install), so
   `apply-ota` can update it later. `/opt/portos/venv` and `/opt/portos/bin` are symlinks into the live release.
2. Create a `portos` system user, and `/etc/portos/agent.env` (root only) with `GENM_TOKEN_SECRET=<long random string>`.
3. Copy `commands.example.json` to `/etc/portos/commands.json`, and `scripts/scripts.example.json` to
   `/etc/portos/scripts.json`. Fill in the repository and update URLs and the PLC driver.
4. Install [genmachine-agent.service](genmachine-agent.service) and enable it. Install
   [scripts/50-portos.rules](scripts/50-portos.rules) so the `portos` user may reboot and restart only
   `genmachine-app-*` units and the agent.

The unit binds to `127.0.0.1`. To reach the agent over the plant network, put it behind a reverse proxy
with TLS. Tokens are bearer secrets, and plain HTTP on a shared LAN exposes them.

**Safety.** `POST /v1/process/command` with `estop` is a software stop request. It does not replace the
machine's hard-wired emergency stop circuit.

## TradeCard bridge (optional, read-only)

Point the agent at the trading repository's WebHUD and it shows the card's queue to viewers:
`GET /v1/bridge/prompts` lists pending prompts as the card shows them, and `POST /v1/bridge/check` takes
what the card's screen reads (`broker`, `action`, `symbol`, `shares`, `entry`, `notional`, optionally
`fingerprint` and `account`) and says whether a queued prompt matches. Neither answers a prompt.

Add `PORTOS_WEBHUD_URL=http://127.0.0.1:8787` and `PORTOS_WEBHUD_TOKEN=<the WebHUD's bridge token>` to
`/etc/portos/agent.env`. Use the WebHUD's `--bridge-token`, never its full token: the bridge token opens the
queue view and nothing else. Plain http is allowed only to this machine; use https or a local tunnel
otherwise. `python -m portos_agent bridge prompts|check` does the same from a shell. Contract and
security model: `docs/PORTOS_BRIDGE.md` and `contracts/portos_bridge.v1.json` in the trading repository.

## Layout

```
portos_agent/
  contract.py   scopes, apps, sensor ranges, process rules, settings schema and defaults
  logic/        intent routing, zone rules, sensor validation and anomaly detection, process,
                failover, app store policy, settings validation, diagnostics command filter
  state.py      settings and app registry (persisted), process state, sensors, alerts
  system.py     metrics, network links, journal, read-only diagnostics, the gated actuator
  server.py     routing, auth, dry run, handlers
  bridge.py     read-only client for the TradeCard WebHUD's bridge (contract v1)
  card_check.py compares what the card's screen shows with the WebHUD's queue
scripts/        device scripts behind commands.example.json, their config example and polkit rule
tools/          make_bundle.py: builds signed app packages and agent releases (build machine)
tests/          agent behaviour (dry run, actuation, persistence, live alerts) and the device scripts
```
