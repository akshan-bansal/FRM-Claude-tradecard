# Port.os bridge (v1)

The bridge connects three parts that until now ran side by side without talking:

| Part | Where | What it holds |
|---|---|---|
| TradeCard WebHUD | `src/trading_live_claude/execution/approval_asgi.py` | The approval queue: the prompts the card is asked to sign |
| Port.os device agent | `OS-InvestmentIntelligenceDashboard/Port.os/agent` | The GenMachine device's own API, tokens and screens |
| Contract | `contracts/portos_bridge.v1.json` | The one description both sides are tested against |

v1 is **read-only**. The device sees the queue as the card shows it and can check the card's screen
against it. It cannot answer, hold, cancel or publish a prompt, and no route it can reach changes trading
state. The card's ACCEPT, a signature made on the card, is still the only approval.

## What flows

```
 card screen ──(person or camera reads it)──► agent  POST /v1/bridge/check   (viewer token)
                                                │
 agent  GET /v1/bridge/prompts (viewer token) ──┤  WebHUDClient, bridge token, no redirects
                                                ▼
                         WebHUD  GET /v1/bridge/prompts   (bridge token or full token)
                                                │
                         the pending queue, cut from the bytes the card signs
```

The WebHUD builds each view from the prompt's signed string (`broker|action|symbol|shares|entry|notional|
account|intent_id|nonce`), the same string the firmware parses for its screen. The view keeps the six screen
fields and the account exactly as signed (`entry` with four decimals, `notional` with two), the fingerprint,
the mode and the times. It drops the canonical string, the nonce, the thesis, the writeup reference, the stop,
the target, the risk figures and the strategy. A prompt whose signed string does not split into nine fields
is listed by id under `unrenderable`, since the card could not show it either.

## Tokens

| Token | Opens | Held by |
|---|---|---|
| full (`--auth-token`) | everything | the card, the desk |
| metrics (`--metrics-token`) | `/metrics`, `/v1/device`, `/v1/hud/page` | Prometheus, a wall HUD |
| bridge (`--bridge-token`) | `/v1/bridge/prompts` | the Port.os agent |

Each narrow token opens nothing outside its row: the bridge token is refused on the queue's full route,
the desk, the card routes and the metrics routes, and the metrics token is refused on the bridge. The WebHUD's
CLI refuses a bridge token equal to either of the others. Like the others it reads a file
(`--bridge-token-file`) or `TRADECARD_BRIDGE_TOKEN[_FILE]`; prefer those to the flag, whose value shows in
the process list. `deploy/compose.yaml` does not mint or pass one yet, so a stack without the agent is
unchanged.

The agent reads the WebHUD's URL from `--webhud-url` or `PORTOS_WEBHUD_URL` and the bridge token from
`PORTOS_WEBHUD_TOKEN` or `--webhud-token-file` (`PORTOS_WEBHUD_TOKEN_FILE`). On the device both go in
`/etc/portos/agent.env`, which the unit already loads. It speaks plain HTTP only to this machine
(127.0.0.1, ::1, localhost) and https anywhere else, never follows a redirect, and refuses a response
with an unknown version or a missing or extra field.

## Running it

```
# the WebHUD, with the agent's own token
webhud --auth-token-file secrets/webhud_token --bridge-token-file secrets/bridge_token

# the agent, pointed at it
PORTOS_WEBHUD_URL=http://127.0.0.1:8787 PORTOS_WEBHUD_TOKEN_FILE=secrets/bridge_token \
  python -m portos_agent serve --test-secret

# one-shot, from a shell on the device
python -m portos_agent bridge prompts --webhud-url http://127.0.0.1:8787 --webhud-token-file secrets/bridge_token
python -m portos_agent bridge check --webhud-url http://127.0.0.1:8787 --webhud-token-file secrets/bridge_token \
  --broker kraken --action Buy --symbol XBTCAD --shares 0.015sh --entry @98250.0000 --notional '$1473.75'
```

`bridge check` exits 0 when a queued prompt shows those figures, 1 when none does, and 2 when the WebHUD
cannot be read. Values can be typed as the card writes them (`0.015sh`, `@98,250`, `$1,473.75`). Two
queued prompts with the same figures both match; the fingerprint from the desk panel tells them apart.

## Tests

- `tests/test_portos_bridge.py` (trading repo): the model against the contract, the view against the
  signed bytes, paging, unrenderable prompts, every token's scope, the CLI, and the agent's own client and
  card check against the real WebHUD on a socket.
- `agent/tests/test_bridge.py` (Port.os agent): the contract field lists, the strict parser, the URL
  rules, a refused redirect that never reaches its target, paging, the card check, the agent's routes and
  the CLI's exit codes. The contract check skips when the agent is copied out of this repository.
- CI runs both (`.github/workflows/test.yml`). The agent's floor is Python 3.9; CI runs it on 3.13, so
  keep its code to 3.9 syntax.

## Not in v1

- **Writes.** Hold, cancel or halt from the device. Each needs its own scoped token, a new `LedgerEvent`
  in `audit/ledger.py` before any code, and a decision on whether a device may stop money. A paper halt
  stays paper (CLAUDE.md).
- **Unified telemetry.** The WebHUD's `/v1/device` and the agent's `/v1/metrics` describe their own hosts
  separately.
- **Unified tokens.** The WebHUD's bearer tokens and the agent's `gm1` tokens stay separate systems.
- **A card that reports its own screen.** The check needs a reading typed in or captured by a camera;
  the firmware does not send what it displays.
- **EmergentExtraction.** Its code was not available to this session, so no adapter was written. It should
  consume `contracts/portos_bridge.v1.json` as the agent does, through the bridge token, and add nothing
  that writes.
