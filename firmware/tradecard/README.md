# TradeCard firmware (ESP32-S3)

Skeleton firmware for the approval card. Speaks the same REST protocol as
`scripts/approval_card_sim.py`.

## Product profile (what this skeleton targets)

- **Display**: Nokia-5110-class B&W pixel LCD (PCD8544, 84×48 px). SPI + D/C.
- **Input**: 5-key D-pad — UP / DOWN / LEFT / RIGHT + circular CENTER button.
  - `RIGHT` = **ACCEPT**, `LEFT` = **DECLINE**, `CENTER` = detail view (TODO).
  - `UP` / `DOWN` scroll the **passbook** when no live prompt is on screen.
- **Passbook**: persistent ring buffer (32 entries) of recent verdicts,
  saved to NVS. The card behaves like a printed savings passbook — you can
  flip through the last N trades any time.
- **Broker awareness**: prompts carry a `broker` field (`ib` / `kraken` /
  `questrade`). It is displayed and signed, so a MITM cannot silently
  redirect the order between brokerages. Canadian users typically pair
  Interactive Brokers (equities/options/futures) with Kraken (crypto);
  Questrade stays supported for the existing router.
- **Real-time intel**: prompts carry a short `thesis` string sourced from
  the VS investment engine so the tap-to-approve moment shows *why* the
  algorithm wants the trade, not just *what*.

## What's here

| File | Purpose |
|---|---|
| `main/main.c` | Wi-Fi bring-up, Ed25519 keys (NVS), passbook, PCD8544 driver, text rendering, 5-key input, long-poll, sign + respond |
| `main/font5x7.h` | 5×7 column-major bitmap font, ASCII 0x20–0x7E (475 bytes of `.rodata`) |
| `main/Kconfig.projbuild` | menuconfig entries for SSID / PSK / WebHUD URL / WebHUD token / card_id |
| `main/CMakeLists.txt` | Component deps: `esp_http_client`, `json`, `libsodium`, `driver`, `nvs_flash` |
| `main/idf_component.yml` | Pins ESP-IDF v5.2.3 and declares libsodium (exact version lands in `dependencies.lock`) |
| `sdkconfig.defaults` | Target esp32s3, 8MB flash, TLS via mbedTLS |
| `CMakeLists.txt` | Top-level project file |

## Build

ESP-IDF is pinned to **v5.2.3** in `main/idf_component.yml` (`idf: "==5.2.3"`); a build on any other
IDF stops at dependency resolution. libsodium is declared there too, so `idf.py add-dependency` is no
longer needed. The first build resolves it and writes `dependencies.lock` with the exact libsodium
version and hash: **commit that file**, it is the libsodium pin.

In the pinned container (no local IDF install needed; the digest is the multi-arch index of
`espressif/idf:v5.2.3`):

```
cd firmware/tradecard
docker run --rm -it -v "$PWD":/project -w /project \
  espressif/idf:v5.2.3@sha256:9886a69e279a9fad56f9637dc8087aa745d497d6ba7358dce8c2bcd5ce53b79a \
  sh -c 'idf.py set-target esp32s3 && idf.py build'
```

Or with a local v5.2.3 install:

```
. $IDF_PATH/export.sh                  # or export.ps1 on Windows
cd firmware/tradecard
idf.py set-target esp32s3
idf.py menuconfig                      # fill in "TradeCard" menu
idf.py build flash monitor
```

## Wire-up

| Signal | Pin | Notes |
|---|---|---|
| UP | GPIO4 | active-low, internal pull-up |
| DOWN | GPIO5 | active-low, internal pull-up |
| LEFT (DECLINE) | GPIO6 | active-low, internal pull-up |
| RIGHT (ACCEPT) | GPIO7 | active-low, internal pull-up |
| CENTER | GPIO8 | active-low, internal pull-up |
| LCD MOSI | GPIO11 | SPI2 |
| LCD SCLK | GPIO12 | SPI2 |
| LCD CE | GPIO10 | chip-select |
| LCD D/C | GPIO9 | data/command select |
| LCD RST | GPIO13 | reset |
| LCD BL | GPIO14 | backlight (active-high) |
| Secure element (opt) | I²C0 | move `g_sk` to ATECC608A when you add one |

## Protocol contract (must match `src/trading_live_claude/execution/approval.py`)

- Auth: every `/v1` call carries `Authorization: Bearer <token>` — set
  `TRADECARD_SHIM_TOKEN` in menuconfig to the token the WebHUD prints at startup.
  Without it the default WebHUD answers 401 to register, poll and respond.
- Register: `POST /v1/card/register` with `{card_id, pubkey_pem}` — Ed25519 SPKI PEM.
- Poll: `GET /v1/intents/pending?limit=16[&since=<cursor>]` → `{prompts: [Prompt], cursor, more}`
  (SPEC 1.1). Send back the last `cursor` and only prompts published since come back; `more` means
  `limit` held some back, so poll again at once. No cursor, or one from a restarted or recreated
  store, gets the whole queue a page at a time. A 1.0 WebHUD ignores both parameters and sends no
  cursor, and the card then reads the whole queue every poll, as before.
  The card names itself with `X-Card-Id: <card_id>`; the WebHUD records the first fetch of each prompt by a
  registered card as `INTENT_DISPLAYED` (added 2026-12-09, not compiled: run `idf.py build`). The desk panel sends
  no `X-Card-Id`, so its fetches record nothing.
- Sign: exactly the `canonical` string field of the prompt, as bytes.
  Canonical order is `broker|action|symbol|shares|entry|notional|account|intent_id|nonce`;
  `shares` is `12` for whole quantities and e.g. `0.05` for fractional crypto.
- **Display only what is signed.** Order details (broker, action, symbol, shares,
  notional) are parsed from `canonical`, never from the prompt's separate JSON
  fields, and the card refuses to sign unless `canonical` has exactly nine
  non-empty fields and its `intent_id` matches the prompt's. `thesis` is shown as
  unsigned context. The countdown is `expires_at − issued_at`, minus a small
  network margin.
- Respond: `POST /v1/intents/{id}/response` with
  `{decision: "ACCEPT"|"DECLINE", card_id, signature: base64(ed25519_sig)}`.

The WebHUD rejects unknown cards, bad signatures, expired intents, and replays.

## Screen layout (14 columns x 6 rows)

The panel is 84x48 with a 5x7 font on a 6px advance, so every screen is a
14-column grid. `lcd_puts` paints into `s_fb`; `lcd_puts_inv` renders a row
inverted, which is the only emphasis a 1-bit panel offers.

**Prompt** — rows 0-4 are drawn *only* from the parsed `canonical`, one signed
value per row. They each get their own row deliberately: a combined
`$notional @entry` line overflows 14 columns on anything priced like BTC, and a
silently clipped price is what WYSIWYS exists to prevent. Any string that still
cannot fit has its last character replaced with `~`, so a truncated value never
reads as the whole one.

```
+--------------+
|paper     118s|   inverse: broker + countdown
|Buy LINK/USD  |   action + symbol
|15.11713215sh |   shares
|@12.2342      |   entry
|$184.95       |   notional
|L=NO     R=OK |   inverse: key legend (alternates with the thesis)
+--------------+
```

Row 5 alternates every three seconds between the key legend and the `thesis`,
which is unsigned context and usually wider than the panel, so it pans one
step at a time. The countdown ticks against a fixed deadline, so no keypress
can extend the window the WebHUD granted.

Non-ASCII bytes render as `?`. A thesis carrying a UTF-8 em dash therefore
shows three of them — the VS engine emits one today, so prefer ASCII
punctuation in the `<=140` char thesis.

## Passbook layout on the LCD

```
== Passbook ==
A ib     BUY XIC.TO 12sh $372
D kraken SELL BTCUSD 0.05 $2100
A ib     BUY AAPL 5sh $920
X quest  BUY VFV.TO 4sh $520
UP/DN scroll
```

`A` = accepted, `D` = declined, `X` = expired, `R` = refused (malformed canonical). Broker column tells you at
a glance which brokerage the trade went to.

## What this skeleton is NOT

- **Not compiled.** No ESP-IDF toolchain has been run against this tree yet,
  so everything here is source-level only. Run `idf.py build` before trusting
  any of it. The font table and the screen layouts were checked by porting
  `lcd_puts_ex` / `fit` to a host harness and rendering real canonical strings.
- Not TLS-pinned. Add `esp_transport_ssl_set_client_cert_data` and pin the
  WebHUD's cert if the card ever crosses an untrusted network.
- Not power-managed. Real card needs `esp_pm_lock` and deep-sleep between
  polls to hit a card-form-factor battery budget.
- One keep-alive connection to the WebHUD (`g_http` in `main.c`), rebuilt after a
  transport error or 4 s idle, under the WebHUD's 5 s keep-alive timeout. Deep
  sleep between polls would drop it every time; the idle rule then reconnects,
  so weigh the battery saving against a handshake per poll.
- Not tamper-hardened. Storing `g_sk` in NVS is fine for breadboard; move
  it to ATECC608A or the ESP32-S3 DS peripheral for production.
- Center-button detail view is not yet implemented (renders the same
  screen; hook it up to fetch `intel_ref` from the WebHUD and paginate the
  thesis).

## End-to-end without silicon

Use `scripts/approval_card_sim.py` — it speaks the same protocol, now with
broker + thesis rendering. Post an intent with a broker choice:

```
curl -X POST http://127.0.0.1:8787/v1/intents \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"XIC.TO","action":"Buy","shares":12,"entry":31.05,
       "stop":30.40,"target":32.10,"strategy":"vs_engine_v3",
       "risk_dollars":7.80,"account_number":"paper-001",
       "broker":"ib","thesis":"BoC pause + oil down; TSX cyclicals lag",
       "ttl_seconds":90}'
```
