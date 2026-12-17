# Engine wiring: paper and money, layer by layer

A paper run is only worth practising if it rehearses the session that will actually trade. Every runner now
goes through one builder, `monitor/session.py`, and differs from its counterpart only where it has to.

| | Paper | Money |
|---|---|---|
| Kraken | `trading paper --venue kraken`, `scripts/paper_kraken.py` | `trading live --venue kraken` |
| IB (equities, futures) | `trading paper --venue ib`, `trading signal --paper`, `scripts/paper_ib.py` | `trading live --venue ib` |
| Daemon (`autonomous_venue`: ib or kraken) | `AUTONOMOUS_ACCOUNT=paper` | `AUTONOMOUS_ACCOUNT=live`, after 14 days on paper |

The daemon (AQO) may not trade money until it has rehearsed: a live AQO session refuses to start until the `autonomous`
ledger stream shows 14 days of paper runs whose plan fingerprint matches the live plan's (`AQO.paper_record`, checked
in `check_money_ready`). Paper is `AUTONOMOUS_ACCOUNT=paper`, or `practice` on IB: a money session's `SESSION_PLAN`
records the login `check_money_ready` verified as `account_environment`, and a DU login is practice.
`trading autonomous status` shows the count.

## How to check it

```bash
trading doctor
```

`trading doctor` shows what each layer has and lacks, reporting a secret as set or missing, never its value.

```bash
trading audit query session-plans
```

`session-plans` lists each session's settings fingerprint. A money session should match the paper sessions
behind it. The fingerprint leaves out only what has to differ.

```bash
trading audit query fill-quality
```

`fill-quality` measures what fills cost per stream, in basis points against the price the gate decided on. Set
`paper_costs` in `config/trading.yaml` to what it measures.

`tests/test_session.py` compares paper and money plans for every venue and moves every knob, so a setting that
reaches one and not the other fails there.

## Layer by layer

| Layer | Same in both | What differs, and why |
|---|---|---|
| Settings | Every knob in `config/trading.yaml`, resolved into one `SessionPlan`. A flag overrides one for a run, with the same flags on `trading paper` and `trading live`. | Nothing. |
| Data | `MarketData` over the venue's own adapter, same pre-flight check, same stale-quote guard, every price in CAD. | Nothing. |
| Strategy | Same book: `--strategy-map` or `strategy_map`, Kraken's sleeve with its parameters, `--params` for walk-forward or calibrated ones. The running parameters are in the plan's fingerprint. | Nothing. |
| Exits and adds | Profit lock, candle exit, overbought exit, oversold add, each with its exempt list. Warm-up cadence. A stop by `state/STOP` or a signal. | Necessary: paper can close its book on stop (`flatten_on_exit`). A money session never closes itself. |
| Sizing | `PositionSizer`, `risk_pct_per_trade`, `risk_model`, `heat_aggregation`, joint sizing of a poll's entries, Kraken's own lot rules. The forward-read shadow (`forward_read_shadow`), when set, logs a `SIZING_READ` beside each entry and changes no size; its row is never strict, since it acts on nothing. | Nothing in the code. Results depend on account size, so set `paper_starting_equity` to what you plan to trade. |
| Intel | Overlay on whenever the key is set, refreshed off the poll path. Same thesis trims, allocator per venue and persistence gate. | Nothing. |
| Risk gates | `Router.limits_from(settings)`, kill-switch, reducing-order exemption, heat, size caps, the per-name volatility cap, the cost floor, basket, spectral VaR, card. | Daily budget belongs to the daemon, and its rehearsal runs it too. Card cannot wrap the daemon: no human is in that loop. |
| Execution | One Router, market orders, the in-flight guard. | Necessary: a real broker, or `PaperBroker` simulating fills against the same quotes. See the known gaps below. |
| Equity and halts | Same journal columns, same `KillSwitch.evaluate`, a manual stop keeps its reason, a human clear restarts the measure. | Necessary: a paper account starts fresh each session, a real one reads its peak back from `state/live_equity.csv`. |
| Audit | Same ledger events, `SESSION_PLAN`, recon, and every factor behind an order's size. | Necessary: money sessions have their own stream, and a failed ledger write stops the order. Paper's only logs it. |
| Alerts | One emitter, labelled with the session, so a phone alert shows whether real money moved. | Nothing. |
| Before real money | | Necessary: `EXECUTION_MODE=live`, the typed phrase, a token whose environment matches, venue keys, and on Kraken `--allow-screened` for the paper-only sleeve. |

## Paper costs

Paper fills cross the spread: a buy pays the ask and a sell the bid, plus slippage, plus the venue's fees. The fees
come from `execution/venue_costs.py`, the same model the cost floor reads. The slippage is an assumption until
`fill-quality` has real fills to compare with:

| Venue | Commission | Slippage |
|---|---|---|
| Kraken | 26 bps taker | 5 bps |
| IB | $0.005 per share, $1.00 minimum, capped at 1% of value | 5 bps |

## Known gaps a rehearsal does not cover

- **Order types.** Everything is a market order, in both modes. Scoped in `NEXT_SESSION.md` section 14.
- **Fill mechanics.** Paper fills instantly and in full. Real orders can part-fill, lag, or be refused for buying
  power, or on Kraken for minimum order size.
- **Currency.** Decided: CAD. Every runner reads quotes, candles, positions and equity in CAD at the Bank of Canada's
  daily rate (`brokers/fx.py`), so sizing and every gate compare like with like. What that leaves:
  - The rate is a daily one. A big intraday move in the currency is not in the gates until the next rate.
  - Names still say USD where the money is now CAD: `min_ticket_usd`, `daily_max_notional_usd`, and the card's `notional_usd`,
    which the card signs. Changing the wire form needs a spec version, so it stays for now.
  - Flat and per-share fees in `venue_costs.py` are read as CAD. IB's per-share fee is really USD.
  - `venues.py` calls `.L` GBP, while London prices usually arrive in pence, and an unknown suffix reads as a US listing. Check
    a symbol's price and currency before trading one for the first time.
  - An alert for `SOL/USD` shows a CAD price, and says so.
- **Whole units.** Kraken sizes in its own lots. IB is whole shares in both modes, so the size of the
  account decides what can trade there.
- **Two halts.** A simulated book's drawdown trips `state/HALTED_PAPER` and stops paper. Money stops for it only when a
  human says `trading kill --from-paper --confirm "HALT MONEY"`. `trading kill` still stops everything.
- **IB practice.** `practice` means IB's paper login (DU accounts). The login decides the account, and a money session
  refuses to start when it does not match what was asked for. Kraken has no practice account.
- **`trading live`'s last lines.** The rule against setting a live execution mode in tests means no test enters the
  command itself. It is now a thin call into the code paper runs through, but do a supervised first run.

## Environment keys

| Key | Layer | Needed for |
|---|---|---|
| `TOKEN_ENCRYPTION_KEY` | Data | IB connector tokens |
| `KRAKEN_API_KEY`, `KRAKEN_API_SECRET` | Execution | Kraken money. Paper needs none. |
| IB | Data | No key: log in to TWS / IB Gateway, or to Client Portal in a browser. `ib_access` picks which per region |
| `WORLDMONITOR_API_KEY` | Intel | Overlay and thesis trims, every runner |
| `ANTHROPIC_API_KEY` | Intel | Held agent layer only, not trading |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Alerts | Phone alerts |
| `SMTP_HOST`, `SMTP_USER`, `SMTP_PASS`, `ALERT_EMAIL_TO` | Alerts | Email alerts, optional |
