# Influential-buyer alerts — scope

**Status:** drafted 2026-12-16. **Phase 0 built 2026-12-16** (see section 11); everything else below is
specification only. Against the code on `claude/nifty-hopper-ddlhxx`.

**What this is:** a design for one more alert layer. It watches **public disclosures of purchases made by
people in positions of influence** (legislators and senior officials, industry players and company insiders, and
multinational corporations acting as investors) in the economies the desk can reach through Interactive Brokers, and pushes a plain,
sourced notification when a purchase lands in a symbol the desk can trade or holds.

**What this is not:** a signal that trades. Nothing here places an order, raises a size, or opens a
position, and nothing here feeds the Router, the gates, `intel/overlay.py` or any strategy. It is the same
standing as `live-signal-monitor`: alerts only, never orders. Every claim in an alert is *an observation of a
filing*, never a recommendation (the framing `intel/vs_engine.py` already enforces). See §8.

**Not verified:** every disclosure regime, filing lag and data format named in §3 comes from general
knowledge, not from a live check. The cloud session's network does not allow `sec.gov` or any regulator
host, so none was fetched. Each row is a hypothesis to confirm against the regulator's own documentation
before its adapter is written.

---

## 1. Why it fits, and what it must not become

The desk already has an intel layer (`intel/`, `news/`) that turns outside information into a de-risk
scalar and a push notification (`intel/notification.py` → `monitor/alerter.py`). Disclosures of influential
purchases are another outside information source with a different shape: sparse, dated, named, and
**late**. A purchase is public only when it is filed, days to weeks after it happened, and a filing says
nothing about *why*.

Two failure modes shape the whole design:

1. **Lookahead.** The trade date is not knowable on the trade date. Only the **filing date** is. Anything
   that joins on trade date would pretend the desk could have seen the purchase when it happened. This is
   the same trap `events.py` avoids by bucketing on `ingestedAt` rather than `occurredAt`.
2. **Attribution.** A wrong name on a real filing, or a right name on the wrong company, is a published
   error about a named person. Every alert therefore carries the filing identifier and link, and a record
   is dropped rather than guessed when the filer or the symbol cannot be resolved.

## 2. Scope by economy — what "we have access to" means

The desk's reach is the set of listings `venues.py` knows and `brokers/ib_access.py` can route
(`REGIONS`: north_america, europe, asia_pacific, futures). The alert layer inherits that set and does not
widen it.

| IB region | Venue (`venues.py`) | Currency | In scope |
|---|---|---|---|
| north_america | US (SMART) | USD | yes |
| north_america | TSX, TSXV | CAD | yes |
| europe | LSE | GBP | yes |
| asia_pacific | ASX | AUD | yes |
| asia_pacific | TSEJ (Tokyo) | JPY | yes |
| asia_pacific | SEHK (Hong Kong) | HKD | yes |
| futures | `/…` symbols | — | **no** — no issuer, so no insider |
| crypto (Kraken) | `CRYPTO` | — | **no** — `desk_policy.py` keeps crypto off IB, and a holder register does not exist |

A disclosure maps to the desk only through `venues.venue_for(symbol)`. A filing whose issuer cannot be
resolved to a desk symbol is **logged as unmapped and not alerted**; it is never force-matched. Beyond
that, §6 narrows alerts to symbols the desk holds or has in its universe.

## 3. Disclosure regimes per economy (to verify before build)

Lags are indicative. Machine-readability is the main unknown and decides each adapter's cost.

| Economy | People covered | Likely source | Indicative lag | Machine-readable? |
|---|---|---|---|---|
| US | Directors, officers, 10% holders (Form 4); 5% holders (13D/G) | SEC EDGAR | ~2 business days | yes (EDGAR already used by `data/fundamentals_edgar.py`) |
| US | Members of Congress (periodic transaction reports) | House and Senate disclosure sites | up to ~45 days | partly; amounts are **ranges**, not exact |
| Canada | Insiders of reporting issuers | SEDI | ~5 days | unclear; no documented API |
| Canada | Federal officials | ethics-commissioner public registry | periodic | summary, not a trade feed |
| UK | Persons discharging managerial responsibility | RNS / FCA storage mechanism | ~3 business days | feed exists; format to confirm |
| UK | MPs | Register of Members' Financial Interests | ~4 weeks | holdings above a threshold, not trades |
| Australia | Directors | ASX Appendix 3Y | ~5 business days | PDF-heavy |
| Australia | MPs | Register of Members' Interests | periodic | holdings, not trades |
| Japan | Officers and large holders | EDINET | days to weeks | API exists |
| Hong Kong | Directors and substantial holders | HKEX disclosure of interests | ~3 business days | HTML |

Tier C (corporations as investors) rides on the substantial-holder regimes, which exist in most of these
economies. Indicative, all to verify:

| Economy | Corporate-holder disclosure | Threshold and lag |
|---|---|---|
| US | 13D/G beneficial-ownership filings; 13F institutional holdings | 5% stake, days; 13F quarterly, ~45 days after quarter end |
| Canada | early-warning reports | 10% stake, prompt |
| UK | major shareholding notifications (TR-1) | 3% stake, prompt |
| Australia | substantial-holder notices (Form 603) | 5% stake, prompt |
| Japan | large-shareholding reports | 5% stake, days |
| Hong Kong | substantial-shareholder disclosure of interests | 5% stake, days |

Honest consequence for Tier C: a stake notice only fires **when a threshold is crossed**, so a
corporation buying 2% of a company is invisible. 13F is the only broad corporate-holder view, and it is
quarterly and late, so it can report a holding change but never a purchase date. Both are weaker than a
Form 4, and the alert says so.

Honest consequence: **corporate-insider coverage is real in every economy; legislator coverage is real in
the US only**, and elsewhere it is holdings snapshots, which cannot say *when* someone bought. The
design treats those as a separate, weaker event type (`HOLDING_CHANGE`, not `PURCHASE`) and alerts on them
only when a holding appears or grows between two published registers.

## 4. Who counts as "an actor of influence"

Decided 2026-12-16 by the operator: **legislators and officials, industry players and insiders, and
multinational corporations.** All three are in scope. Tiers A and B are a **watchlist**, not a heuristic.
Tier C is the opposite: it has **no watchlist**, and is defined by what a filing shows (see below).

- **Tier A, officials.** Legislators, ministers, central-bank and regulator officials, and any other
  individuals the operator chooses. One row each: name, jurisdiction, role, and the regime's filer
  identifier once resolved.
- **Tier B, insiders and industry players.** Two parts. *Insiders by role*: directors, officers and 10%+
  holders of any issuer already in the desk universe; no names needed, the filing carries the role.
  *Industry players by name*: senior executives and founders of the operator's named companies or
  sectors, alerted when they buy a **different** issuer than their own (a cross-company purchase is a
  different fact from an insider buying their employer, and the alert says which).
- **Tier C, corporate holders (decided 2026-12-16).** **Any** corporate holder that crosses a
  disclosure threshold in a desk symbol: a substantial-holder notice, a 5%-plus filing, or a quarterly
  institutional holdings report. There is no list of corporations to maintain; the filing names the
  filer. A corporation's purchase of **its own shares (a buyback) is not in scope**: it is a different
  event with a different record, and it would swamp the layer.
  - **The filer is labelled by class, because "corporate holder" is not one thing.** Strategic
    corporations, asset managers and funds, banks and brokers, and sovereign or state-linked funds all
    cross thresholds, for different reasons. An index or asset manager crossing 5% is routine
    mechanics; a strategic corporation doing so is news. The class is read from what the filing states
    (form type, filer category) and shown in the alert; where a filing does not state it, the class is
    `unclassified`, never inferred from the name.
  - **Direction.** An upward crossing is a purchase and alerts. A downward crossing is a sale and is
    recorded as context only, like every other sale in v1.
  - **Noise is bounded by the symbol gate, not by a list.** Only symbols the desk holds or has in its
    universe (§6) can alert. A per-class mute and a repeat window (§6) cover the remainder.

The Tier A and B watchlist lives in `config/influencers.yaml` (per-machine, gitignored, like
`trading.yaml`), with a committed `config/influencers.example.yaml`. No removals from it without the
operator's say, matching the repo rule for symbols and strategies.

## 5. Pipeline

```
regime adapter (httpx + hishel)  →  Disclosure (pydantic v2)  →  resolve filer + symbol
   →  dedupe + store (state/)    →  alert policy             →  intel/notification.py  →  Alerter.send
```

- **Module:** `src/trading_live_claude/intel/disclosures/` — one small adapter per regime behind a common
  `DisclosureSource` protocol; one `Disclosure` model; one resolver; one store.
- **Filer identity (Tier C).** With no watchlist, the alert reports the filer **exactly as the filing
  names it**, with the filing's own identifier. A corporate group files under many names (parent,
  subsidiaries, funds); the layer does not assert that two filers are the same group unless a filing
  states the relationship. Where a filing names a parent, the alert shows it as "filed by X, on behalf of
  Y" in the filing's words. A guessed roll-up is a published error about a company, so there is none.
  Two filings by related filers can therefore appear as two alerts, which is the safe failure.
- **`Disclosure` fields:** `regime`, `filing_id`, `filing_url`, `filer_type` (`official` / `insider` /
  `industry_player` / `corporation`), `filer_class` (Tier C only: `strategic` / `asset_manager` / `bank` /
  `sovereign` / `unclassified`), `filer_name`, `filer_role`, `jurisdiction`,
  `issuer`, `symbol` (desk form, e.g. `AZN.L`), `side` (`buy` / `sell` / `holding_change`),
  `transaction_date`, `filed_at`, `ingested_at`, `quantity` (nullable), `value` and `currency`
  (nullable), `value_is_range` plus `value_low` / `value_high` for range regimes, `raw_ref`.
- **Time rule:** the store orders and windows on `filed_at` (knowable time). `transaction_date` is shown in
  the alert as context, with the lag stated, and is never used to place an event in time.
- **Dedupe key:** `(regime, filing_id, line_no)`. Amended filings supersede, and the alert says so rather
  than re-announcing a purchase as new.
- **Money:** values stay in their own currency; any comparison to the book is converted by `brokers/fx.py`
  at the Bank of Canada daily rate by trade date, like every other figure in the repo. A range is never
  collapsed to a midpoint without saying so.
- **Failure:** an adapter outage logs and degrades; it never raises into a session. Same property as the
  Alerter ("an alerting outage must not break trading").

## 6. The alert

**Channel (decided 2026-12-16):** the existing interface. The formatter's `(title, body)` goes to
`Alerter.send` unchanged, so it inherits what that path already guarantees: Telegram's 4096-character trim,
and an alert outage that logs but never raises. No new channel, setting or secret is added, and the
`AlertConfig` tokens stay in `.env`.

One new formatter in `intel/notification.py` returning `(title, body)` for `Alerter.send` unchanged, so the
shape stays consistent with entry, exit and thesis alerts: what happened first, then context, then plain
gloss, phone-readable, no emoji, no tables.

**The symbol gate (decided 2026-12-16).** An alert fires only for a symbol the desk **holds or has in its
universe**. A disclosure in any other symbol is recorded as `out_of_scope` and never pushed. The gate runs
before every trigger below, for every tier, so no tier can reach past it.

- **Holdings** are read from the journal and the broker's `positions()`, never recomputed (`state/` is
  ground truth). A held symbol is always in scope, whatever else the universe says.
- **Universe** is the union of the symbols the desk is configured to watch or trade:
  `default_symbols`, `autonomous_symbols`, the symbols of any running session, and any member of the
  screened universe the operator has selected (`analysis/universe.py`). It is read at alert time, so adding
  a symbol to `trading.yaml` brings it into scope without a code change.
- **Muted symbols stay muted.** A symbol in `mute_alerts` gets no disclosure alert either; the setting
  already means "still traded and journaled, never pushed".
- **Funds get alerts, by look-through (decided 2026-12-16).** `XIC.TO`, `VOO` and `IWM` file no Form 4 or
  stake notice of their own, so a fund is covered through its **constituents**: a disclosure in a company
  the fund holds can alert for the fund. The alert says so plainly ("via VOO, weight 6.2%") and never
  presents a constituent's filing as the fund's own.
  - **Qualifying rule (decided 2026-12-16).** A constituent qualifies for look-through if **either**
    holds:
    1. it is one of the fund's **top 10 holdings by weight**; or
    2. the disclosed **purchase is valued above 250,000 in the constituent's local currency**.
    Rule 1 keeps the fund's core names always covered; rule 2 catches a large purchase in any other
    holding without opening the whole fund. Both numbers are `trading.yaml` knobs carried in
    `SessionPlan` (`disclosure_lookthrough_top_n: 10`, `disclosure_lookthrough_min_value: 250000`).
    - *Reading taken.* "Valued at above $250,000" is read as the value of the **disclosed purchase**,
      not of the fund's own position. Read as the fund's position, every constituent of `VOO` or `IWM`
      is worth far more than 250,000 and the rule would admit all of them.
    - *Local currency, not converted.* The figure is compared in the constituent's own currency
      (`venues.currency_of`: USD, CAD, GBP, AUD, JPY, HKD), so the same number means very different sums.
      250,000 yen is about US$1,600, against about US$340,000 for 250,000 pounds. The default is applied
      as given; set a per-currency figure if yen and Hong Kong dollar names need a different bar.
    - *Unvalued filings.* A range (congressional reports) is compared on its **lower bound**, so a range
      is never counted as larger than it provably is. A stake-threshold filing with no stated value
      cannot qualify under rule 2 and reaches an alert only through rule 1.
  - **Source and freshness.** Weights come from the fund sponsor's published holdings, which is not
    yet verified as a machine-readable source for any of the three. Weights are stored with their as-of
    date and the alert shows it; weights older than a configured age are flagged, not hidden.
  - **Coverage follows the constituent's economy.** `VOO` and `IWM` constituents are US issuers, so
    Form 4 and stake notices apply from P0. `XIC.TO` constituents are Canadian, where §3 found the
    insider feed unclear, so `XIC.TO` alerts depend on the Canada adapter (P3) and will be sparse until then.
  - **Gate order.** A constituent is in scope only through a fund the desk holds or has in its universe.
    It is not added to the universe, and `out_of_scope` still applies to everything else.
  - **Ledger.** `DISCLOSURE_ALERTED` records `via_fund` and `constituent_weight` so the route from a
    filing to an alert is in the record.

Within that gate, an alert fires for a **purchase** (or a new/larger holding for range regimes) that
meets at least one:

| Trigger | Default | Note |
|---|---|---|
| Symbol is held in the book | on | the strongest case; the alert says "held" |
| Symbol is in the desk universe, not held | on | the alert says "watched, not held" |
| Cluster | ≥3 distinct people, same symbol, 30 days | a stronger alert than a single filing |
| Tier A official buys | on | still inside the symbol gate |
| Tier C corporate holder crosses a threshold upward | on | states the threshold crossed and the filer class, not a purchase size it does not know |
| Tier C repeat window | one alert per (filer, symbol, threshold) | an amendment says "amended", it does not re-announce |
| Tier C class mute | off for every class, `asset_manager` included | the operator can mute a class later; the filing is still recorded |
| Tier B industry player buys another issuer | on | labelled cross-company, never "insider" |
| Size above a per-currency floor | off until the operator sets it | no default floor is guessed |

Each alert states: who and in what role; the issuer and desk symbol; side and size (with "range" if it is
one); transaction date, filing date, and the **days between**; whether the desk holds it; the filing link;
and one line that this is a disclosure of a past purchase. Sales are recorded and shown in cluster context
(a purchase cluster with a larger sale count reads differently), but do not alert on their own in v1.

Controls: a per-symbol cool-down and a per-day alert cap, both `trading.yaml` knobs.

**These knobs are deliberately not in `SessionPlan`.** The repo's rule is that a new knob goes in
`SessionPlan` so paper and money match, and `SessionPlan.fingerprint()` is what the paper-week and the
14-day autonomous paper record compare. These knobs act on no order, so adding them would change every
plan's fingerprint and restart that evidence for nothing. They live in `Settings` and `trading.yaml`
only, and the scan is a separate command, not a trading session. If the operator wants them in the plan
anyway, that is a one-line change that resets the counts, and is theirs to make.

Quiet hours are **not built** (section 11).

## 7. Audit and state

- New order-path-adjacent behaviour gets a ledger event, added to `LedgerEvent` in `audit/ledger.py`
  **first**: `DISCLOSURE_OBSERVED` and `DISCLOSURE_ALERTED`. Nothing here is an order event; the pair is for
  "what did the desk know, and when did it tell the operator".
- **Stream (decided 2026-12-16):** the existing shared `thesis` stream. It is already one of the shared,
  locked streams (`manual`, `control`, `recon`, `thesis`, `var-shadow`), so both events append to it under
  its lock, and no new stream line is needed in `docs/compliance/AUDIT_SCOPE.md`. The two new event names
  still go into `LedgerEvent` first, and the chain is never repaired or edited.
- Raw filings are cached under `state/disclosures/` so an alert can be re-derived from the record alone,
  in the same spirit as `state/intel_writeups/`.
- Never edit or delete a ledger row. A mis-attribution is fixed by a `CORRECTION` row and a corrected
  alert.

## 8. Hard exclusions

1. **No order, size or gate influence.** No import from `execution.router`, no write to `OrderIntent`, no
   field read by `intel/overlay.py`. A test asserts the module graph has no edge to the Router.
2. **No increase of conviction.** Even later phases may not let a disclosure enlarge a position. If it
   ever feeds anything, it feeds a *de-risk-only* or *context-only* path, like the overlay.
3. **No directive wording.** "Bought on" and "filed on" are allowed; "buy", "follow", "signal" are not.
4. **No non-public data.** Public filings and public registers only. No scraping behind a login, no data
   that is not published by the regulator or exchange, nothing that could be material non-public
   information.
5. **No autonomous-daemon dependence.** AQO does not read this layer. It is for the human and for the
   Mode A trader's context only.

## 9. Evidence and phasing

There is **no validated edge** here, and none is claimed. Disclosure lag erodes most of whatever
information a purchase carried, and the repo's own guard analysis recommends nothing on a thin sample.
The first job is to *measure*, using alerts that change no behaviour:

| Phase | Deliverable | Gate to the next |
|---|---|---|
| P0 | US Form 4 adapter, resolver, store, formatter, and **fund look-through for `VOO` and `IWM`**, tests on recorded fixtures | alerts correct against 20 hand-checked filings; weights traced to a sponsor file |
| P1 | US congressional reports (range handling); UK PDMR; Australia 3Y | each adapter has a fixture suite |
| P2 | Tier C: US 13D/G and 13F, UK TR-1, Australia 603, with filer-class labelling | filer class read from the filing only; no guessed roll-up |
| P3 | Canada, Japan, Hong Kong (Tiers A to C); holdings-register events; `XIC.TO` look-through goes live | adapter format confirmed per regime |
| P4 | Event study: forward return from **filing date**, per regime, by tier | enough events to say anything; else the study reports "nothing" |

Tests follow the repo style: `respx` fixtures, no live calls in CI, a **lookahead guard** that fails if any
window or join uses `transaction_date`, a dedupe and amendment test, a range-value test, an unmapped-symbol
test, and a test that the Alerter outage path does not raise.

## 10. Open questions for the operator

1. **Who counts?** *Decided 2026-12-16:* legislators and officials, industry players and insiders, and
   multinational corporations (§4). P0 stays Form 4, since it is the one regime with a documented feed
   and an existing EDGAR client.
1a. **Industry players.** *Decided 2026-12-16:* named executives and founders buying a different issuer
   than their own (§4).
1b. **Which corporations?** *Decided 2026-12-16:* any corporate holder that crosses a threshold in a desk
   symbol, no list (§4). **Asset managers alert by default**, like every other class. The class mute
   stays available (§6) if the volume proves too high; it is an operator knob, not a default.
2. **Where do alerts go?** *Decided 2026-12-16:* the existing alert interface. Alerts go through
   `Alerter.send` (stdout, Telegram, email) with no new channel, config or credentials (§6). They share the
   channel with trade alerts, so each title starts with a fixed `DISCLOSURE` tag to tell them apart at a
   glance on a phone.
3. **Universe or world?** *Decided 2026-12-16:* the desk's holdings and universe only (§6). Everything
   else is recorded as `out_of_scope` and not pushed.
3a. **Funds.** *Decided 2026-12-16:* funds get alerts, by look-through to their constituents (§6), for
   the top 10 holdings by weight or any purchase valued above 250,000 in local currency.
4. **Sales:** *Decided 2026-12-16:* context only. A sale is recorded and shown inside a purchase alert
   (a cluster with a larger sale count reads differently), and never alerts on its own, in any tier.
5. **Ledger stream:** *Decided 2026-12-16:* the existing shared `thesis` stream (§7).
6. **EDGAR contact.** SEC fair-access needs a contact in the `User-Agent`. Set `EDGAR_USER_AGENT` in the
   environment on the local machine; do not commit one.

## 12. Phase 1 build status (2026-12-16)

**US House trade reports: built** (`intel/disclosures/house.py`), off unless `disclosures-scan --house`.
5 U.S.C. 13107(c) restricts use of these reports, including commercial use; that is the operator's call.
Shares only (`[ST]` with a ticker); options and other assets are not read. Scanned paper reports have no
text and are skipped with a `disclosures.house.no_text` warning, so those members are not covered.
The filing date has no time, so `filed_at` is the end of that day. No live scan has been run through it.

**Tier A / Tier B watchlist: built** (`intel/disclosures/influencers.py`, `config/influencers.example.yaml`,
`tests/test_influencers.py`). Copy the example to `config/influencers.yaml` (gitignored). It only labels: a listed
person's purchase is still inside the symbol gate, never past it. Officials are matched by name (House) or
EDGAR owner CIK; industry players by CIK only, and an entry without one is skipped, because a name alone is a
guess about a named person. A purchase in an issuer listed under `own_symbols` reads as an ordinary insider
purchase; anywhere else it is labelled cross-company. Not exercised against a live listed person.

**Scheduler: built** (`intel/disclosures/schedule.py`, `trading disclosures-watch`). Runs the scan every N minutes (5 or more)
in the terminal until Ctrl-C; a failed cycle is logged and the loop goes on. Not a daemon, no pidfile; quiet hours
still not built. Tested with a fake clock only.

**Checked 2026-12-16, not built:**
- *UK PDMR:* `data.fca.org.uk` answers, but the search index name for the NSM API was not confirmed (a guessed
  one returned "Invalid index"), and PDMR notices are announcement text, not structured fields.
- *Australia 3Y:* `asx.com.au` answers; `robots.txt` disallows `/search*`. The ASX terms on automated access
  are the operator's call and were not read.
**P2 US stake notices: built from eight real 13D/G and two real 13F filings** (fixtures in
`tests/fixtures/sec_samples/`, saved by `scripts/fetch_sec_samples.py`).
- *13D/G* (`schedule13.py`, source `holders.py`, `disclosures-scan --holders`): discovery is EDGAR's daily form
  index, so a scan reads up to 2000 filings and warns when it stops; the issuer is mapped by CIK through
  `company_tickers.json`, and an issuer with several tickers is skipped, not guessed. An initial 13D, or an
  initial 13G under Rule 13d-1(c), is read as an upward crossing (`buy`, alerts). An initial 13G under
  13d-1(b) or (d), and every amendment, is `holding_change`: recorded, never alerted. Class is read from the
  filing's own type code only (IA, IV: asset manager; BK, BD, SA: bank; else unclassified). The alert says
  "stake notice of N% of the class", not a trade size. Not run end to end through the CLI.
- *13F* (`thirteenf.py`): parser and quarter-over-quarter comparison only. It produces `holding_change` rows
  from a CUSIP map you import at `state/disclosures/cusip_map.json` (`{"037833100": "AAPL"}`). **No source
  discovers 13F filings and it is not wired into the scan**: every 13F filer would have to be read, and the
  policy does not alert on `holding_change`.

**Not built:** Senate reports (the site requires accepting terms), UK PDMR, Australia 3Y.

## 11. Phase 0 build status (2026-12-16)

Code is in `src/trading_live_claude/intel/disclosures/`, the formatter is `format_disclosure` in
`intel/notification.py`, the command is `trading disclosures-scan`, and the tests are
`tests/test_disclosures.py` (67 tests). Full suite on Windows, 2026-12-16: 3,041 passed, 2 `test_shadow_var.py` tests that pass when run alone, 3 POSIX-only
skipped, 1 failed (`test_sqlite_migration_adds_seq_and_epoch_to_an_older_file`, in the test's own
`DROP COLUMN` setup; not this layer).

**Built:** Form 4 parser (purchases and sales only; DTD and entity refused); EDGAR source; store with
dedupe, amendment handling, alert counters and a retry queue; the symbol gate; held, watched, cluster and
fund look-through triggers (top 10 by weight, or a purchase above 250,000 in local currency, a range
compared on its lower bound); cooldown and daily cap; the `DISCLOSURE` alert through `Alerter.send`;
`DISCLOSURE_OBSERVED` and `DISCLOSURE_ALERTED` in the shared `thesis` stream.

**Not built:** Tier A officials and the Tier B named industry players (they need `config/influencers.yaml`
and a source); Tier C corporate-holder filings; every economy other than the US; quiet hours; a
scheduler (the scan runs when the command is run); any source for fund weights.

**First live scan (2026-12-16, `--held AAPL --since-days 60`, run by the operator):** the EDGAR endpoints
answered and the parser stored 22 AAPL Form 4 lines from five filers, filed 2026-10-19 to 2026-12-10. All
are sales, so no alert fired. No row had an empty quantity, price, value or role, or a transaction date
after its filing date. `IWM` and `VOO` logged `unmapped`: no fund weights were on file.

**Raw filings (§7):** the scan now keeps each Form 4 as fetched in `state/disclosures/raw/<accession>.xml`,
including one the parser rejects. The first live scan ran before this, so re-run it to fill the cache.

**Not verified:**
- No live purchase has reached an alert, so the alert path is proven only on fixtures.

**Hand-check (2026-12-16):** 22 live filings read by a second parser: the 12 stored AAPL filings match
the store line for line, and 10 purchase filings are recorded in `tests/fixtures/form4_recorded.json`. It
found that a joint filing counted each owner as a separate buyer (now one) and that `N/A` passed as a symbol.
- Fund weights come from `state/disclosures/fund_weights/<FUND>.json` (`{"fund", "as_of", "weights": {SYM:
  fraction}}`). Import a sponsor's holdings CSV with `trading disclosures-weights --fund VOO --file <csv>
  --as-of <date>`; no real sponsor file has been run through it yet. Until then the funds produce no alerts.
- Holdings are read from the IB broker's `positions()` when the command runs, or named with `--held`. The
  scope says "from the journal"; reading the broker is the nearer source, but it is not the journal.
- To run it: `EDGAR_USER_AGENT` set in the environment, `disclosure_alerts: true` in `trading.yaml`.
