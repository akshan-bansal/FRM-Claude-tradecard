# Influential-buyer alerts — scope

**Status:** drafted 2026-12-16. Specification only; nothing below is built. Against the code on
`claude/nifty-hopper-ddlhxx` @ `364ea5d`.

**What this is:** a design for one more alert layer. It watches **public disclosures of purchases made by
people in positions of influence** (legislators, senior officials, company directors and officers, large
holders) in the economies the desk can reach through Interactive Brokers, and pushes a plain,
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
resolved to a desk symbol is **logged as unmapped and not alerted**; it is never force-matched.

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

Honest consequence: **corporate-insider coverage is real in every economy; legislator coverage is real in
the US only**, and elsewhere it is holdings snapshots, which cannot say *when* someone bought. The
design treats those as a separate, weaker event type (`HOLDING_CHANGE`, not `PURCHASE`) and alerts on them
only when a holding appears or grows between two published registers.

## 4. Who counts as "a person of influence"

A **watchlist**, not a heuristic. Two tiers, both explicit:

- **Tier A, named people.** Legislators, ministers, central-bank and regulator officials, and any
  other individuals the operator chooses. One row each: name, jurisdiction, role, and the regime's
  filer identifier once resolved.
- **Tier B, roles.** Directors, officers and 10%+ holders of any issuer already in the desk universe.
  No names needed; the filing itself carries the role.

The watchlist lives in `config/influencers.yaml` (per-machine, gitignored, like `trading.yaml`), with a
committed `config/influencers.example.yaml`. No removals from it without the operator's say, matching the
repo rule for symbols and strategies.

## 5. Pipeline

```
regime adapter (httpx + hishel)  →  Disclosure (pydantic v2)  →  resolve filer + symbol
   →  dedupe + store (state/)    →  alert policy             →  intel/notification.py  →  Alerter.send
```

- **Module:** `src/trading_live_claude/intel/disclosures/` — one small adapter per regime behind a common
  `DisclosureSource` protocol; one `Disclosure` model; one resolver; one store.
- **`Disclosure` fields:** `regime`, `filing_id`, `filing_url`, `filer_name`, `filer_role`, `jurisdiction`,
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

One new formatter in `intel/notification.py` returning `(title, body)` for `Alerter.send` unchanged, so the
shape stays consistent with entry, exit and thesis alerts: what happened first, then context, then plain
gloss, phone-readable, no emoji, no tables.

An alert fires for a **purchase** (or a new/larger holding for range regimes) that meets at least one:

| Trigger | Default | Note |
|---|---|---|
| Symbol is held in the book | on | read from the journal, never recomputed (`state/` is ground truth) |
| Symbol is in the desk universe | on | |
| Cluster | ≥3 distinct people, same symbol, 30 days | a stronger alert than a single filing |
| Tier A person, any symbol the desk can trade | on | |
| Size above a per-currency floor | off until the operator sets it | no default floor is guessed |

Each alert states: who and in what role; the issuer and desk symbol; side and size (with "range" if it is
one); transaction date, filing date, and the **days between**; whether the desk holds it; the filing link;
and one line that this is a disclosure of a past purchase. Sales are recorded and shown in cluster context
(a purchase cluster with a larger sale count reads differently), but do not alert on their own in v1.

Controls: a per-symbol cool-down, a per-day alert cap, and quiet hours, all knobs in `trading.yaml` and
`SessionPlan` so paper and money behave the same. If paper and money must differ, it goes in
`NECESSARY_DIFFERENCES` with a reason, per `tests/test_session.py`.

## 7. Audit and state

- New order-path-adjacent behaviour gets a ledger event, added to `LedgerEvent` in `audit/ledger.py`
  **first**: `DISCLOSURE_OBSERVED` and `DISCLOSURE_ALERTED`. Nothing here is an order event; the pair is for
  "what did the desk know, and when did it tell the operator".
- The stream is an open question (§10): a new `disclosures` stream, or the shared `thesis` stream. A new
  stream needs a line in `docs/compliance/AUDIT_SCOPE.md`.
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
| P0 | US Form 4 adapter, resolver, store, formatter, tests on recorded fixtures | alerts correct against 20 hand-checked filings |
| P1 | US congressional reports (range handling); UK PDMR; Australia 3Y | each adapter has a fixture suite |
| P2 | Canada, Japan, Hong Kong; holdings-register events | adapter format confirmed per regime |
| P3 | Event study: forward return from **filing date**, per regime, by tier | enough events to say anything; else the study reports "nothing" |

Tests follow the repo style: `respx` fixtures, no live calls in CI, a **lookahead guard** that fails if any
window or join uses `transaction_date`, a dedupe and amendment test, a range-value test, an unmapped-symbol
test, and a test that the Alerter outage path does not raise.

## 10. Open questions for the operator

1. **Who counts?** Legislators and officials only, corporate insiders only, or both tiers? This changes
   P0 from "Form 4 first" to "congressional reports first".
2. **Where do alerts go?** The existing Telegram and email channels, or a separate one so they do not
   dilute trade alerts?
3. **Universe or world?** Alert only on symbols the desk holds or has in its universe, or on any symbol it
   could route through IB (a much larger, noisier set)?
4. **Sales:** context only (proposed), or alerted on their own?
5. **Ledger stream:** new `disclosures` stream or the shared `thesis` stream?
6. **Legal review.** The layer names real people from public filings. Whether and how long to retain
   named records, and any data-protection rules in the UK, Australia and elsewhere, is a question for
   counsel before P1, not something this document settles.
7. **EDGAR contact.** SEC fair-access needs a contact in the `User-Agent`. Set `EDGAR_USER_AGENT` in the
   environment on the local machine; do not commit one.
