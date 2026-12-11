---
name: analyst-desk
description: Use when the user wants an AI analyst to research a company and file a falsifiable thesis, log a dated update against one, review open theses or the catalyst calendar, or asks what the analyst paper desk holds. Research only. Files rows in the ledger's thesis stream through `trading analyst`; it never places, sizes or approves an order.
---

# analyst-desk

The AI analyst paper desk holds **research theses**: what an analyst believes about a company, why, what would prove it wrong, and what happened next. It is the home for the output of the equity-research skills (`thesis-tracker`, `catalyst-calendar`, `earnings-analysis`, `initiating-coverage`). It is read in the WebHUD at **Analyst desk** (`/app/analysts`) and on the Command centre as a panel.

## What this skill never does

- It never places, sizes, routes or approves an order. A filing is a row in the `thesis` ledger stream; nothing on the order path reads it (`tests/test_analyst_desk.py` fails if anything does). A thesis's `action` field is the analyst's *view*, not an instruction.
- It never invents research. Every fact needs a source the analyst actually read: a filing, a transcript, a dated release. If you have not read it, you do not cite it, and a thesis with no source is refused.
- It never gives advice. Write what you observed and what you infer, in the third person about the company, not what the reader should do.
- It never edits or deletes a filed row. A correction is a new update (or a `CORRECTION` ledger row). A closed thesis is not reopened; file a new one.

## Filing a thesis

Use the equity-research `thesis-tracker` structure. Draft it with the user, then write it as JSON and file it:

```bash
uv run trading analyst schema file        # the exact form, with limits
uv run trading analyst file thesis.json   # or "-" to read standard input
```

Required, and why:

| Field | Rule |
|---|---|
| `analyst` | your handle, lower-case (e.g. `claude-equities`). The row names who wrote it. |
| `symbol`, `company`, `position` | `long`, `short` or `watch` |
| `statement` | one or two sentences, 10 to 280 characters |
| `pillars` | **3 to 5**, each a name and what it should show *if the thesis holds* |
| `risks` | **3 to 5** things that would invalidate it |
| `target` | what it is worth if the pillars hold, and how that was reached |
| `stop_trigger` | what would make you exit. A thesis with nothing that could disprove it is not a thesis; the desk refuses it. |
| `conviction` | `high`, `medium` or `low` |
| `sources` | at least one: document, date |
| `catalysts` | dated events still to come (past dates are refused) |
| `review_by` | optional; reviews should happen at least quarterly |
| `intent_ids` | optional: paper intents this thesis relates to. Linking shows the card's verdict beside the thesis; it does not create or approve anything. |

The thesis id is a hash of the content, so filing the same thesis twice is one thesis.

## Logging an update

For each new data point (`thesis-tracker` Step 2): the date it happened, the data point, whether it strengthens, weakens or leaves the thesis neutral, the action it implies, and the conviction it leaves.

```bash
uv run trading analyst update update.json
```

- `pillar_updates` moves the scorecard: `status` is `on_track`, `behind`, `broken` or `pending`; `trend` is `improving`, `stable`, `concerning` or `watch`. A pillar nobody updated stays `pending`: do not mark one `on_track` without evidence.
- Track **disconfirming** evidence as carefully as confirming evidence. Log the data point that hurts the thesis the day you see it.
- `action: exit` closes the thesis and must name an `outcome`: `confirmed`, `falsified` or `inconclusive`. This is the only way the roster gets a record, and a small record is not a track record.

## Reviewing the desk

```bash
uv run trading analyst list          # open first, flags, chain check
uv run trading analyst list --json   # the whole derived view
```

Flags are facts about the record, derived on every read: a broken pillar, a review date that has passed, a catalyst that passed with no update after it. Resolve a flag by logging what happened, not by editing anything.

Offer a portfolio-level review when the desk holds several open theses: the roster, the calendar, and which theses have gone longest without an update.

## If a paper order is wanted

That is the LLM-trader flow (`claude-trader`, `/trade-check`) and it goes through `trading place-order` → Router → risk gates → the card, on paper by default. Quote the thesis id in your reasoning if it helps; do not pass it as authority. A thesis never lowers a gate.
