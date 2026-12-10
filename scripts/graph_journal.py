"""Graph Journal — off-cadence poller that keeps ``state/intel_graph.jsonl`` growing.

Previously named "thickener"; the new name reflects what the process actually does — it IS the
graph journal's continuous-fetch counterpart, the read/write half of the OSINT graph that
otherwise would only see writes when a trading loop happened to be running.


Uses :class:`trading_live_claude.intel.routing.OverlayProvider` — the SAME poller the live monitor
uses when it is running with ``signal --intel-overlay``. Each ``refresh`` computes overlay
decisions AND journals the snapshot via :func:`intel.history.append_snapshot`, which writes both
the flat overlay row AND the graph edges (aggregate + per-event). Trading loops and this overnight
runner therefore share one code path — no duplicate WorldMonitor client wiring, no duplicate
journal path, no drift between them.

Two out-of-loop signals get piped to the trading-path Alerter (Telegram + email + stdout):

* **persistence hits** — when ``elevated_in`` for a domain has stood across N consecutive polls,
  once per crossing. Regime-detected signal. Threshold defaults to 5 polls (~1.25h at the
  default 900s cadence) and is per-domain de-duplicated so a signal that stays high for hours
  emits ONCE per crossing, not every poll.
* **wash events** — every temporal-gate run emits a one-line summary of edges pruned and
  fraction of the journal collapsed. Deliberately quiet: fires at the wash cadence (default
  once every 72h, not per poll).
* **heartbeat** (2026-09-18) — on the first poll after launch, then every ``--heartbeat-hours``
  (default 24h): the theses currently firing (or "quiet tape") and the readings against their
  gates. Thesis alerts are silent most of the time since the 2026-09-16 recalibration; the
  heartbeat is what tells that silence apart from a dead pipeline.

Snapshots are cached with a ``cached_at`` stamp on the vendor side; running at too high a cadence
just journals the SAME payload against a stale age. Default ``--sleep 900`` (15 min) matches the
vendor's typical refresh interval.

Nothing here is on the hot path — the trading loops instantiate their OWN OverlayProvider inside
the CLI. This process is a separate instance dedicated to accretion when no trading loop is up.
"""
# renamed 2026-09-02 from scripts/thicken_graph.py
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

if sys.platform == "win32":
    # The Windows console is cp1252, which cannot encode the arrows and bullets in this script's
    # help text and thesis output: `--help` raised UnicodeEncodeError and printed nothing usable
    # (found 2026-09-21). errors="replace" is deliberate — surviving with a '?' beats a crash
    # mid-poll, and the callers that previously worked around this with PYTHONIOENCODING no longer
    # have to.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")    # type: ignore[union-attr]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")    # type: ignore[union-attr]
    except Exception:                                                  # pragma: no cover
        pass

from trading_live_claude.config import get_settings
from trading_live_claude.intel.graph import (
    DEFAULT_GRAPH_JOURNAL,
    edge_persistence,
    last_wash_time,
    load_edges,
    record_wash_time,
    wash_due,
    wash_journal_file,
)
from trading_live_claude.intel.history import default_overlay_journal
from trading_live_claude.intel.interpret import (
    CONFLICT_EVENTS_ELEVATED,
    STRATEGIC_RISK_STRESSED,
    THEME_EXEMPLARS,
    interpret,
)
from trading_live_claude.intel.notification import (
    format_heartbeat,
    format_market_inputs,
    format_persistence,
    format_thesis,
    format_wash,
)
from trading_live_claude.intel.overlay import IntelSnapshot
from trading_live_claude.intel.routing import OverlayProvider
from trading_live_claude.intel.thesis_intensity import intensity as thesis_intensity
from trading_live_claude.intel.thesis_intensity import load_history
from trading_live_claude.intel.worldmonitor import WorldMonitorClient
from trading_live_claude.monitor import Alerter
from trading_live_claude.monitor.alerter import AlertConfig
from trading_live_claude.monitor.market_inputs_feed import JOURNAL_NAME as MARKET_INPUTS_JOURNAL
from trading_live_claude.monitor.market_inputs_feed import latest_market_inputs


# Domains we watch for elevated_in persistence — matches interpret.py's convention.
_WATCHED_DOMAINS: tuple[str, ...] = ("energy", "conflict", "military", "disaster", "economy")


def _build_overlay_provider(refresh_seconds: float) -> OverlayProvider:
    """OverlayProvider expects a synchronous zero-arg snapshot_fn; wrap the async client."""
    s = get_settings()

    def snapshot_fn() -> IntelSnapshot:
        async def _one() -> IntelSnapshot:
            async with WorldMonitorClient(s.worldmonitor_api_key) as wm:
                return await wm.snapshot()
        return asyncio.run(_one())

    return OverlayProvider(snapshot_fn, refresh_seconds=refresh_seconds, journal=True)


def _build_alerter() -> Alerter:
    s = get_settings()
    return Alerter(AlertConfig(
        telegram_bot_token=s.telegram_bot_token,
        telegram_chat_id=s.telegram_chat_id,
        smtp_host=s.smtp_host,
        smtp_user=s.smtp_user,
        smtp_pass=s.smtp_pass,
        email_to=s.alert_email_to,
    ))


def _one_snapshot(provider: OverlayProvider) -> None:
    """Force a refresh — bypass the throttle so our --sleep cadence is what counts."""
    provider.refresh(force=True)


def _profile_graph(path: str | Path = DEFAULT_GRAPH_JOURNAL) -> dict[str, object]:
    edges = load_edges(path)
    nodes: set[tuple[str, str]] = set()
    per_type: Counter[str] = Counter()
    per_pred: Counter[str] = Counter()
    for e in edges:
        nodes.add(e.subject)
        nodes.add(e.object)
        per_type[e.subject[0]] += 1
        per_type[e.object[0]] += 1
        per_pred[e.predicate] += 1
    node_by_type: Counter[str] = Counter(n[0] for n in nodes)
    return {
        "edges_total": len(edges),
        "nodes_total": len(nodes),
        "nodes_by_type": dict(node_by_type),
        "edge_endpoints_by_type": dict(per_type),
        "edges_by_predicate": dict(per_pred),
    }


def _check_persistence_alerts(
    edges_now: list,
    threshold: int,
    already_alerted: set[str],
    alerter: Alerter,
    held_domains: set[str] | None = None,
) -> None:
    """Fire ONE alert per (domain) crossing the persistence threshold. De-dup via the caller's set.

    When ``held_domains`` is non-empty, only domains in that set can fire — this filters the
    persistence stream to what the current book is actually exposed to (via _CLASS_TO_DOMAINS
    lookups on the held names' classes). Domains outside the exposure set are still tracked (so
    a stopping-then-restarting run still de-dupes correctly) but their fires are suppressed.
    """
    for dom in _WATCHED_DOMAINS:
        n = edge_persistence(edges_now, predicate="elevated_in", object=("domain", dom))
        key = f"elevated_in::{dom}"
        if n >= threshold and key not in already_alerted:
            if held_domains and dom not in held_domains:
                print(f"[thicken] SUPPRESSED persistence '{dom}' (run={n}) - not in "
                      f"held-book exposure", flush=True)
                already_alerted.add(key)
                continue
            title, body = format_persistence(domain=dom, run_length=n, threshold=threshold)
            alerter.send(title, body)
            already_alerted.add(key)
        elif n < threshold and key in already_alerted:
            # Signal dropped back below threshold — clear the dedupe so re-crossings fire again.
            already_alerted.discard(key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=8,
                    help="How many snapshot fetches to run.")
    ap.add_argument("--sleep", type=float, default=900.0,
                    help="Seconds between snapshots. Vendor cache is ~15 min; anything shorter "
                         "re-writes the same payload against a stale age.")
    ap.add_argument("--wash-min-hours", type=float, default=72.0,
                    help="Minimum hours between temporal-gate wash runs. Time-based so it's "
                         "unaffected by --sleep or --iterations. Default 72h (three days) — the "
                         "gate is meant to be occasional cleanup, not per-poll churn.")
    ap.add_argument("--persistence-threshold", type=int, default=5,
                    help="Emit an alert when an elevated_in run reaches N consecutive polls "
                         "(default 5). Once-per-crossing, not per-poll.")
    ap.add_argument("--alerts/--no-alerts", dest="alerts", default=True,
                    action=argparse.BooleanOptionalAction,
                    help="Send persistence-hit + wash-event notifications to the alerter "
                         "(Telegram + email + stdout). Default ON.")
    ap.add_argument("--heartbeat-hours", type=float, default=24.0,
                    help="Send a liveness read (theses firing + readings vs gates) on the first poll "
                         "after launch and then every N hours. 0 disables. Default 24.")
    ap.add_argument("--held-scope", dest="held_scope", default=False,
                    action=argparse.BooleanOptionalAction,
                    help="Load the current held baskets (WALK_FORWARD_VALIDATED + CRYPTO_SLEEVE) "
                         "at startup and FILTER alerts to those touching the book. Thesis alerts "
                         "suppress unless the thesis's implicated exemplars intersect the held "
                         "names; persistence-hit alerts suppress unless the driving domain is in "
                         "the union of the held classes' exposed domains. Startup prints the "
                         "held-class → domain map so the filter surface is visible.")
    ap.add_argument("--pools", default=None,
                    help="Comma-separated subset of {equity,crypto} to restrict the held-scope "
                         "basket to. Implies --held-scope. Example: --pools crypto scopes the "
                         "graph poll to just CRYPTO_SLEEVE and drops WALK_FORWARD_VALIDATED "
                         "equities from the filter. Default None = all pools (unchanged behavior).")
    ap.add_argument("--max-prune-fraction", type=float, default=0.05,
                    help="Cap on the share of edges removed in a single wash (default 0.05 = 5%%). "
                         "During data-accrual, unbounded per-predicate TTL + min_weight pruning was "
                         "collapsing ~20%% per wash — faster than the accrual rate. The cap keeps "
                         "the newest of the would-be-pruned edges, preserving longitudinal query "
                         "continuity. Set to 0.0 to disable pruning entirely, or to a large value "
                         "(e.g. 1.0) to restore full policy behavior. Empirical control: the "
                         "printed wash summary shows per-predicate pruned counts BEFORE the cap "
                         "binds so you can tune the underlying DecayPolicies if the same predicate "
                         "dominates repeatedly.")
    args = ap.parse_args()

    # --pools implies --held-scope; a subset is only meaningful when the filter is engaged.
    if args.pools:
        args.held_scope = True
        selected_pools = {p.strip().lower() for p in args.pools.split(",") if p.strip()}
        unknown = selected_pools - {"equity", "crypto"}
        if unknown:
            raise SystemExit(f"[thicken] --pools: unknown pool(s) {sorted(unknown)}; "
                              f"choose from equity, crypto")
    else:
        selected_pools = {"equity", "crypto"}

    # Held-basket scope — read once at startup. Includes QT walk-forward-validated names
    # (equities + ETFs + commodity + REIT + hedged) and the Kraken crypto sleeve. IB paper
    # holdings intentionally NOT included here — they're transient per-session state, not
    # a durable book. Extend if that changes.
    held_syms: set[str] = set()
    held_domains: set[str] = set()
    if args.held_scope:
        from trading_live_claude.analysis.universe import CRYPTO_SLEEVE, WALK_FORWARD_VALIDATED
        from trading_live_claude.intel.routing import _CLASS_TO_DOMAINS, classify_symbol
        if "equity" in selected_pools:
            held_syms |= {s.upper() for s in WALK_FORWARD_VALIDATED}
        if "crypto" in selected_pools:
            held_syms |= {routed.upper() for routed in CRYPTO_SLEEVE}
        # Union of exposed graph domains across every held name's class. Persistence alerts get
        # filtered against this set — a domain outside it is noise for our current book.
        for sym in held_syms:
            cls = classify_symbol(sym)
            held_domains |= set(_CLASS_TO_DOMAINS.get(cls, ()))
        print(f"[thicken] held-scope FILTER: pools={sorted(selected_pools)} "
              f"{len(held_syms)} held names, exposed domains = {sorted(held_domains)}",
              flush=True)
        from collections import Counter
        cls_count: Counter = Counter()
        if "equity" in selected_pools:
            for wf in WALK_FORWARD_VALIDATED.values():
                cls_count[wf.asset_class] += 1
        if "crypto" in selected_pools:
            cls_count["crypto"] += len(CRYPTO_SLEEVE)
        print(f"[thicken] held by class: {dict(cls_count)}", flush=True)

    provider = _build_overlay_provider(refresh_seconds=args.sleep)
    alerter = _build_alerter() if args.alerts else None
    already_alerted: set[str] = set()
    # Time-based wash cadence, persisted across restarts (2026-09-18: it used to reset on every
    # launch, so each relaunch pruned ~5% again). Falls back to the .bak mtime for older journals.
    last_wash_ts: float | None = last_wash_time()
    wash_min_seconds = args.wash_min_hours * 3600.0
    last_heartbeat_ts: float | None = None

    before = _profile_graph()
    print(f"[thicken] start: {before['edges_total']} edges, {before['nodes_total']} nodes",
          flush=True)
    print(f"[thicken] nodes by type: {before['nodes_by_type']}", flush=True)
    print(f"[thicken] polling via OverlayProvider (canonical live-path poller) "
          f"- overlay decisions computed AND journaled per refresh", flush=True)
    print(f"[thicken] alerts: {'ON' if alerter else 'OFF'} "
          f"(persistence threshold {args.persistence_threshold}, "
          f"wash cadence >= {args.wash_min_hours}h, "
          f"heartbeat {'every ' + format(args.heartbeat_hours, 'g') + 'h' if args.heartbeat_hours > 0 else 'OFF'})",
          flush=True)
    if args.max_prune_fraction <= 0:
        print("[thicken] pruning DISABLED (--max-prune-fraction <= 0): no wash will run", flush=True)
    elif last_wash_ts is not None:
        age_h = (time.time() - last_wash_ts) / 3600.0
        print(f"[thicken] last wash {age_h:.1f}h ago; next due in "
              f"{max(0.0, args.wash_min_hours - age_h):.1f}h", flush=True)

    for i in range(1, args.iterations + 1):
        t0 = time.time()
        try:
            _one_snapshot(provider)
        except Exception as e:
            print(f"[thicken] iter {i}: FAILED - {e}", flush=True)
        else:
            snap_profile = _profile_graph()
            grew_edges = snap_profile["edges_total"] - before["edges_total"]
            print(f"[thicken] iter {i}/{args.iterations}: journal now has "
                  f"{snap_profile['edges_total']} edges (+{grew_edges} since start) in "
                  f"{time.time() - t0:.1f}s", flush=True)
            # Persistence check — cheap on the reloaded edge list.
            if alerter:
                try:
                    edges_now = load_edges()
                    _check_persistence_alerts(edges_now, args.persistence_threshold,
                                               already_alerted, alerter,
                                               held_domains=held_domains if args.held_scope else None)
                except Exception as e:
                    print(f"[thicken] persistence check failed: {e}", flush=True)
                # Thesis firing — run interpret() on the exact snapshot the overlay decided on
                # (via provider.last_snapshot, no second fetch), route named theses to Telegram.
                # De-duplicated by thesis name; a thesis that stops firing clears its dedup so a
                # re-fire alerts again.
                try:
                    snap_used = provider.last_snapshot
                    if snap_used is not None:
                        theses = interpret(snap_used)
                        history = load_history()     # real rows, last ~75h, for the time factor
                        live_keys: set[str] = set()
                        for t in theses:
                            if t.name == "No notable configuration":
                                continue
                            key = f"thesis::{t.name}"
                            live_keys.add(key)
                            if key not in already_alerted:
                                # Held-scope FILTER: suppress the alert entirely when none of the
                                # thesis's implicated exemplars touch a held name. Held-touching
                                # alerts still fire and lead with the HELD IN BOOK line so the
                                # reader sees the tie-in immediately.
                                if held_syms:
                                    try:
                                        implicated = {s.upper() for s in t.exemplars()}
                                    except Exception:
                                        implicated = set()
                                    touched = sorted(implicated & held_syms)
                                    if not touched:
                                        print(f"[thicken] SUPPRESSED thesis '{t.name}' - no "
                                              f"held-book exposure", flush=True)
                                        already_alerted.add(key)     # still dedup so no re-print
                                        continue
                                graded = thesis_intensity(t.name, snap_used, history)
                                if held_syms:
                                    title, body = format_thesis(t, theme_exemplars=THEME_EXEMPLARS,
                                                                intensity=graded)
                                    body = "HELD IN BOOK: " + ", ".join(touched) + "\n\n" + body
                                else:
                                    title, body = format_thesis(t, theme_exemplars=THEME_EXEMPLARS,
                                                                intensity=graded)
                                alerter.send(title, body)
                                already_alerted.add(key)
                        # Clear thesis dedup keys for theses that stopped firing so re-crossings alert.
                        stale = {k for k in already_alerted
                                  if k.startswith("thesis::") and k not in live_keys}
                        already_alerted -= stale
                except Exception as e:
                    print(f"[thicken] thesis firing failed: {e}", flush=True)
                # Heartbeat — first poll after launch, then every --heartbeat-hours.
                hb_due = args.heartbeat_hours > 0 and (
                    last_heartbeat_ts is None
                    or time.time() - last_heartbeat_ts >= args.heartbeat_hours * 3600.0)
                if hb_due:
                    try:
                        snap_hb = provider.last_snapshot
                        if snap_hb is not None:
                            named = [t for t in interpret(snap_hb)
                                     if t.name != "No notable configuration"]
                            hb_history = load_history()
                            graded_hb = {t.name: thesis_intensity(t.name, snap_hb, hb_history)
                                         for t in named}
                            inputs_hb = latest_market_inputs(
                                [default_overlay_journal(), Path(get_settings().state_dir) / MARKET_INPUTS_JOURNAL])
                            title, body = format_heartbeat(
                                snapshot=snap_hb, theses=named, poll=i,
                                polls_total=args.iterations,
                                edges=int(snap_profile["edges_total"]),
                                strategic_risk_gate=STRATEGIC_RISK_STRESSED,
                                conflict_gate=CONFLICT_EVENTS_ELEVATED,
                                interval_hours=args.heartbeat_hours,
                                intensities={k: v for k, v in graded_hb.items() if v is not None},
                                market_inputs_lines=format_market_inputs(inputs_hb),
                            )
                            alerter.send(title, body)
                            last_heartbeat_ts = time.time()
                    except Exception as e:
                        print(f"[thicken] heartbeat failed: {e}", flush=True)

        # Temporal gate — time-based cadence (default 72h min between runs).
        now = time.time()
        if wash_due(max_prune_fraction=args.max_prune_fraction, last_wash_ts=last_wash_ts,
                    now=now, min_seconds=wash_min_seconds):
            try:
                summary = wash_journal_file(max_prune_fraction=args.max_prune_fraction)
                last_wash_ts = now
                record_wash_time(ts=now)
                pruned = summary["pruned"]
                pct = (pruned / summary["before"] * 100.0) if summary["before"] else 0.0
                cap_note = " [CAP BINDING]" if summary.get("cap_binding") else ""
                print(f"[thicken] wash: {summary['before']} -> {summary['after']} edges "
                      f"(pruned {pruned}, {pct:.1f}%{cap_note})", flush=True)
                # Empirical control: per-predicate breakdown of what the policy WOULD have
                # pruned before the cap bound. Shows which decay policies are aggressive; use
                # to tune DEFAULT_POLICIES if the same predicate dominates repeatedly.
                by_pred = summary.get("pruned_by_predicate") or {}
                if by_pred:
                    top = sorted(by_pred.items(), key=lambda kv: -kv[1])[:6]
                    print(f"[thicken]   would-prune by predicate (pre-cap): "
                          f"{', '.join(f'{k}={v}' for k, v in top)}", flush=True)
                if alerter and pruned > 0:
                    title, body = format_wash(
                        before=summary["before"], after=summary["after"], pruned=pruned,
                    )
                    alerter.send(title, body)
            except Exception as e:
                print(f"[thicken] wash failed: {e}", flush=True)
        if i < args.iterations:
            time.sleep(args.sleep)

    after = _profile_graph()
    print(f"\n[thicken] final profile:")
    print(f"    edges total     {after['edges_total']:>7}   (+{after['edges_total'] - before['edges_total']})")
    print(f"    nodes total     {after['nodes_total']:>7}   (+{after['nodes_total'] - before['nodes_total']})")
    print(f"    nodes by type   {after['nodes_by_type']}")
    print(f"    edges by pred   {after['edges_by_predicate']}")


if __name__ == "__main__":
    main()
