// The AI analyst paper desk. Research theses that analysts (Claude sessions using the equity-research skills,
// or people) filed with `trading analyst file`, each a row in the ledger's thesis stream, read back here.
// Read-only by construction: nothing on these pages files, places, sizes or approves anything. A thesis may
// link to paper intents, and the card's verdict on each is shown; the decision stays a signature on the card.
import { useCallback, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ChevronRight, X } from "lucide-react";
import { useResource } from "../lib/api";
import { when } from "../lib/format";
import type { AnalystCatalyst, AnalystPillar, AnalystThesis, AnalystView, AnalystCalendar, CalendarEntry } from "../lib/types";
import { Badge, CopyButton, Empty, ErrorState, LinkButton, Loading, Notice, PageHeader, Panel, Stat, TabPanel, Tabs } from "../components/ui";
import { useFocusTrap } from "../components/useFocusTrap";
import type { PageProps } from "../pages";

type Tone = "neutral" | "good" | "bad" | "caution" | "info";

export function useAnalysts(poll = 15000) { return useResource<AnalystView>("/v1/analysts", poll); }

const PILLAR_TONE: Record<AnalystPillar["status"], Tone> = { pending: "neutral", on_track: "good", behind: "caution", broken: "bad" };
const PILLAR_WORD: Record<AnalystPillar["status"], string> = { pending: "Pending", on_track: "On track", behind: "Behind", broken: "Broken" };
const TREND_WORD: Record<AnalystPillar["trend"], string> = { watch: "Watch", improving: "Improving", stable: "Stable", concerning: "Concerning" };
const IMPACT_TONE: Record<string, Tone> = { strengthens: "good", weakens: "bad", neutral: "neutral" };
const OUTCOME_TONE: Record<string, Tone> = { confirmed: "good", falsified: "bad", inconclusive: "neutral" };
const CAT_TONE: Record<AnalystCatalyst["expected_impact"], Tone> = { positive: "good", negative: "bad", uncertain: "neutral" };
const ACTION_WORD: Record<string, string> = { no_change: "No change", increase: "Increase", trim: "Trim", exit: "Exit" };

const day = (d: string | null | undefined) => (d ? d : "—");
export function daysTo(n: number | null): string {
  if (n === null) return "—";
  if (n === 0) return "Today";
  return n > 0 ? `In ${n} d` : `${-n} d ago`;
}
export function Position({ p }: { p: AnalystThesis["position"] }) { return <Badge tone="info">{p === "watch" ? "Watching" : p === "long" ? "Long" : "Short"}</Badge>; }
export function Conviction({ c }: { c: AnalystThesis["conviction"] }) { return <Badge>{c[0].toUpperCase() + c.slice(1)} conviction</Badge>; }
export function Status({ t }: { t: Pick<AnalystThesis, "status" | "outcome"> }) {
  return t.status === "open" ? <Badge tone="info">Open</Badge> : <Badge tone={OUTCOME_TONE[t.outcome ?? "inconclusive"]}>Closed · {t.outcome}</Badge>;
}

function ThesisDrawer({ t, onClose }: { t: AnalystThesis; onClose: () => void }) {
  const trap = useFocusTrap<HTMLDivElement>(onClose);
  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-carbon/70" onClick={onClose}>
      <div ref={trap} role="dialog" aria-modal="true" aria-labelledby="thesis-title"
        className="slide-in h-full w-full max-w-2xl overflow-y-auto border-l border-line bg-surface p-5"
        onClick={(e) => e.stopPropagation()} style={{ paddingTop: "max(20px, env(safe-area-inset-top, 0px))" }}>
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <h2 id="thesis-title" className="font-display text-xl font-semibold">{t.symbol} <span className="text-ink-muted">· {t.company}</span></h2>
            <div className="mt-2 flex flex-wrap items-center gap-2"><Position p={t.position} /><Conviction c={t.conviction} /><Status t={t} /><span className="meta">{t.analyst}</span></div>
          </div>
          <button type="button" onClick={onClose} className="focus-ring inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md hover:bg-surface-raised" aria-label="Close the thesis"><X className="h-5 w-5" aria-hidden /></button>
        </div>

        <p className="mt-4 text-base">{t.statement}</p>
        {t.flags.length > 0 && <div className="mt-3 flex flex-col gap-2">{t.flags.map((f) => <Notice key={f} tone="warning">{f}</Notice>)}</div>}

        <dl className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div><dt className="meta">Target and how it was reached</dt><dd className="text-sm">{t.target}</dd></div>
          <div><dt className="meta">Exit trigger: what would falsify it</dt><dd className="text-sm">{t.stop_trigger}</dd></div>
          <div><dt className="meta">Filed</dt><dd className="text-sm">{when(t.filed_at)} · ledger row {t.filed_seq}</dd></div>
          <div><dt className="meta">Review by</dt><dd className="text-sm">{day(t.review_by)}</dd></div>
        </dl>

        <h3 className="mt-6 text-sm font-semibold">Scorecard</h3>
        <div className="table-wrap mt-2"><table className="data-table">
          <thead><tr><th>Pillar</th><th>Expected</th><th>Status</th><th>Trend</th></tr></thead>
          <tbody>{t.scorecard.map((s) => (
            <tr key={s.pillar}><td className="font-medium">{s.pillar}</td><td>{s.expectation}</td>
              <td><Badge tone={PILLAR_TONE[s.status]}>{PILLAR_WORD[s.status]}</Badge></td>
              <td>{TREND_WORD[s.trend]}{s.last_update && <span className="meta block">as of {s.last_update}</span>}</td></tr>
          ))}</tbody>
        </table></div>

        <h3 className="mt-6 text-sm font-semibold">Risks that would invalidate it</h3>
        <ul className="mt-2 list-disc pl-5 text-sm">{t.risks.map((r) => <li key={r}>{r}</li>)}</ul>

        {t.catalysts.length > 0 && <>
          <h3 className="mt-6 text-sm font-semibold">Catalysts</h3>
          <ul className="mt-2 divide-y divide-line text-sm">{t.catalysts.map((c) => (
            <li key={`${c.date}-${c.event}`} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2">
              <span className="w-24 shrink-0 tabular-nums">{c.date}</span><span className="min-w-0 flex-1">{c.event}</span>
              <Badge tone={CAT_TONE[c.expected_impact]}>{c.expected_impact}</Badge><span className="meta w-20 text-right">{daysTo(c.days_to)}</span>
            </li>
          ))}</ul>
        </>}

        <h3 className="mt-6 text-sm font-semibold">Update log</h3>
        {t.log.length === 0 ? <p className="meta mt-2">No data point has been logged since the filing.</p> : (
          <ol className="mt-2 flex flex-col gap-3">{t.log.map((e) => (
            <li key={e.seq} className="rounded-md border border-line p-3 text-sm">
              <div className="flex flex-wrap items-center gap-2"><span className="tabular-nums font-medium">{e.date}</span>
                <Badge tone={IMPACT_TONE[e.impact]}>{e.impact}</Badge><Badge>{ACTION_WORD[e.action]}</Badge><Badge>{e.conviction} conviction</Badge>
                {e.outcome && <Badge tone={OUTCOME_TONE[e.outcome]}>{e.outcome}</Badge>}</div>
              <p className="mt-2">{e.data_point}</p>
              <p className="meta mt-1">{e.analyst} · logged {when(e.logged_at)} · row {e.seq}</p>
              {e.sources.length > 0 && <p className="meta mt-1">Sources: {e.sources.join("; ")}</p>}
            </li>
          ))}</ol>
        )}

        <h3 className="mt-6 text-sm font-semibold">Linked paper intents</h3>
        {t.links.length === 0 ? <p className="meta mt-2">No intent is linked. A thesis is research: it does not place an order, and an order needs the Router, the gates and the card.</p> : (
          <ul className="mt-2 divide-y divide-line text-sm">{t.links.map((l) => (
            <li key={l.intent_id} className="flex items-center justify-between gap-2 py-2"><span className="font-mono text-xs">{l.intent_id}</span>
              <Badge tone={l.verdict === "APPROVED" ? "good" : l.verdict ? "caution" : "neutral"}>{l.verdict ?? "No verdict on this WebHUD"}</Badge></li>
          ))}</ul>
        )}

        <h3 className="mt-6 text-sm font-semibold">Sources</h3>
        <ul className="mt-2 list-disc pl-5 text-sm">{t.sources.map((s) => <li key={s}>{s}</li>)}</ul>
        <p className="meta mt-6">Research by {t.analyst}, describing an observed reading of {t.company}. Not advice.</p>
      </div>
    </div>
  );
}

function EmptyDesk({ note }: { note?: string | null }) {
  const cmd = "uv run trading analyst file thesis.json";
  return (
    <Empty title="No analyst has filed a thesis on this host" action={<div className="flex flex-wrap items-center gap-2"><code className="rounded bg-surface-sunk px-2 py-1 font-mono text-xs">{cmd}</code><CopyButton text={cmd} label="Copy the command" /></div>}>
      <p>{note ?? "Nothing is shown in its place."} An analyst files a thesis in the equity-research thesis-tracker structure: a position, three to five pillars, the risks that would invalidate it, catalysts, a target, an exit trigger and its sources. <code className="font-mono text-xs">uv run trading analyst schema file</code> prints the form.</p>
    </Empty>
  );
}

function Board({ theses, onOpen }: { theses: AnalystThesis[]; onOpen: (id: string) => void }) {
  if (!theses.length) return <Empty title="Nothing here yet">No thesis has this status.</Empty>;
  return (
    <div className="table-wrap"><table className="data-table">
      <thead><tr><th>Thesis</th><th>View</th><th>Pillars</th><th>Next catalyst</th><th>Updated</th></tr></thead>
      <tbody>{theses.map((t) => {
        const next = t.catalysts.filter((c) => (c.days_to ?? -1) >= 0).sort((a, b) => a.date.localeCompare(b.date))[0];
        const counts = t.scorecard.reduce<Record<string, number>>((m, s) => ({ ...m, [s.status]: (m[s.status] ?? 0) + 1 }), {});
        return (
          <tr key={t.thesis_id}>
            <td>
              <button type="button" onClick={() => onOpen(t.thesis_id)} aria-label={`Read the ${t.symbol} thesis by ${t.analyst}`}
                className="focus-ring group -ml-1 flex min-h-[44px] items-center gap-1 rounded px-1 text-left">
                <span><span className="font-medium text-electric-text group-hover:underline">{t.symbol}</span>
                  <span className="meta block max-w-[14rem] truncate">{t.company}</span></span>
                <ChevronRight className="h-4 w-4 shrink-0 text-ink-muted group-hover:text-electric-text" aria-hidden />
              </button>
              <span className="meta block font-mono">{t.analyst}</span>
              {t.flags.length > 0 && <span className="mt-1 inline-block"><Badge tone="caution">{t.flags.length} {t.flags.length === 1 ? "flag" : "flags"}</Badge></span>}
            </td>
            <td><div className="flex flex-wrap gap-1"><Position p={t.position} /><Badge>{t.conviction}</Badge></div>{t.status === "closed" && <div className="mt-1"><Status t={t} /></div>}</td>
            <td className="text-sm">{(["on_track", "behind", "broken", "pending"] as const).filter((k) => counts[k]).map((k) => (
              <span key={k} className="block whitespace-nowrap">{counts[k]} {PILLAR_WORD[k].toLowerCase()}</span>))}</td>
            <td className="text-sm">{next ? <>{next.event}<span className="meta block whitespace-nowrap">{next.date} · {daysTo(next.days_to)}</span></> : <span className="meta">None dated</span>}</td>
            <td className="whitespace-nowrap text-sm">{when(t.updated_at)}</td>
          </tr>
        );
      })}</tbody>
    </table></div>
  );
}

export function AnalystDesk({ route }: PageProps) {
  const r = useAnalysts();
  const [params, setParams] = useSearchParams();
  const [tab, setTab] = useState<"open" | "closed">("open");
  const openId = params.get("thesis");
  const open = useMemo(() => r.data?.theses.find((t) => t.thesis_id === openId) ?? null, [r.data, openId]);
  const close = useCallback(() => setParams((p) => { p.delete("thesis"); return p; }, { replace: true }), [setParams]);
  const show = (id: string) => setParams((p) => { p.set("thesis", id); return p; });
  const d = r.data;
  const theses = d?.theses.filter((t) => t.status === tab) ?? [];
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note}
        right={<LinkButton variant="ghost" to="/app/analysts/catalysts">Catalyst calendar</LinkButton>} />
      {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The analyst desk" />}
      {!d && !r.error && <Loading label="Reading the thesis stream" />}
      {d && <>
        {!d.chain.ok && <div className="mb-4"><Notice tone="error" title="The thesis stream's chain is broken">{d.chain.detail}. It is reported, never repaired: a correction is a new CORRECTION row.</Notice></div>}
        {d.totals.theses === 0 ? <EmptyDesk note={d.note} /> : <>
          <Panel corners className="mb-4">
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <Stat label="Theses filed" value={d.totals.theses} sub={`${d.analysts.length} ${d.analysts.length === 1 ? "analyst" : "analysts"}`} />
              <Stat label="Open" value={d.totals.open} />
              <Stat label="Closed" value={d.totals.closed} sub={`${d.analysts.reduce((n, a) => n + a.confirmed, 0)} confirmed · ${d.analysts.reduce((n, a) => n + a.falsified, 0)} falsified`} />
              <Stat label="Ledger chain" value={d.chain.ok ? "Intact" : "Broken"} tone={d.chain.ok ? "good" : "bad"} sub="thesis stream" />
            </div>
          </Panel>
          <Panel title="Roster" meta="Each analyst's record, from closed theses only" className="mb-4">
            <ul className="grid grid-cols-1 gap-x-6 gap-y-3 sm:grid-cols-2 xl:grid-cols-3">{d.analysts.map((a) => (
              <li key={a.analyst} className="min-w-0 text-sm">
                <p className="truncate font-mono text-xs font-medium">{a.analyst}</p>
                <p className="meta mt-1">{a.filed} filed · {a.open} open · {a.updates} updates</p>
                <p className="mt-1">{a.closed === 0 ? <span className="meta">No thesis closed yet, so no record.</span> : `${a.confirmed} confirmed · ${a.falsified} falsified · ${a.inconclusive} inconclusive`}</p>
              </li>
            ))}</ul>
            <p className="meta mt-3">A small record is not a track record: a handful of theses says little about skill.</p>
          </Panel>
          <Tabs label="Theses" value={tab} onChange={setTab} tabs={[{ id: "open", label: "Open", count: d.totals.open }, { id: "closed", label: "Closed", count: d.totals.closed }]} />
          <TabPanel id={tab}><div className="panel"><Board theses={theses} onOpen={show} /></div></TabPanel>
          <p className="meta mt-4">{d.framing}</p>
        </>}
      </>}
      {open && <ThesisDrawer t={open} onClose={close} />}
      {openId && d && !open && <div className="mt-4"><Notice tone="warning" title="That thesis is not on this desk">{openId} is not in the thesis stream this WebHUD reads. <Link className="underline" to="/app/analysts" onClick={close}>Show the desk</Link>.</Notice></div>}
    </>
  );
}

export function Catalysts({ route }: PageProps) {
  const r = useResource<AnalystCalendar>("/v1/analysts/catalysts", 30000);
  const d = r.data;
  const rows: CalendarEntry[] = d?.catalysts ?? [];
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note}
        right={<LinkButton variant="ghost" to="/app/analysts">Analyst desk</LinkButton>} />
      {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The catalyst calendar" />}
      {!d && !r.error && <Loading />}
      {d && (rows.length === 0
        ? <Empty title="No catalyst is dated on an open thesis">{d.note ?? "A thesis lists the events that could prove or disprove it; they appear here, soonest first."}</Empty>
        : <div className="panel"><div className="table-wrap"><table className="data-table">
          <thead><tr><th>Date</th><th>When</th><th>Event</th><th>Expected</th><th>Name</th><th>Analyst</th></tr></thead>
          <tbody>{rows.map((c) => (
            <tr key={`${c.thesis_id}-${c.date}-${c.event}`}>
              <td className="whitespace-nowrap tabular-nums">{c.date}</td><td className="whitespace-nowrap">{daysTo(c.days_to)}</td>
              <td>{c.event}{c.notes && <span className="meta block">{c.notes}</span>}</td>
              <td><Badge tone={CAT_TONE[c.expected_impact]}>{c.expected_impact}</Badge></td>
              <td><Link className="font-medium text-electric-text underline-offset-2 hover:underline" to={`/app/analysts?thesis=${c.thesis_id}`}>{c.symbol}</Link><span className="meta block">{c.position}</span></td>
              <td className="font-mono text-xs">{c.analyst}</td>
            </tr>
          ))}</tbody>
        </table></div></div>)}
      {d && <p className="meta mt-4">{d.framing}</p>}
    </>
  );
}

/** The command centre's summary: what is open, what needs a look, and what is next. */
export function AnalystsPanel() {
  const r = useAnalysts();
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The analyst desk" />;
  if (!r.data) return <Loading />;
  const d = r.data;
  if (d.totals.theses === 0) return <><p className="meta">{d.note ?? "No analyst has filed a thesis on this host."}</p><LinkButton variant="quiet" to="/app/analysts" className="mt-2">Open the analyst desk</LinkButton></>;
  const open = d.theses.filter((t) => t.status === "open");
  const flagged = open.filter((t) => t.flags.length);
  const next = d.catalysts.filter((c) => (c.days_to ?? -1) >= 0)[0];
  return (
    <>
      <div className="grid grid-cols-3 gap-3">
        <Stat label="Open" value={d.totals.open} /><Stat label="Closed" value={d.totals.closed} />
        <Stat label="Need a look" value={flagged.length} tone={flagged.length ? "caution" : undefined} />
      </div>
      <ul className="mt-3 divide-y divide-line text-sm">{open.slice(0, 4).map((t) => (
        <li key={t.thesis_id}><Link to={`/app/analysts?thesis=${t.thesis_id}`} className="focus-ring flex min-h-[44px] items-center justify-between gap-2 py-2 hover:bg-surface-raised">
          <span className="min-w-0 truncate"><span className="font-medium">{t.symbol}</span> <span className="meta">{t.position} · {t.analyst}</span></span>
          {t.flags.length > 0 ? <Badge tone="caution">{t.flags.length} {t.flags.length === 1 ? "flag" : "flags"}</Badge> : <Badge>{t.conviction}</Badge>}
        </Link></li>
      ))}</ul>
      {next && <p className="meta mt-2">Next: {next.event} ({next.symbol}), {next.date} · {daysTo(next.days_to).toLowerCase()}.</p>}
      <LinkButton variant="quiet" to="/app/analysts" className="mt-2">Open the analyst desk</LinkButton>
    </>
  );
}
