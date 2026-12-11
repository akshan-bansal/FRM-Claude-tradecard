// The trade desk, read-only. What waits for the card, what the card decided, and whether each verdict
// and ledger stream checks out. Live mode, clearing the kill switch and placing an order are not here:
// they stay with the human on the host and the signature on the card.
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ShieldCheck } from "lucide-react";
import { useResource } from "../lib/api";
import { compact, num, pct } from "../lib/format";
import type { AppStatus, Binding, Prompt, PromptsList, Stats } from "../lib/types";
import { Badge, CheckMark, CopyButton, Empty, ErrorState, Loading, Notice, PageHeader, Panel, Stat, TabPanel, Tabs } from "../components/ui";
import { MeterCard, MeterGrid } from "../components/MeterChart";
import { LedgerBlock, PassbookTable, usePassbook, useLedger } from "./common";
import { AtlasAsk } from "./AtlasAsk";
import { BookCards } from "./Books";
import type { PageProps } from "../pages";

function useNow(ms = 1000) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const id = window.setInterval(() => setNow(Date.now()), ms); return () => window.clearInterval(id); }, [ms]);
  return now;
}

export function Expiry({ at }: { at: string }) {
  const now = useNow();
  const left = Math.round((new Date(at).getTime() - now) / 1000);
  if (left <= 0) return <Badge tone="caution">Expiring</Badge>;
  return <span className={`font-mono text-xs ${left < 15 ? "text-caution" : "text-ink-muted"}`} aria-label={`${left} seconds left`}>{left}s left</span>;
}

export function PromptCard({ p, full = false }: { p: Prompt; full?: boolean }) {
  return (
    <article className="rounded-md border border-line bg-surface-sunk p-4" aria-label={`${p.action} ${p.symbol}`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="font-display text-lg font-semibold">{p.action} {compact(p.shares)} {p.symbol}</p>
          <p className="meta">{p.broker} · {p.mode} · account {p.account} · {p.strategy}</p>
        </div>
        <Expiry at={p.expires_at} />
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
        <div><dt className="meta">Entry</dt><dd className="tabular-nums">{num(p.entry, 4)}</dd></div>
        <div><dt className="meta">Stop</dt><dd className="tabular-nums">{num(p.stop, 4)}</dd></div>
        <div><dt className="meta">Notional</dt><dd className="tabular-nums">{compact(p.notional_usd)}</dd></div>
        <div><dt className="meta">At risk</dt><dd className="tabular-nums">{compact(p.risk_dollars)}</dd></div>
      </dl>
      {p.thesis && <p className="mt-3 text-sm text-ink-muted">{p.thesis}</p>}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3">
        <p className="text-sm">Fingerprint <span className="font-mono text-base font-medium tracking-wide text-tele">{p.fingerprint || "—"}</span></p>
        <p className="meta">Compare with the card's screen, then decide on the card.</p>
      </div>
      {full && (
        <details className="mt-2">
          <summary className="focus-ring inline-flex min-h-[44px] cursor-pointer items-center text-sm text-electric-text">The exact bytes the card signs</summary>
          <div className="mt-1 flex items-center gap-1 rounded border border-line bg-carbon px-3">
            <code className="scroll-thin min-w-0 flex-1 overflow-x-auto whitespace-nowrap py-2 font-mono text-xs">{p.canonical}</code>
            <CopyButton text={p.canonical} />
          </div>
        </details>
      )}
    </article>
  );
}

export function Queue({ full = false, limit }: { full?: boolean; limit?: number }) {
  const r = useResource<PromptsList>("/v1/intents/pending", 3000);
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The queue" />;
  if (!r.data) return <Loading label="Reading the queue" />;
  const prompts = limit ? r.data.prompts.slice(0, limit) : r.data.prompts;
  if (!prompts.length) {
    return <Empty title="Nothing is waiting for the card">A prompt appears here only after the Router would already accept the order. Refreshes every 3 seconds.</Empty>;
  }
  return (
    <div className="flex flex-col gap-3" aria-live="polite">
      {prompts.map((p) => <PromptCard key={p.intent_id} p={p} full={full} />)}
      {limit && r.data.prompts.length > limit && <p className="meta">{r.data.prompts.length - limit} more on the trade desk.</p>}
    </div>
  );
}

export function LedgerChains() {
  const r = useLedger("limit=1");
  return (
    <>
      {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The ledger" />}
      {!r.data && !r.error && <Loading />}
      {r.data && (r.data.streams.length ? (
        <div className="table-wrap"><table className="data-table">
          <thead><tr><th>Stream</th><th>Chain</th><th className="num">Rows</th><th className="num">Files</th><th>Detail</th></tr></thead>
          <tbody>{r.data.streams.map((s) => (
            <tr key={s.stream}><td className="font-mono text-xs">{s.stream}</td>
              <td><span className="inline-flex items-center gap-1.5"><CheckMark ok={s.chain_ok} />{s.chain_ok ? "Intact" : "Broken"}</span></td>
              <td className="num">{s.rows}</td><td className="num">{s.files}</td><td className="meta">{s.chain_ok ? "" : s.detail}</td></tr>
          ))}</tbody>
        </table></div>
      ) : <Empty title="No ledger yet">{r.data.note ?? "No runner has written a ledger stream."}</Empty>)}
      <p className="meta mt-3">A broken chain is reported, never repaired. A correction is a new CORRECTION row.</p>
    </>
  );
}

function Integrity() {
  return (
    <div className="flex flex-col gap-4">
      <Panel title="Ledger chains" meta="Each stream's hash chain, recomputed from its rows on every read" corners>
        <LedgerChains />
      </Panel>
      <MeterGrid ids={["091", "092", "093", "094", "095", "096", "097", "098", "099", "100"]} title="Signing and audit meters" />
    </div>
  );
}

function AtlasTab() {
  const r = useResource<{ bindings: Binding[] }>("/v1/atlas/bindings");
  const [pick, setPick] = useState("083");
  const groups = new Map<string, Binding[]>();
  for (const b of r.data?.bindings ?? []) groups.set(b.group, [...(groups.get(b.group) ?? []), b]);
  return (
    <div className="flex flex-col gap-4">
    <Panel title="Ask the atlas" meta="A chart request in plain words" corners><AtlasAsk /></Panel>
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[320px_1fr]">
      <Panel title="All 120 meters" meta="Each bound to a chart and a question">
        {r.error && <ErrorState error={r.error} onRetry={r.reload} />}
        {!r.data && !r.error && <Loading />}
        <label htmlFor="atlas-pick" className="sr-only">Meter</label>
        <select id="atlas-pick" className="field" value={pick} onChange={(e) => setPick(e.target.value)}>
          {[...groups.entries()].map(([g, bs]) => (
            <optgroup key={g} label={g}>{bs.map((b) => <option key={b.meter} value={b.meter}>{b.meter} · {b.label}</option>)}</optgroup>
          ))}
        </select>
        <p className="meta mt-3">{r.data?.bindings.find((b) => b.meter === pick)?.question}</p>
      </Panel>
      <MeterCard key={pick} id={pick} />
    </div>
    </div>
  );
}

export default function TradeDesk({ route }: PageProps) {
  // A panel on the command centre links to its tab with ?tab=; the tab then lives in this state.
  const [params] = useSearchParams();
  const asked = params.get("tab");
  const [tab, setTab] = useState<"queue" | "passbook" | "books" | "integrity" | "atlas">(
    asked === "passbook" || asked === "books" || asked === "integrity" || asked === "atlas" ? asked : "queue");
  const stats = useResource<Stats>("/v1/stats", 10000);
  const status = useResource<AppStatus>("/v1/app/status", 15000);
  const pb = usePassbook(200);
  const s = stats.data;
  return (
    <>
      <PageHeader title={route.title} question={route.question}
        right={<Badge tone="info"><ShieldCheck className="h-3.5 w-3.5" aria-hidden />Read-only</Badge>} />
      <Notice tone="info" title="Decisions are made on the card">Compare the fingerprint here with the card's screen, then accept or decline on the card. Live mode, clearing a kill switch and placing an order stay with the human on the host.</Notice>
      {status.data && (status.data.kill.money || status.data.kill.paper) && (
        <div className="mt-3"><Notice tone={status.data.kill.money ? "error" : "warning"} title={status.data.kill.money ? "Money is halted" : "Paper is halted"}>
          Only a human clears a kill switch, on the host. Exits that only reduce a position still pass the gates.</Notice></div>
      )}
      <div className="panel mt-4 grid grid-cols-2 gap-4 p-4 sm:grid-cols-3 lg:grid-cols-6">
        <Stat label="Waiting" value={s?.intents_pending ?? "—"} sub="prompts" />
        <Stat label="Approved" value={s?.intents_approved ?? "—"} sub={s?.prompt_scope} />
        <Stat label="Declined" value={s?.intents_declined ?? "—"} />
        <Stat label="Expired" value={s?.intents_expired ?? "—"} tone={s && s.intents_expired > s.intents_approved ? "caution" : undefined} />
        <Stat label="Acceptance" value={pct(s?.acceptance_rate ?? null, 0, true)} />
        <Stat label="Gate refusals" value={s?.gate_rejections ?? "—"} sub={s?.last_gate_reason || undefined} />
      </div>
      <div className="mt-6">
        <Tabs label="Trade desk" value={tab} onChange={setTab} tabs={[
          { id: "queue", label: "Queue", count: s?.intents_pending },
          { id: "passbook", label: "Passbook", count: pb.data?.entries.length },
          { id: "books", label: "Books" },
          { id: "integrity", label: "Integrity" },
          { id: "atlas", label: "Atlas" },
        ]} />
        <TabPanel id={tab}>
          {tab === "queue" && <Queue full />}
          {tab === "passbook" && (pb.error ? <ErrorState error={pb.error} onRetry={pb.reload} /> : !pb.data ? <Loading /> : <div className="panel"><PassbookTable entries={pb.data.entries} /></div>)}
          {tab === "books" && <BookCards />}
          {tab === "integrity" && <Integrity />}
          {tab === "atlas" && <AtlasTab />}
        </TabPanel>
      </div>
      {tab === "queue" && <div className="mt-6"><LedgerBlock query="alerts=true&limit=20" title="Latest refusals and breaks" empty="No gate has refused and nothing has broken in the ledger." /></div>}
      {tab === "queue" && <MeterGrid ids={["083"]} title="Gate verdicts" />}
    </>
  );
}
