// Module pages that read journals, the ledger or the WebHUD's other routes, beside their meters.
import { useState } from "react";
import { X } from "lucide-react";
import { useResource } from "../lib/api";
import { ago, compact, when } from "../lib/format";
import type { AppStatus, BridgePrompts, Conviction } from "../lib/types";
import { Badge, Button, CheckMark, Empty, ErrorState, Loading, Notice, PageHeader, Panel } from "../components/ui";
import { MeterGrid } from "../components/MeterChart";
import { LedgerBlock, PassbookTable, useLedger, usePassbook } from "./common";
import { useFocusTrap } from "../components/useFocusTrap";
import type { PageProps } from "../pages";

export function Execution({ route }: PageProps) {
  const pb = usePassbook(100);
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      <section aria-label="Card verdicts">
        <h2 className="mb-3 text-base font-semibold">Card verdicts</h2>
        {pb.error && <ErrorState error={pb.error} onRetry={pb.reload} what="The passbook" />}
        {!pb.data && !pb.error && <Loading />}
        {pb.data && <div className="panel"><PassbookTable entries={pb.data.entries} /></div>}
      </section>
      <div className="mt-6">
        <LedgerBlock title="Broker events" query="event=BROKER_SUBMITTED,BROKER_REJECTED,BROKER_ERROR,FILLED,EXECUTION_REPORTED,CANCEL_REQUESTED,CANCELLED,CANCEL_FAILED&limit=100"
          empty="No order has reached a broker in this ledger yet. Paper sessions fill locally and journal their fills." />
      </div>
      <MeterGrid ids={route.meters} title="Execution meters" />
    </>
  );
}

export function Costs({ route }: PageProps) {
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      <Notice tone="info" title="Nothing to pay here">There is no plan or invoice. Commissions and spreads are paid to the broker, and the journals record them per fill.</Notice>
      <MeterGrid ids={route.meters} title="Recorded costs" />
    </>
  );
}

function ConvictionView({ withMatrix }: { withMatrix: boolean }) {
  const r = useResource<Conviction>("/v1/conviction-matrix", 60000);
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The conviction matrix" />;
  if (!r.data) return <Loading />;
  const tiers = Object.entries(r.data.tiers).sort((a, b) => a[1].localeCompare(b[1]) || a[0].localeCompare(b[0]));
  const robust = tiers.filter(([, t]) => t === "robust").length;
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_1.2fr]">
      <Panel title="Tiers" meta={`${robust} robust · ${tiers.length - robust} on watch`} corners>
        <ul className="grid grid-cols-2 gap-x-4 sm:grid-cols-3">
          {tiers.map(([sym, t]) => (
            <li key={sym} className="flex items-center justify-between gap-2 border-b border-line py-2 text-sm">
              <span className="font-mono text-xs">{sym}</span><Badge tone={t === "robust" ? "good" : "caution"}>{t}</Badge>
            </li>
          ))}
        </ul>
        <p className="meta mt-3">From {r.data.source ?? "the walk-forward table"}{r.data.updated_at ? ` · ${when(r.data.updated_at)}` : ""}.</p>
      </Panel>
      {withMatrix && (
        <Panel title="Out-of-sample scores" meta={r.data.metric}>
          <div className="table-wrap"><table className="data-table">
            <thead><tr><th>Symbol</th>{r.data.strategies.map((s) => <th key={s} className="num">{s}</th>)}</tr></thead>
            <tbody>{r.data.symbols.map((sym, i) => (
              <tr key={sym}><td className="font-mono text-xs">{sym}</td>
                {r.data!.matrix[i].map((v, j) => <td key={j} className="num">{v === null ? <span className="text-ink-muted">not scored</span> : compact(v)}</td>)}</tr>
            ))}</tbody>
          </table></div>
          <p className="meta mt-3">{r.data.note}</p>
        </Panel>
      )}
    </div>
  );
}

export function Lab({ route }: PageProps) {
  return (<><PageHeader title={route.title} question={route.question} /><ConvictionView withMatrix /><MeterGrid ids={route.meters} title="Research meters" /></>);
}

export function Models({ route }: PageProps) {
  return (<><PageHeader title={route.title} question={route.question} /><ConvictionView withMatrix={false} /><MeterGrid ids={route.meters} title="Model meters" /></>);
}

export function Alerts({ route }: PageProps) {
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      <LedgerBlock query="alerts=true&limit=200" title="Refusals, halts and breaks" empty="No gate refused, nothing halted and no reconciliation broke in this ledger." />
      <MeterGrid ids={route.meters} title="Alert meters" />
    </>
  );
}

function IntelDrawer({ ref_, onClose }: { ref_: string; onClose: () => void }) {
  const r = useResource<Record<string, unknown>>(`/v1/intel/${encodeURIComponent(ref_)}`);
  const trap = useFocusTrap<HTMLDivElement>(onClose);
  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-carbon/70" onClick={onClose}>
      <div ref={trap} role="dialog" aria-modal="true" aria-labelledby="intel-title" className="slide-in h-full w-full max-w-lg overflow-y-auto border-l border-line bg-surface p-5"
        onClick={(e) => e.stopPropagation()} style={{ paddingTop: "max(20px, env(safe-area-inset-top, 0px))" }}>
        <div className="flex items-start justify-between gap-2">
          <h2 id="intel-title" className="font-display text-lg font-semibold">Write-up <span className="font-mono text-sm text-ink-muted">{ref_}</span></h2>
          <button type="button" onClick={onClose} className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded-md hover:bg-surface-raised" aria-label="Close the write-up"><X className="h-5 w-5" aria-hidden /></button>
        </div>
        {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The write-up" />}
        {!r.data && !r.error && <Loading />}
        {r.data && (
          <dl className="mt-4 flex flex-col gap-3">
            {Object.entries(r.data).map(([k, v]) => (
              <div key={k}><dt className="meta">{k}</dt><dd className="whitespace-pre-wrap break-words text-sm">{typeof v === "string" ? v : JSON.stringify(v, null, 2)}</dd></div>
            ))}
          </dl>
        )}
        <p className="meta mt-6">Research, not advice: the clauses describe observed signal state.</p>
      </div>
    </div>
  );
}

export function Intel({ route }: PageProps) {
  const pb = usePassbook(200);
  const [open, setOpen] = useState<string | null>(null);
  const withRef = (pb.data?.entries ?? []).filter((e) => e.intel_ref);
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      {pb.error && <ErrorState error={pb.error} onRetry={pb.reload} what="The passbook" />}
      {!pb.data && !pb.error && <Loading />}
      {pb.data && (withRef.length
        ? <div className="panel"><PassbookTable entries={withRef} extra={(e) => <Button variant="ghost" onClick={() => setOpen(e.intel_ref)}>Read</Button>} /></div>
        : <Empty title="No prompt carried a write-up">When the VS engine composes a thesis it saves a write-up under state/intel_writeups, and the prompt names it.</Empty>)}
      {open && <IntelDrawer ref_={open} onClose={() => setOpen(null)} />}
      <MeterGrid ids={route.meters} title="Intel meters" />
    </>
  );
}

export function Replay({ route }: PageProps) {
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      <LedgerBlock query="event=RISK_CHECK,RISK_TRIMMED,RISK_REJECTED,KILL_SWITCH_TRIPPED&limit=200" title="Gate decisions and what each one observed"
        empty="No gate decision is in this ledger yet." />
      <MeterGrid ids={route.meters} title="Gate meters" />
    </>
  );
}

export function Allocation({ route }: PageProps) {
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      <LedgerBlock query="event=ALLOCATION_REFRESHED,SESSION_PLAN&limit=100" title="Allocations and session plans"
        empty="No allocation was refreshed in this ledger yet." />
      <MeterGrid ids={route.meters} title="Allocation meters" />
    </>
  );
}

export function Providers({ route }: PageProps) {
  const ib = useResource<Record<string, unknown>>("/v1/ib/access", 60000);
  const st = useResource<AppStatus>("/v1/app/status", 30000);
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel title="Who carries what" corners>
          <ul className="divide-y divide-line text-sm">
            <li className="py-3"><p className="font-medium">Interactive Brokers</p><p className="meta">Every equity listing and derivatives. Transport per region: TWS, Client Portal or the connector. Reads fall back across transports; orders never do.</p></li>
            <li className="py-3"><p className="font-medium">Kraken</p><p className="meta">Crypto only. Each broker refuses the other's asset class.</p></li>
          </ul>
          {st.data && <p className="meta mt-3">This host: mode {String(st.data.settings.execution_mode ?? "unknown")}, home currency {String(st.data.settings.account_currency ?? "unknown")}, daemon venue {String(st.data.settings.autonomous_venue || "none")}.</p>}
        </Panel>
        <Panel title="IB transports" meta="As this WebHUD last probed them">
          {ib.error && <ErrorState error={ib.error} onRetry={ib.reload} />}
          {!ib.data && !ib.error && <Loading />}
          {ib.data && (
            <dl className="grid grid-cols-1 gap-2 text-sm">
              {Object.entries(ib.data).map(([k, v]) => <div key={k} className="flex flex-wrap justify-between gap-2 border-b border-line py-1.5"><dt className="font-mono text-xs">{k}</dt><dd className="break-all text-ink-muted">{v === null || v === "" ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v)}</dd></div>)}
            </dl>
          )}
        </Panel>
      </div>
      <MeterGrid ids={route.meters} title="Market data meters" />
    </>
  );
}

export function Freshness({ route }: PageProps) {
  const st = useResource<AppStatus>("/v1/app/status", 15000);
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      <Panel title="Journals" meta="When each was last written" corners>
        {st.error && <ErrorState error={st.error} onRetry={st.reload} />}
        {!st.data && !st.error && <Loading />}
        {st.data && (st.data.journals.length ? (
          <div className="table-wrap"><table className="data-table">
            <thead><tr><th>Journal</th><th>Last written</th><th>State</th></tr></thead>
            <tbody>{st.data.journals.map((j) => (
              <tr key={j.name}><td className="font-mono text-xs">{j.name}</td><td>{ago(j.age_s)}</td>
                <td>{j.age_s === null ? <Badge>Not written</Badge> : j.age_s > 3600 ? <Badge tone="caution">Over an hour old</Badge> : <Badge tone="good">Fresh</Badge>}</td></tr>
            ))}</tbody>
          </table></div>
        ) : <Empty title="No state directory">Start the WebHUD with --state-dir so it can read the journals.</Empty>)}
      </Panel>
      <MeterGrid ids={route.meters} title="Freshness meters" />
    </>
  );
}

export function Bridge({ route }: PageProps) {
  const r = useResource<BridgePrompts>("/v1/bridge/prompts", 5000);
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The bridge" />}
      {!r.data && !r.error && <Loading />}
      {r.data && (
        <Panel title="As the card shows it" meta={`Bridge contract v${r.data.bridge_version} · cut from the signed bytes`} corners>
          {r.data.prompts.length ? (
            <ul className="flex flex-col gap-3">
              {r.data.prompts.map((p, i) => (
                <li key={i} className="rounded-md border border-line bg-surface-sunk p-3">
                  <dl className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-4">
                    {Object.entries(p).slice(0, 12).map(([k, v]) => <div key={k} className="min-w-0"><dt className="meta">{k}</dt><dd className="truncate font-mono text-xs">{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd></div>)}
                  </dl>
                </li>
              ))}
            </ul>
          ) : <Empty title="Nothing on the card's screen">The Port.os agent reads this with its own bridge token, which opens nothing else.</Empty>}
          {r.data.unrenderable.length > 0 && <p className="meta mt-3">{r.data.unrenderable.length} prompt(s) could not be cut for the card's screen.</p>}
        </Panel>
      )}
    </>
  );
}

export function LedgerPage({ route }: PageProps) {
  const r = useLedger("limit=50");
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      <Panel title="Streams" corners>
        {r.error && <ErrorState error={r.error} onRetry={r.reload} />}
        {!r.data && !r.error && <Loading />}
        {r.data && (r.data.streams.length ? (
          <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {r.data.streams.map((s) => (
              <li key={s.stream} className="rounded-md border border-line bg-surface-sunk p-3">
                <p className="flex items-center justify-between gap-2"><span className="font-mono text-sm">{s.stream}</span><span className="inline-flex items-center gap-1.5 text-sm"><CheckMark ok={s.chain_ok} />{s.chain_ok ? "Chain intact" : "Chain broken"}</span></p>
                <p className="meta mt-1">{s.rows} rows in {s.files} file{s.files === 1 ? "" : "s"} · last {when(s.last_ts)}</p>
                {!s.chain_ok && <p className="mt-1 text-xs text-bad-text">{s.detail}</p>}
              </li>
            ))}
          </ul>
        ) : <Empty title="No ledger yet">{r.data.note}</Empty>)}
      </Panel>
      <div className="mt-6"><LedgerBlock query="limit=50" title="Newest rows" empty="No rows yet." /></div>
      <MeterGrid ids={route.meters} title="Ledger meters" />
    </>
  );
}
