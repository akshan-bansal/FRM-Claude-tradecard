import { useState } from "react";
import { useResource } from "../lib/api";
import { compact, when } from "../lib/format";
import type { Ledger, LedgerRow, Passbook, PassbookEntry } from "../lib/types";
import { Badge, Empty, ErrorState, Loading, PageHeader } from "../components/ui";
import { MeterGrid } from "../components/MeterChart";
import type { PageProps } from "../pages";

/** A page whose picture is its meters: the contract names them, the journals draw them. */
export function MeterPage({ route }: PageProps) {
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      <MeterGrid ids={route.meters} title={`${route.meters.length} meters`} />
    </>
  );
}

const EVENT_TONE: [RegExp, "good" | "bad" | "caution" | "info"][] = [
  [/REJECTED|ERROR|FAILED|BREAK|TRIPPED|DECLINED/, "bad"],
  [/TRIMMED|EXPIRED|CORRECTION|CLEARED/, "caution"],
  [/FILLED|APPROVED|SIGNED|EXECUTION_REPORTED/, "good"],
  [/.*/, "info"],
];
export function eventTone(e: string) { return EVENT_TONE.find(([re]) => re.test(e))?.[1] ?? "info"; }

function payloadText(p: LedgerRow["payload"]): string {
  return Object.entries(p).slice(0, 6).map(([k, v]) => `${k}: ${typeof v === "number" ? compact(v) : String(v)}`).join(" · ");
}

export function LedgerTable({ rows, empty }: { rows: LedgerRow[]; empty: string }) {
  const [open, setOpen] = useState<string | null>(null);
  if (!rows.length) return <Empty title="No rows">{empty}</Empty>;
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead><tr><th>Time</th><th>Event</th><th>Stream</th><th>Intent</th><th>Payload</th></tr></thead>
        <tbody>
          {rows.map((r) => {
            const key = `${r.stream}-${r.seq}`;
            const text = payloadText(r.payload);
            return (
              <tr key={key}>
                <td className="whitespace-nowrap">{when(r.ts)}</td>
                <td><Badge tone={eventTone(r.event)}>{r.event}</Badge></td>
                <td className="font-mono text-xs">{r.stream} #{r.seq}</td>
                <td className="max-w-[160px] truncate font-mono text-xs" title={r.intent_id ?? ""}>{r.intent_id ?? "—"}</td>
                <td className="min-w-[220px] text-ink-muted">
                  {text.length > 90 && open !== key ? <>{text.slice(0, 90)}… <button type="button" className="focus-ring text-electric-text hover:underline" onClick={() => setOpen(key)}>More</button></> : text || "—"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function useLedger(query: string, poll = 15000) {
  return useResource<Ledger>(`/v1/app/ledger${query ? `?${query}` : ""}`, poll);
}

export function LedgerBlock({ query, empty, title }: { query: string; empty: string; title?: string }) {
  const r = useLedger(query);
  return (
    <section aria-label={title ?? "Ledger"}>
      {title && <h2 className="mb-3 text-base font-semibold">{title}</h2>}
      {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The ledger" />}
      {!r.data && !r.error && <Loading />}
      {r.data && <>
        {r.data.note && <p className="meta mb-2">{r.data.note}</p>}
        <div className="panel"><LedgerTable rows={r.data.rows} empty={empty} /></div>
        {r.data.total !== undefined && r.data.total > r.data.rows.length && <p className="meta mt-2">Showing the newest {r.data.rows.length} of {r.data.total}.</p>}
      </>}
    </section>
  );
}

export function verdictTone(v: string) {
  return /approv|accept/i.test(v) ? "good" : /declin|reject/i.test(v) ? "bad" : /expir/i.test(v) ? "caution" : "neutral";
}

export function PassbookTable({ entries, extra }: { entries: PassbookEntry[]; extra?: (e: PassbookEntry) => React.ReactNode }) {
  if (!entries.length) return <Empty title="No verdicts yet">The passbook fills as the card answers prompts, or as they expire.</Empty>;
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead><tr><th>Resolved</th><th>Verdict</th><th>Order</th><th className="num">Notional</th><th>Strategy</th><th>Card</th><th>Fingerprint</th>{extra && <th><span className="sr-only">More</span></th>}</tr></thead>
        <tbody>{entries.map((e) => (
          <tr key={e.intent_id}>
            <td className="whitespace-nowrap">{when(e.resolved_at)}</td>
            <td><Badge tone={verdictTone(e.verdict)}>{e.verdict}</Badge></td>
            <td className="whitespace-nowrap">{e.action} {compact(e.shares)} {e.symbol} <span className="meta">on {e.broker}</span></td>
            <td className="num">{compact(e.notional_usd)}</td>
            <td>{e.strategy}</td>
            <td className="font-mono text-xs">{e.card_id ?? "—"}</td>
            <td className="font-mono text-xs">{e.fingerprint || "—"}</td>
            {extra && <td>{extra(e)}</td>}
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function usePassbook(limit = 100) {
  return useResource<Passbook>(`/v1/passbook?limit=${limit}`, 20000);
}
