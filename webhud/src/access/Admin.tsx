import { useResource } from "../lib/api";
import { when } from "../lib/format";
import type { AppStatus, Passbook } from "../lib/types";
import { Badge, Command, ErrorState, Loading, PageHeader, Panel } from "../components/ui";
import { MeterGrid } from "../components/MeterChart";
import type { PageProps } from "../pages";

export default function Admin({ route }: PageProps) {
  const st = useResource<AppStatus>("/v1/app/status", 15000);
  const pb = useResource<Passbook>("/v1/passbook?limit=500");
  const cards = new Map<string, { n: number; last: string; verdict: string }>();
  for (const e of pb.data?.entries ?? []) {
    if (!e.card_id) continue;
    const c = cards.get(e.card_id);
    if (!c) cards.set(e.card_id, { n: 1, last: e.resolved_at, verdict: e.verdict });
    else c.n += 1;
  }
  return (
    <>
      <PageHeader title={route.title} question={route.question} note="Tokens and cards are changed on the host. This page shows what is configured; it changes nothing." />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel title="Tokens" corners>
          {st.error && <ErrorState error={st.error} onRetry={st.reload} />}
          {!st.data && !st.error && <Loading />}
          {st.data && (
            <ul className="divide-y divide-line text-sm">
              <li className="flex items-center justify-between gap-2 py-3"><span><span className="font-medium">Full</span><span className="meta block">Every /v1 route and this app</span></span>
                {st.data.tokens.full ? <Badge tone="good">Required</Badge> : <Badge tone="bad">Off: every route is open</Badge>}</li>
              <li className="flex items-center justify-between gap-2 py-3"><span><span className="font-medium">Metrics</span><span className="meta block">/metrics, /v1/device, the HUD page</span></span>
                {st.data.tokens.read ? <Badge tone="good">Set</Badge> : <Badge>Not set</Badge>}</li>
              <li className="flex items-center justify-between gap-2 py-3"><span><span className="font-medium">Bridge</span><span className="meta block">/v1/bridge/prompts for the Port.os agent</span></span>
                <Badge>Set on the host with --bridge-token-file</Badge></li>
            </ul>
          )}
        </Panel>
        <Panel title="Cards" meta={st.data ? `${st.data.cards ?? "unknown"} registered` : undefined}>
          {pb.error && <ErrorState error={pb.error} onRetry={pb.reload} />}
          {cards.size === 0 && !pb.error && <p className="meta">No verdict in the passbook names a card yet.</p>}
          {cards.size > 0 && (
            <div className="table-wrap"><table className="data-table">
              <thead><tr><th>Card</th><th className="num">Verdicts</th><th>Latest</th></tr></thead>
              <tbody>{[...cards.entries()].map(([id, c]) => <tr key={id}><td className="font-mono text-xs">{id}</td><td className="num">{c.n}</td><td>{c.verdict} · {when(c.last)}</td></tr>)}</tbody>
            </table></div>
          )}
          <div className="mt-4 flex flex-col gap-2">
            <p className="meta">To revoke a card, on the host:</p>
            <Command>{"curl -X DELETE -H \"Authorization: Bearer $(cat secrets/webhud_token)\" http://127.0.0.1:8787/v1/card/CARD_ID"}</Command>
          </div>
        </Panel>
      </div>
      <MeterGrid ids={route.meters} title="Signing and access meters" />
    </>
  );
}
