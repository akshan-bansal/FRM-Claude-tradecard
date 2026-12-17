import { useResource } from "../lib/api";
import { useSession } from "../lib/session";
import { ago } from "../lib/format";
import type { AppStatus } from "../lib/types";
import { CheckMark, Command, ErrorState, Loading, PageHeader, Panel } from "../components/ui";
import { MeterGrid } from "../components/MeterChart";
import type { PageProps } from "../pages";

export function StatusChecks({ status }: { status: AppStatus }) {
  return (
    <ul className="divide-y divide-line">
      {status.checks.map((c) => (
        <li key={c.id} className="flex items-start gap-3 py-3">
          <span className="mt-0.5"><CheckMark ok={c.ok} /></span>
          <div className="min-w-0 flex-1">
            <p className="flex flex-wrap items-baseline justify-between gap-2"><span className="font-medium">{c.label}</span><span className="meta break-all">{c.detail}</span></p>
            {c.fix && (/^(cd |python|uv |npm |docker|trading )/.test(c.fix) ? <div className="mt-2"><Command>{c.fix}</Command></div> : <p className="meta mt-1">{c.fix}</p>)}
          </div>
        </li>
      ))}
    </ul>
  );
}

export default function Console({ route }: PageProps) {
  const s = useSession();
  const r = useResource<AppStatus>("/v1/app/status", 10000);
  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The host status" />}
      {!r.data && !r.error && <Loading />}
      {r.data && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1.4fr_1fr]">
          <Panel title="Checks" meta={`Read ${ago((Date.now() - new Date(r.data.checked_at).getTime()) / 1000)}`} corners><StatusChecks status={r.data} /></Panel>
          <div className="flex min-w-0 flex-col gap-4">
            <Panel title="This WebHUD">
              <dl className="grid grid-cols-2 gap-3 text-sm">
                <div><dt className="meta">Version</dt><dd className="font-mono">{s.who?.version ?? "—"}</dd></div>
                <div><dt className="meta">API</dt><dd className="font-mono">{s.who?.spec_version ?? "—"}</dd></div>
                <div><dt className="meta">Route contract</dt><dd className="font-mono">{s.who?.contract ?? "—"}</dd></div>
                <div><dt className="meta">Session</dt><dd className="truncate font-mono">{r.data.session_id ?? "none"}</dd></div>
                <div className="col-span-2"><dt className="meta">App database</dt><dd className="break-all font-mono text-xs">{r.data.app_db ? `${r.data.app_db.backend} · ${r.data.app_db.where} · schema ${r.data.app_db.schema_version}` : "none"}</dd></div>
              </dl>
            </Panel>
            <Panel title="Journals" meta="Last written">
              <ul className="divide-y divide-line text-sm">
                {r.data.journals.map((j) => <li key={j.name} className="flex justify-between gap-2 py-2"><span className="font-mono text-xs">{j.name}</span><span className="text-ink-muted">{ago(j.age_s)}</span></li>)}
                {!r.data.journals.length && <li className="meta py-2">No state directory, so no journals to read.</li>}
              </ul>
            </Panel>
          </div>
        </div>
      )}
      <MeterGrid ids={route.meters} title="Operations meters" />
    </>
  );
}
