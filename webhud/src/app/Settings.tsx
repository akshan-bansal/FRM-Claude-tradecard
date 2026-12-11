import { useState } from "react";
import { ApiError, useResource } from "../lib/api";
import { usePrefs } from "../lib/prefs";
import { useSession } from "../lib/session";
import { ROUTES } from "../lib/contract";
import type { Books, Prefs } from "../lib/types";
import { bookLabel } from "../shell/AppShell";
import { Button, ErrorState, Notice, PageHeader, Panel, Segmented } from "../components/ui";
import type { PageProps } from "../pages";

export default function Settings({ route }: PageProps) {
  const { prefs, save, error: loadError } = usePrefs();
  const s = useSession();
  const books = useResource<Books>("/v1/books");
  const [saving, setSaving] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  const change = async (key: keyof Prefs, value: Prefs[keyof Prefs]) => {
    setSaving(key);
    setError(null);
    try {
      await save({ [key]: value } as Partial<Prefs>);
      setSaved(key);
    } catch (e) {
      setError(e instanceof ApiError ? e : new ApiError(0, "/v1/app/prefs", String(e)));
    } finally { setSaving(null); }
  };
  const status = (key: string) => (saving === key ? "Saving" : saved === key ? "Saved on the WebHUD" : "");

  return (
    <>
      <PageHeader title={route.title} question={route.question} />
      {loadError?.status === 503 && <div className="mb-4"><Notice tone="warning" title="Preferences cannot be kept on this WebHUD">{loadError.message}</Notice></div>}
      {error && <div className="mb-4"><ErrorState error={error} what="That preference" /></div>}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1.3fr_1fr]">
        <Panel title="This app" meta="Kept in the WebHUD's app database, for every tab on this host" corners>
          <div className="flex flex-col divide-y divide-line">
            <div className="flex flex-wrap items-center justify-between gap-3 py-3">
              <div><p className="font-medium">Theme</p><p className="meta" aria-live="polite">{status("theme") || "The app defaults to Space. The public site is always Day."}</p></div>
              <Segmented label="Theme" value={prefs.theme} onChange={(v) => void change("theme", v)}
                options={[{ value: "dark", label: "Space" }, { value: "light", label: "Day" }, { value: "system", label: "System" }]} />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3 py-3">
              <div><p className="font-medium">Density</p><p className="meta" aria-live="polite">{status("density") || "Compact fits more rows."}</p></div>
              <Segmented label="Density" value={prefs.density} onChange={(v) => void change("density", v)}
                options={[{ value: "comfortable", label: "Comfortable" }, { value: "compact", label: "Compact" }]} />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3 py-3">
              <label htmlFor="pref-book" className="min-w-0"><span className="block font-medium">Book to open on</span><span className="meta" aria-live="polite">{status("default_book") || "The top bar shows this book first."}</span></label>
              <select id="pref-book" className="field max-w-xs" value={prefs.default_book ?? ""} onChange={(e) => void change("default_book", e.target.value || null)}>
                <option value="">The first book</option>
                {(books.data?.books ?? []).map((b) => <option key={b.session_id} value={b.session_id}>{bookLabel(b)}</option>)}
              </select>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3 py-3">
              <label htmlFor="pref-home" className="min-w-0"><span className="block font-medium">Page after connecting</span><span className="meta" aria-live="polite">{status("home") || "Where the app opens."}</span></label>
              <select id="pref-home" className="field max-w-xs" value={prefs.home} onChange={(e) => void change("home", e.target.value)}>
                {ROUTES.filter((r) => r.section === "app").map((r) => <option key={r.path} value={r.path}>{r.title}</option>)}
              </select>
            </div>
          </div>
        </Panel>
        <div className="flex flex-col gap-4">
          <Panel title="This tab">
            <dl className="grid grid-cols-2 gap-3 text-sm">
              <div><dt className="meta">Access</dt><dd>{s.state === "open" ? "Open WebHUD" : s.state === "full" ? "Full token" : s.state === "read" ? "Metrics token" : "Not connected"}</dd></div>
              <div><dt className="meta">WebHUD</dt><dd className="font-mono">{s.who?.version ?? "—"}</dd></div>
              <div><dt className="meta">API</dt><dd className="font-mono">{s.who?.spec_version ?? "—"}</dd></div>
              <div><dt className="meta">Route contract</dt><dd className="font-mono">{s.who?.contract ?? "—"}</dd></div>
            </dl>
            {s.state !== "open" && <div className="mt-4"><Button variant="ghost" onClick={s.lock}>Lock this tab</Button></div>}
          </Panel>
          <Panel title="What is not here">
            <p className="text-sm text-ink-muted">Execution mode, the autonomous account and the kill switch are set on the host, by the human, in config/trading.yaml and .env. No setting on this page can reach them.</p>
          </Panel>
        </div>
      </div>
    </>
  );
}
