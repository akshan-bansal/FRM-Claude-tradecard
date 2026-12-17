// A chart request in plain words, drawn from the journals. The WebHUD reads the request or refuses it with
// the meters it might have meant (422); it never guesses. Read-only: GET /v1/atlas/query.
import { useId, useState, type FormEvent } from "react";
import { Search } from "lucide-react";
import { api, ApiError } from "../lib/api";
import type { MeterChart } from "../lib/types";
import { Button, ErrorState, Notice } from "../components/ui";
import { MeterPlot } from "../components/MeterChart";

interface Answer {
  query: { text: string; window: string; agg: string | null; meters: string[] };
  layout: "overlay" | "multiples" | "table";
  series: (MeterChart & { figure?: { label: string; value: number | string | null; unit?: string } | null })[];
  notes: string[];
}
interface Refusal { refused: string; candidates: { meter?: string; label?: string; group?: string }[] }

const EXAMPLES = ["equity this week", "gate refusals today", "card acceptance last 24 hours"];

function figure(v: number | string | null | undefined, unit?: string): string {
  if (v === null || v === undefined) return "—";
  const n = typeof v === "number" ? (Math.abs(v) >= 1000 ? v.toLocaleString(undefined, { maximumFractionDigits: 0 }) : String(Math.round(v * 100) / 100)) : v;
  return unit ? `${n} ${unit}` : String(n);
}

export function AtlasAsk({ compact = false }: { compact?: boolean }) {
  const id = useId();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  async function ask(q: string) {
    const t = q.trim();
    if (!t) return;
    setBusy(true); setError(null); setRefusal(null);
    try {
      setAnswer(await api.get<Answer>(`/v1/atlas/query?q=${encodeURIComponent(t)}`));
    } catch (e) {
      setAnswer(null);
      if (e instanceof ApiError && e.status === 422 && e.detail && typeof e.detail === "object" && "refused" in e.detail) setRefusal(e.detail as Refusal);
      else setError(e instanceof ApiError ? e : new ApiError(0, "/v1/atlas/query", String(e)));
    } finally { setBusy(false); }
  }
  const submit = (e: FormEvent) => { e.preventDefault(); void ask(text); };

  return (
    <div className="flex flex-col gap-3">
      <form onSubmit={submit} className="flex flex-wrap items-end gap-2">
        <div className="min-w-0 flex-1 basis-56">
          <label htmlFor={id} className="mb-1 block text-sm font-medium">What should the atlas draw?</label>
          <input id={id} className="field w-full" value={text} onChange={(e) => setText(e.target.value)} maxLength={300}
            placeholder="e.g. equity and drawdown this week" autoComplete="off" />
        </div>
        <Button type="submit" busy={busy}><Search className="h-4 w-4" aria-hidden />Draw it</Button>
      </form>
      {!answer && !refusal && !error && (
        <div>
          <p className="meta">Try one of these. Read from the journals; a request it cannot read is refused, not guessed.</p>
          <ul className="mt-2 flex flex-wrap gap-2">
            {EXAMPLES.map((x) => (
              <li key={x}><button type="button" className="focus-ring inline-flex min-h-[44px] items-center rounded-md border border-line px-3 text-sm text-electric-text hover:bg-surface-raised" onClick={() => { setText(x); void ask(x); }}>{x}</button></li>
            ))}
          </ul>
        </div>
      )}
      {error && <ErrorState error={error} what="The atlas query" />}
      {refusal && (
        <Notice tone="warning" title="The atlas could not read that">
          <p>{refusal.refused}</p>
          {refusal.candidates.length > 0 && (
            <div className="mt-2"><p>Did you mean:</p>
              <ul className="mt-1 flex flex-wrap gap-2">{refusal.candidates.slice(0, 5).map((c, i) => (
                <li key={`${c.meter}-${i}`}><button type="button" className="focus-ring inline-flex min-h-[44px] items-center rounded-md border border-line px-3 text-sm text-electric-text hover:bg-surface-raised"
                  onClick={() => { const q = c.label ?? c.meter ?? ""; setText(q); void ask(q); }}>{c.label ?? c.meter}</button></li>
              ))}</ul>
            </div>
          )}
        </Notice>
      )}
      {answer && (
        <div className="flex flex-col gap-3" aria-live="polite">
          <p className="meta">Read as {answer.series.map((x) => x.label).join(", ")} over {answer.query.window}{answer.query.agg ? `, the ${answer.query.agg}` : ""}. Each meter has its own chart, so mixed units never share an axis.</p>
          {answer.notes.map((n) => <p key={n} className="meta">{n}</p>)}
          <div className={`grid grid-cols-1 gap-3 ${compact ? "" : "md:grid-cols-2"}`}>
            {answer.series.map((s) => (
              <section key={s.meter} className="panel flex min-w-0 flex-col gap-2 p-3" aria-label={s.label}>
                <header className="flex items-start justify-between gap-2">
                  <div className="min-w-0"><h3 className="truncate text-sm font-semibold">{s.label}</h3><p className="meta truncate">{s.group}</p></div>
                  {s.figure && <p className="shrink-0 text-right"><span className="meta block">{s.figure.label}</span><span className="font-display text-lg font-semibold tabular-nums">{figure(s.figure.value, s.figure.unit ?? s.unit)}</span></p>}
                </header>
                {s.status === "OBSERVED" && s.points.length > 0
                  ? <MeterPlot m={s} />
                  : <p className="meta rounded-md border border-dashed border-line px-3 py-6">No readings in this window: drawn empty, not as zero.</p>}
              </section>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
