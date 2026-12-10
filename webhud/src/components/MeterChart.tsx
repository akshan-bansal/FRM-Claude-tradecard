// One atlas meter, drawn from GET /v1/atlas/meters/{id}. The chart kind comes from the server's binding
// (atlas/meter_bi.py): line for levels, band for bounded readings against a limit, step for counts,
// timeline for states. Every point keeps the journal row it came from; hover or arrow keys read it out.
// A meter no journal carries is drawn empty with its reason, never as zero.
import { useEffect, useMemo, useRef, useState } from "react";
import { useResource } from "../lib/api";
import { when, withUnit } from "../lib/format";
import type { MeterChart as Meter, MeterPoint } from "../lib/types";
import { ErrorState, Skeleton } from "./ui";

const H = 150;
const PAD = { l: 52, r: 12, t: 10, b: 24 };

function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(320);
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(200, Math.floor(e.contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

// Fixed colour per state word, so a state keeps its colour whatever else is on the chart.
const STATE_TONE: [RegExp, string][] = [
  [/^(ok|clear|pass|passing|up|approved|accept|filled|verified|true|1)$/i, "rgb(var(--good))"],
  [/^(warn|watch|stale|pending|degraded|partial|trimmed)$/i, "rgb(var(--caution))"],
  [/^(fail|failed|tripped|halted|down|declined|rejected|error|break|false|0)$/i, "rgb(var(--bad))"],
];
const CATEGORICAL = ["rgb(var(--tele))", "rgb(var(--electric-text))", "rgb(var(--muted))", "rgb(var(--faint))"];

function stateColour(s: string, order: string[]): string {
  for (const [re, c] of STATE_TONE) if (re.test(s)) return c;
  const i = order.indexOf(s);
  return CATEGORICAL[(i < 0 ? 0 : i) % CATEGORICAL.length];
}

function provenance(p: MeterPoint): string {
  const pv = p[2];
  if (!pv) return "";
  const parts = [pv.journal, pv.row !== undefined ? `row ${pv.row}` : null, pv.column ? `· ${pv.column}` : null].filter(Boolean);
  return parts.join(" ");
}

export function MeterPlot({ m }: { m: Meter }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [cursor, setCursor] = useState<number | null>(null);
  const pts = m.points;
  const times = useMemo(() => pts.map((p) => new Date(p[0]).getTime()), [pts]);
  const t0 = Math.min(...times);
  const t1 = Math.max(...times);
  const iw = width - PAD.l - PAD.r;
  const ih = H - PAD.t - PAD.b;
  const x = (t: number) => PAD.l + (t1 === t0 ? iw / 2 : ((t - t0) / (t1 - t0)) * iw);

  const isTimeline = m.chart === "timeline";
  const nums = pts.map((p) => (typeof p[1] === "number" ? p[1] : null)).filter((v): v is number => v !== null);
  let lo = m.bounds ? m.bounds[0] : Math.min(...nums);
  let hi = m.bounds ? m.bounds[1] : Math.max(...nums);
  if (m.limit !== null && !m.bounds) { lo = Math.min(lo, m.limit); hi = Math.max(hi, m.limit); }
  if (m.bounds && m.chart === "band") {
    // Zoom a bounded scale to where the readings and the limit are, keeping the bound it starts from.
    const top = Math.max(...nums, m.limit ?? -Infinity);
    hi = Math.min(m.bounds[1], top > 0 ? top * 1.25 : m.bounds[1]);
  }
  if (lo === hi) { lo -= Math.abs(lo) * 0.05 || 1; hi += Math.abs(hi) * 0.05 || 1; }
  const pad = m.bounds ? 0 : (hi - lo) * 0.08;
  const y = (v: number) => PAD.t + ih - ((v - (lo - pad)) / (hi + pad - (lo - pad))) * ih;

  const states = isTimeline ? Array.from(new Set(pts.map((p) => String(p[1])))) : [];

  let path = "";
  if (!isTimeline) {
    pts.forEach((p, i) => {
      if (typeof p[1] !== "number") return;
      const X = x(times[i]);
      const Y = y(p[1]);
      if (!path) path = `M${X},${Y}`;
      else if (m.chart === "step") path += `H${X}V${Y}`;
      else path += `L${X},${Y}`;
    });
  }

  const nearest = (px: number) => {
    let best = 0;
    let d = Infinity;
    times.forEach((t, i) => { const dd = Math.abs(x(t) - px); if (dd < d) { d = dd; best = i; } });
    return best;
  };

  const cur = cursor !== null ? pts[cursor] : null;
  const last = pts[pts.length - 1];
  const summary = `${m.label}: ${pts.length} readings from ${when(pts[0]?.[0])} to ${when(last?.[0])}; latest ${withUnit(last?.[1] ?? null, m.unit)}.`;

  return (
    <div ref={ref} className="relative">
      <svg width={width} height={H} role="img" aria-label={summary} tabIndex={0}
        className="focus-ring block rounded"
        onPointerMove={(e) => setCursor(nearest(e.clientX - e.currentTarget.getBoundingClientRect().left))}
        onPointerLeave={() => setCursor(null)}
        onBlur={() => setCursor(null)}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            e.preventDefault();
            const c = cursor ?? pts.length - 1;
            setCursor(Math.max(0, Math.min(pts.length - 1, c + (e.key === "ArrowRight" ? 1 : -1))));
          } else if (e.key === "Escape") setCursor(null);
        }}>
        {/* recessive frame and the two y ticks */}
        {!isTimeline && <>
          <line x1={PAD.l} x2={width - PAD.r} y1={y(hi)} y2={y(hi)} stroke="rgb(var(--line))" />
          <line x1={PAD.l} x2={width - PAD.r} y1={y(lo)} y2={y(lo)} stroke="rgb(var(--line))" />
          <text x={PAD.l - 6} y={y(hi) + 4} textAnchor="end" fontSize="12" fill="rgb(var(--muted))">{withUnit(hi, m.unit === "account currency" ? "" : m.unit)}</text>
          <text x={PAD.l - 6} y={y(lo) + 4} textAnchor="end" fontSize="12" fill="rgb(var(--muted))">{withUnit(lo, m.unit === "account currency" ? "" : m.unit)}</text>
        </>}
        {m.limit !== null && !isTimeline && m.limit >= lo && m.limit <= hi && <>
          {m.chart === "band" && <rect x={PAD.l} y={y(hi)} width={iw} height={Math.max(0, y(m.limit) - y(hi))} fill="rgb(var(--bad) / 0.08)" />}
          <line x1={PAD.l} x2={width - PAD.r} y1={y(m.limit)} y2={y(m.limit)} stroke="rgb(var(--caution))" strokeDasharray="4 4" />
          <text x={width - PAD.r} y={y(m.limit) - 4} textAnchor="end" fontSize="12" fill="rgb(var(--caution))">{m.limit_label || "limit"} {withUnit(m.limit, m.unit)}</text>
        </>}
        {!isTimeline && <path d={path} fill="none" stroke="rgb(var(--tele))" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />}
        {isTimeline && pts.map((p, i) => {
          const X = x(times[i]);
          const X2 = i + 1 < pts.length ? x(times[i + 1]) : width - PAD.r;
          return <rect key={i} x={X} y={PAD.t + ih / 2 - 14} width={Math.max(2, X2 - X - 1)} height={28} rx={3}
            fill={stateColour(String(p[1]), states)} opacity={0.85} />;
        })}
        {last && typeof last[1] === "number" && !isTimeline && (
          <circle cx={x(times[times.length - 1])} cy={y(last[1])} r={4} fill="rgb(var(--tele))" stroke="rgb(var(--surface))" strokeWidth={2} />
        )}
        <text x={PAD.l} y={H - 6} fontSize="12" fill="rgb(var(--muted))">{when(pts[0]?.[0])}</text>
        <text x={width - PAD.r} y={H - 6} textAnchor="end" fontSize="12" fill="rgb(var(--muted))">{when(last?.[0])}</text>
        {cur && cursor !== null && <>
          <line x1={x(times[cursor])} x2={x(times[cursor])} y1={PAD.t} y2={PAD.t + ih} stroke="rgb(var(--muted))" strokeDasharray="2 3" />
          {typeof cur[1] === "number" && !isTimeline && <circle cx={x(times[cursor])} cy={y(cur[1])} r={5} fill="rgb(var(--tele))" stroke="rgb(var(--surface))" strokeWidth={2} />}
        </>}
      </svg>
      {cur && cursor !== null && (
        <div role="status" className="pointer-events-none absolute top-0 z-10 max-w-[240px] rounded-md border border-line bg-surface-raised px-3 py-2 text-xs shadow-lg"
          style={{ left: Math.min(Math.max(0, x(times[cursor]) - 120), width - 240) }}>
          <p className="font-medium text-ink">{withUnit(cur[1], m.unit)}</p>
          <p className="text-ink-muted">{when(cur[0])}</p>
          {provenance(cur) && <p className="mt-1 font-mono text-ink-muted">{provenance(cur)}</p>}
        </div>
      )}
      {isTimeline && states.length > 0 && (
        <ul className="mt-2 flex flex-wrap gap-3" aria-label="States">
          {states.map((s) => <li key={s} className="flex items-center gap-1.5 text-xs text-ink-muted">
            <span className="inline-block h-3 w-3 rounded-sm" style={{ background: stateColour(s, states) }} aria-hidden />{s}</li>)}
        </ul>
      )}
    </div>
  );
}

export function MeterCard({ id, compact = false, className = "" }: { id: string; compact?: boolean; className?: string }) {
  const r = useResource<Meter>(`/v1/atlas/meters/${id}`, 20000);
  const [table, setTable] = useState(false);
  const m = r.data;
  return (
    <section className={`panel flex min-w-0 flex-1 flex-col gap-3 p-4 ${className}`} aria-label={m ? m.label : `Meter ${id}`}>
      <header className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="truncate text-sm font-semibold text-ink">{m?.label ?? `Meter ${id}`}</h3>
          <p className="meta truncate">{m ? `${m.group} · ${m.question}` : "Reading the journals"}</p>
        </div>
        <span className="shrink-0 rounded border border-line px-1.5 py-0.5 font-mono text-xs text-ink-muted">{id}</span>
      </header>
      {r.error && !m && <ErrorState error={r.error} onRetry={r.reload} what={`Meter ${id}`} />}
      {!m && !r.error && <Skeleton rows={4} />}
      {m && m.status !== "OBSERVED" && (
        <div className="flex min-h-[120px] flex-col justify-center rounded-md border border-dashed border-line px-4 py-3">
          <p className="text-sm font-medium text-ink">No readings yet</p>
          <p className="meta mt-1">{m.reason || "No journal carries this meter yet."} It is drawn empty, never as zero.</p>
        </div>
      )}
      {m && m.status === "OBSERVED" && <>
        {!compact && m.kpis.length > 0 && (
          <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {m.kpis.slice(0, 3).map((k) => (
              <div key={k.key} className="min-w-0" title={k.how}>
                <dt className="meta truncate">{k.label}</dt>
                <dd className="truncate font-display text-lg font-semibold tabular-nums text-ink">{withUnit(k.value, k.unit ?? m.unit)}</dd>
              </div>
            ))}
          </dl>
        )}
        <MeterPlot m={m} />
        <footer className="flex flex-wrap items-center justify-between gap-2">
          <p className="meta min-w-0 truncate">From <span className="font-mono">{m.source}</span> · {m.n} readings</p>
          <button type="button" className="focus-ring min-h-[44px] rounded px-2 text-xs text-electric-text hover:underline" aria-expanded={table}
            onClick={() => setTable((t) => !t)}>{table ? "Hide readings" : "Show readings"}</button>
        </footer>
        {table && (
          <div className="table-wrap max-h-64 overflow-y-auto">
            <table className="data-table">
              <thead><tr><th>Time</th><th className="num">Value</th><th>Journal row</th></tr></thead>
              <tbody>{m.points.slice(-50).reverse().map((p, i) => (
                <tr key={i}><td className="whitespace-nowrap">{when(p[0])}</td><td className="num">{withUnit(p[1], m.unit)}</td><td className="font-mono text-xs text-ink-muted">{provenance(p)}</td></tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </>}
    </section>
  );
}

export function MeterGrid({ ids, title = "Meters", note }: { ids: string[]; title?: string; note?: string }) {
  if (!ids.length) return null;
  return (
    <section aria-label={title} className="mt-6">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold text-ink">{title}</h2>
        <p className="meta">{note ?? "Drawn from the journals. Hover or use the arrow keys on a chart to read each point and its row."}</p>
      </div>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 2xl:grid-cols-3">
        {ids.map((id) => <MeterCard key={id} id={id} />)}
      </div>
    </section>
  );
}
