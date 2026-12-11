// The command centre. Its panels are a saved layout (PUT /v1/app/layouts/main): an ordered list of panels,
// each spanning 3 to 12 of twelve columns. Editing works from the keyboard: arrows move a panel, Shift with
// left or right changes its width. Nothing here is dragged, so nothing needs a pointer.
import { useEffect, useMemo, useState, type KeyboardEvent } from "react";
import { ArrowDown, ArrowUp, Minus, Pencil, Plus, RotateCcw, Save, X } from "lucide-react";
import { api, ApiError, useResource } from "../lib/api";
import { ago, bytes, compact, pct } from "../lib/format";
import { routeFor } from "../lib/contract";
import type { AppStatus, Device, Layout, Panel as PanelT, Stats } from "../lib/types";
import { Button, CheckMark, ErrorState, LinkButton, Loading, Notice, PageHeader, Panel, Stat } from "../components/ui";
import { MeterCard } from "../components/MeterChart";
import { LedgerChains, Queue } from "./TradeDesk";
import { BookCards } from "./Books";
import { AtlasAsk } from "./AtlasAsk";
import { Gauge } from "./Hardware";
import { AnalystsPanel } from "./Analysts";
import { LedgerBlock, PassbookTable, usePassbook } from "./common";
import type { PageProps } from "../pages";

const LAYOUT_ID = "main";
const ROUTE = routeFor("/app");

const BASE_PANELS: { type: string; title: string; w: number }[] = [
  { type: "stats", title: "Session", w: 12 },
  { type: "queue", title: "Waiting for the card", w: 7 },
  { type: "checks", title: "Host checks", w: 5 },
  { type: "books", title: "Books", w: 12 },
  // The TradeCard WebHUD's own surfaces, as panels: what the card is asked, what it decided, whether the
  // ledger still checks out, what the gates refused, the atlas in plain words, and this host.
  { type: "approvals", title: "Approvals with their fingerprints", w: 12 },
  { type: "passbook", title: "Passbook", w: 12 },
  { type: "integrity", title: "Ledger integrity", w: 6 },
  { type: "alerts", title: "Refusals and breaks", w: 6 },
  { type: "ask", title: "Ask the atlas", w: 12 },
  { type: "device", title: "This host", w: 6 },
  { type: "analysts", title: "Analyst desk", w: 6 },
];
const METER_PANELS = ROUTE.meters.map((m) => ({ type: `meter-${m}`, title: `Meter ${m}`, w: 6 }));
const CATALOGUE = [...BASE_PANELS, ...METER_PANELS];

function defaults(): PanelT[] {
  const pick = ["stats", "queue", "checks", "meter-001", "meter-009", "meter-061", "meter-081"];
  return pick.map((t, y) => ({ i: t, type: t, x: 0, y, w: CATALOGUE.find((c) => c.type === t)?.w ?? 6, h: 4 }));
}

function normalise(ps: PanelT[]): PanelT[] {
  return [...ps].sort((a, b) => a.y - b.y || a.x - b.x).map((p, y) => ({ ...p, y, x: 0 }));
}

function StatsPanel() {
  const r = useResource<Stats>("/v1/stats", 10000);
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The session figures" />;
  if (!r.data) return <Loading />;
  const s = r.data;
  const change = s.session_equity !== null && s.starting_equity !== null ? s.session_equity - s.starting_equity : null;
  return (
    <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
      <Stat label="Equity" value={compact(s.session_equity)} sub={s.session_id ? `session ${s.session_id}` : "no session"} />
      <Stat label="Since the start" value={change === null ? "—" : `${change >= 0 ? "+" : ""}${compact(change)}`} tone={change === null ? undefined : change >= 0 ? "good" : "bad"} />
      <Stat label="Peak" value={compact(s.peak_equity)} />
      <Stat label="Max drawdown" value={pct(s.max_drawdown_pct, 2)} tone={(s.max_drawdown_pct ?? 0) > 2 ? "caution" : undefined} />
      <Stat label="Card acceptance" value={pct(s.acceptance_rate, 0, true)} sub={`${s.intents_total} prompts`} />
      <Stat label="Gate refusals" value={s.gate_rejections} sub={s.last_gate_reason || undefined} />
    </div>
  );
}

function ChecksPanel() {
  const r = useResource<AppStatus>("/v1/app/status", 15000);
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The host checks" />;
  if (!r.data) return <Loading />;
  const sorted = [...r.data.checks].sort((a, b) => Number(a.ok !== false) - Number(b.ok !== false));
  return (
    <>
      <ul className="divide-y divide-line">
        {sorted.slice(0, 7).map((c) => (
          <li key={c.id} className="flex items-center gap-3 py-2 text-sm">
            <CheckMark ok={c.ok} /><span className="min-w-0 flex-1 truncate">{c.label}</span><span className="meta max-w-[45%] truncate">{c.detail}</span>
          </li>
        ))}
      </ul>
      <LinkButton variant="quiet" to="/console" className="mt-2">All checks</LinkButton>
    </>
  );
}

function PassbookPanel() {
  const r = usePassbook(8);
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The passbook" />;
  if (!r.data) return <Loading />;
  return (
    <>
      <PassbookTable entries={r.data.entries} />
      <LinkButton variant="quiet" to="/app/trade-desk?tab=passbook" className="mt-2">Open the whole passbook</LinkButton>
    </>
  );
}

function DevicePanel() {
  const r = useResource<Device>("/v1/device", 5000);
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The host readings" />;
  if (!r.data) return <Loading />;
  const d = r.data;
  return (
    <>
      <p className="meta mb-3">{d.host} · up {ago(d.uptime_s).replace(" ago", "")}{d.in_container ? " · in a container" : ""}</p>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Gauge label="CPU" ratio={d.cpu.ratio} detail={d.cpu.cores ? `${d.cpu.cores} cores` : "No reading"} />
        <Gauge label="Memory" ratio={d.memory ? d.memory.used_bytes / d.memory.total_bytes : null} detail={d.memory ? `${bytes(d.memory.used_bytes)} of ${bytes(d.memory.total_bytes)}` : "No reading"} />
        <Gauge label="Storage" ratio={d.storage ? d.storage.used_bytes / d.storage.total_bytes : null} detail={d.storage ? `${bytes(d.storage.available_bytes)} free` : "No reading"} />
      </div>
      <p className="meta mt-3">{d.temperature.celsius === null ? "No temperature sensor on this host: shown as missing, never as a number." : `${d.temperature.celsius.toFixed(1)} °C (${d.temperature.sensor})`}</p>
      <LinkButton variant="quiet" to="/app/hardware" className="mt-2">Open the device card</LinkButton>
    </>
  );
}

function Body({ type }: { type: string }) {
  if (type === "stats") return <StatsPanel />;
  if (type === "queue") return <><Queue limit={3} /><LinkButton variant="quiet" to="/app/trade-desk" className="mt-2">Open the trade desk</LinkButton></>;
  if (type === "checks") return <ChecksPanel />;
  if (type === "books") return <BookCards />;
  if (type === "approvals") return <><Queue full /><LinkButton variant="quiet" to="/app/trade-desk" className="mt-2">Open the trade desk</LinkButton></>;
  if (type === "passbook") return <PassbookPanel />;
  if (type === "integrity") return <><LedgerChains /><LinkButton variant="quiet" to="/app/trade-desk?tab=integrity" className="mt-2">Open the integrity tab</LinkButton></>;
  if (type === "alerts") return <LedgerBlock query="alerts=true&limit=6" empty="No gate has refused and nothing has broken in the ledger." />;
  if (type === "ask") return <AtlasAsk compact />;
  if (type === "device") return <DevicePanel />;
  if (type === "analysts") return <AnalystsPanel />;
  return null;
}

export default function Hud(_: PageProps) {
  const saved = useResource<{ layouts: Layout[] }>("/v1/app/layouts");
  const [panels, setPanels] = useState<PanelT[] | null>(null);
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);

  const stored = useMemo(() => saved.data?.layouts.find((l) => l.id === LAYOUT_ID) ?? null, [saved.data]);
  useEffect(() => {
    if (panels === null && (saved.data || saved.error)) setPanels(stored ? normalise(stored.panels) : defaults());
  }, [saved.data, saved.error, stored, panels]);

  useEffect(() => { if (focusId) document.getElementById(`handle-${focusId}`)?.focus(); }, [panels, focusId]);

  const move = (i: string, d: -1 | 1) => setPanels((ps) => {
    if (!ps) return ps;
    const idx = ps.findIndex((p) => p.i === i);
    const j = idx + d;
    if (j < 0 || j >= ps.length) return ps;
    const out = [...ps];
    [out[idx], out[j]] = [out[j], out[idx]];
    setNotice(`Moved to position ${j + 1} of ${ps.length}.`);
    return out.map((p, y) => ({ ...p, y }));
  });
  const resize = (i: string, d: -1 | 1) => setPanels((ps) => ps && ps.map((p) => {
    if (p.i !== i) return p;
    const w = Math.max(3, Math.min(12, p.w + d * 3));
    setNotice(`${w} of 12 columns wide.`);
    return { ...p, w };
  }));
  const remove = (i: string) => setPanels((ps) => ps && normalise(ps.filter((p) => p.i !== i)));
  const add = (type: string) => setPanels((ps) => ps && [...ps, { i: type, type, x: 0, y: ps.length, w: CATALOGUE.find((c) => c.type === type)?.w ?? 6, h: 4 }]);

  const onKey = (e: KeyboardEvent, i: string) => {
    setFocusId(i);
    if (e.shiftKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) { e.preventDefault(); resize(i, e.key === "ArrowRight" ? 1 : -1); }
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") { e.preventDefault(); move(i, -1); }
    else if (e.key === "ArrowDown" || e.key === "ArrowRight") { e.preventDefault(); move(i, 1); }
  };

  const save = async () => {
    if (!panels) return;
    setBusy(true);
    setError(null);
    try {
      await api.put(`/v1/app/layouts/${LAYOUT_ID}`, { name: "Command centre", panels: normalise(panels) });
      setEditing(false);
      setNotice("Layout saved on the WebHUD.");
      saved.reload();
    } catch (e) {
      setError(e instanceof ApiError ? e : new ApiError(0, "/v1/app/layouts", String(e)));
    } finally { setBusy(false); }
  };

  const missing = CATALOGUE.filter((c) => !panels?.some((p) => p.type === c.type));

  return (
    <>
      <PageHeader title={ROUTE.title} question={ROUTE.question}
        right={editing ? <>
          <Button onClick={save} busy={busy}><Save className="h-4 w-4" aria-hidden />Save layout</Button>
          <Button variant="ghost" onClick={() => setPanels(defaults())}><RotateCcw className="h-4 w-4" aria-hidden />Reset</Button>
          <Button variant="quiet" onClick={() => { setEditing(false); setPanels(stored ? normalise(stored.panels) : defaults()); }}>Cancel</Button>
        </> : <Button variant="ghost" onClick={() => setEditing(true)}><Pencil className="h-4 w-4" aria-hidden />Edit layout</Button>} />
      {saved.error?.status === 503 && <div className="mb-4"><Notice tone="warning" title="Layouts cannot be saved on this WebHUD">{saved.error.message}</Notice></div>}
      {error && <div className="mb-4"><ErrorState error={error} what="The layout" /></div>}
      {editing && <p className="meta mb-3">Focus a panel's handle, then use the arrow keys to move it and Shift with left or right to change its width.</p>}
      <p className="sr-only" aria-live="polite">{notice}</p>
      {!panels && <Loading label="Reading the layout" />}
      {panels && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {panels.map((p, idx) => {
            const meta = CATALOGUE.find((c) => c.type === p.type);
            const meter = p.type.startsWith("meter-") ? p.type.slice(6) : null;
            return (
              <div key={p.i} className="hud-cell flex min-w-0 flex-col" style={{ "--span": p.w } as React.CSSProperties}>
                {editing && (
                  <div className="mb-1 flex flex-wrap items-center gap-1 rounded-md border border-dashed border-tele/50 bg-tele/5 px-2 py-1">
                    <button id={`handle-${p.i}`} type="button" onKeyDown={(e) => onKey(e, p.i)} onFocus={() => setFocusId(p.i)}
                      className="focus-ring min-h-[44px] flex-1 rounded px-2 text-left text-sm font-medium"
                      aria-label={`${meta?.title ?? p.type}, position ${idx + 1} of ${panels.length}, ${p.w} of 12 columns. Arrows move, Shift with arrows resizes.`}>
                      {meta?.title ?? p.type}
                    </button>
                    <button type="button" className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded hover:bg-surface-raised" aria-label="Move earlier" onClick={() => move(p.i, -1)}><ArrowUp className="h-4 w-4" aria-hidden /></button>
                    <button type="button" className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded hover:bg-surface-raised" aria-label="Move later" onClick={() => move(p.i, 1)}><ArrowDown className="h-4 w-4" aria-hidden /></button>
                    <button type="button" className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded hover:bg-surface-raised" aria-label="Narrower" onClick={() => resize(p.i, -1)}><Minus className="h-4 w-4" aria-hidden /></button>
                    <button type="button" className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded hover:bg-surface-raised" aria-label="Wider" onClick={() => resize(p.i, 1)}><Plus className="h-4 w-4" aria-hidden /></button>
                    <button type="button" className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded hover:bg-surface-raised" aria-label={`Remove ${meta?.title ?? p.type}`} onClick={() => remove(p.i)}><X className="h-4 w-4" aria-hidden /></button>
                  </div>
                )}
                {meter ? <MeterCard id={meter} className="h-full" /> : <Panel title={meta?.title} corners={p.type === "stats"} className="h-full"><Body type={p.type} /></Panel>}
              </div>
            );
          })}
        </div>
      )}
      {editing && missing.length > 0 && (
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <label htmlFor="add-panel" className="text-sm font-medium">Add a panel</label>
          <select id="add-panel" className="field max-w-xs" value="" onChange={(e) => { if (e.target.value) add(e.target.value); }}>
            <option value="">Choose…</option>
            {missing.map((c) => <option key={c.type} value={c.type}>{c.title}</option>)}
          </select>
        </div>
      )}
      {!editing && stored && <p className="meta mt-4">Layout saved {new Date(stored.updated_at).toLocaleString()}.</p>}
    </>
  );
}
