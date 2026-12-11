import { useResource } from "../lib/api";
import { ago, bytes, pct, when } from "../lib/format";
import type { Device } from "../lib/types";
import { Badge, ErrorState, Loading, PageHeader, Panel } from "../components/ui";
import type { PageProps } from "../pages";

export function Gauge({ label, ratio, detail }: { label: string; ratio: number | null; detail: string }) {
  const p = ratio === null ? null : Math.max(0, Math.min(1, ratio));
  const tone = p === null ? "bg-ink-faint" : p > 0.9 ? "bg-bad" : p > 0.75 ? "bg-caution" : "bg-tele";
  return (
    <div className="min-w-0">
      <div className="flex items-baseline justify-between gap-2"><p className="text-sm font-medium">{label}</p><p className="font-display text-2xl font-semibold tabular-nums">{p === null ? "—" : pct(p, 0, true)}</p></div>
      <div className="mt-2 h-2 overflow-hidden rounded-full bg-surface-sunk" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={p === null ? undefined : Math.round(p * 100)}>
        {p !== null && <div className={`h-full rounded-full ${tone}`} style={{ width: `${p * 100}%` }} />}
      </div>
      <p className="meta mt-1.5">{detail}</p>
    </div>
  );
}

export default function Hardware({ route }: PageProps) {
  const r = useResource<Device>("/v1/device", 5000);
  const d = r.data;
  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      {r.error && <ErrorState error={r.error} onRetry={r.reload} what="The device card" />}
      {!d && !r.error && <Loading />}
      {d && <>
        <Panel title={d.host} meta={`${d.kernel}${d.in_container ? " · in a container" : ""} · up ${ago(d.uptime_s).replace(" ago", "")} · read ${when(d.read_at)}`} corners>
          <div className="grid grid-cols-1 gap-6 sm:grid-cols-3">
            <Gauge label="CPU" ratio={d.cpu.ratio} detail={d.cpu.cores ? `${d.cpu.cores} cores · load ${d.cpu.load?.map((l) => l.toFixed(2)).join(", ") ?? "—"}` : "No reading"} />
            <Gauge label="Memory" ratio={d.memory ? d.memory.used_bytes / d.memory.total_bytes : null} detail={d.memory ? `${bytes(d.memory.used_bytes)} of ${bytes(d.memory.total_bytes)}` : "No reading"} />
            <Gauge label="Storage" ratio={d.storage ? d.storage.used_bytes / d.storage.total_bytes : null} detail={d.storage ? `${bytes(d.storage.available_bytes)} free of ${bytes(d.storage.total_bytes)}` : "No reading"} />
          </div>
        </Panel>
        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Panel title="Temperature">
            {d.temperature.celsius === null ? <p className="meta">This host exposes no temperature sensor. It is shown as missing, never as a number.</p> : (
              <>
                <p className="font-display text-3xl font-semibold tabular-nums">{d.temperature.celsius.toFixed(1)} °C</p>
                <p className="meta">{d.temperature.sensor}</p>
                <ul className="mt-3 divide-y divide-line text-sm">{d.temperature.sensors.map((s) => <li key={s.name} className="flex justify-between py-1.5"><span>{s.name}</span><span className="tabular-nums">{s.celsius.toFixed(1)} °C</span></li>)}</ul>
              </>
            )}
          </Panel>
          <Panel title="Links">
            {d.network.length ? (
              <div className="table-wrap"><table className="data-table">
                <thead><tr><th>Interface</th><th>Kind</th><th>State</th><th>Address</th></tr></thead>
                <tbody>{d.network.map((n) => <tr key={n.name}><td className="font-mono text-xs">{n.name}</td><td>{n.kind}</td><td><Badge tone={n.up ? "good" : "neutral"}>{n.up ? "Up" : "Down"}</Badge></td><td className="font-mono text-xs">{n.ipv4 || "—"}{n.speed_mbps ? ` · ${n.speed_mbps} Mb/s` : ""}</td></tr>)}</tbody>
              </table></div>
            ) : <p className="meta">No network interface reported.</p>}
          </Panel>
        </div>
        <p className="meta mt-4">Refreshes every 5 seconds. The Port.os HUD at /hud shows the same card.</p>
      </>}
    </>
  );
}
