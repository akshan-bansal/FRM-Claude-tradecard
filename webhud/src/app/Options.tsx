// A Black-Scholes-Merton calculator that runs in the page. It reads no journal and sends nothing.
import { useMemo, useState } from "react";
import { num } from "../lib/format";
import { PageHeader, Panel, Segmented, TextField } from "../components/ui";
import type { PageProps } from "../pages";

function cdf(x: number): number {
  // Abramowitz and Stegun 26.2.17, absolute error under 7.5e-8.
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989422804014327 * Math.exp(-x * x / 2);
  const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return x >= 0 ? 1 - p : p;
}
const pdf = (x: number) => 0.3989422804014327 * Math.exp(-x * x / 2);

export interface Bsm { price: number; delta: number; gamma: number; vega: number; theta: number; rho: number }

export function bsm(kind: "call" | "put", S: number, K: number, T: number, r: number, q: number, v: number): Bsm {
  const sq = Math.sqrt(T);
  const d1 = (Math.log(S / K) + (r - q + v * v / 2) * T) / (v * sq);
  const d2 = d1 - v * sq;
  const dq = Math.exp(-q * T);
  const dr = Math.exp(-r * T);
  const gamma = dq * pdf(d1) / (S * v * sq);
  const vega = S * dq * pdf(d1) * sq / 100;
  if (kind === "call") {
    return { price: S * dq * cdf(d1) - K * dr * cdf(d2), delta: dq * cdf(d1), gamma, vega,
      theta: (-S * dq * pdf(d1) * v / (2 * sq) - r * K * dr * cdf(d2) + q * S * dq * cdf(d1)) / 365, rho: K * T * dr * cdf(d2) / 100 };
  }
  return { price: K * dr * cdf(-d2) - S * dq * cdf(-d1), delta: -dq * cdf(-d1), gamma, vega,
    theta: (-S * dq * pdf(d1) * v / (2 * sq) + r * K * dr * cdf(-d2) - q * S * dq * cdf(-d1)) / 365, rho: -K * T * dr * cdf(-d2) / 100 };
}

const FIELDS = [
  { key: "S", label: "Spot", hint: "Price of the underlying", unit: "" },
  { key: "K", label: "Strike", hint: "Exercise price", unit: "" },
  { key: "days", label: "Days to expiry", hint: "Calendar days", unit: "" },
  { key: "vol", label: "Volatility", hint: "Annual, in percent", unit: "%" },
  { key: "rate", label: "Risk-free rate", hint: "Annual, in percent", unit: "%" },
  { key: "div", label: "Dividend yield", hint: "Annual, in percent", unit: "%" },
] as const;
type Key = (typeof FIELDS)[number]["key"];

export default function Options({ route }: PageProps) {
  const [kind, setKind] = useState<"call" | "put">("call");
  const [v, setV] = useState<Record<Key, string>>({ S: "100", K: "100", days: "30", vol: "20", rate: "4", div: "0" });
  const n = (k: Key) => Number(v[k]);
  const valid = FIELDS.every((f) => v[f.key].trim() !== "" && Number.isFinite(n(f.key)))
    && n("S") > 0 && n("K") > 0 && n("days") > 0 && n("vol") > 0;
  const res = useMemo(() => valid ? bsm(kind, n("S"), n("K"), n("days") / 365, n("rate") / 100, n("div") / 100, n("vol") / 100) : null,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [kind, v, valid]);

  const curve = useMemo(() => {
    if (!valid) return null;
    const S = n("S");
    const xs = Array.from({ length: 61 }, (_, i) => S * (0.6 + i * (0.8 / 60)));
    const ys = xs.map((s) => bsm(kind, s, n("K"), n("days") / 365, n("rate") / 100, n("div") / 100, n("vol") / 100).price);
    const pay = xs.map((s) => Math.max(0, kind === "call" ? s - n("K") : n("K") - s));
    return { xs, ys, pay };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, v, valid]);

  const W = 560, H = 220, P = { l: 48, r: 12, t: 12, b: 28 };
  const path = (xs: number[], ys: number[], lo: number, hi: number, x0: number, x1: number) => xs.map((x, i) =>
    `${i ? "L" : "M"}${P.l + ((x - x0) / (x1 - x0)) * (W - P.l - P.r)},${P.t + (1 - (ys[i] - lo) / (hi - lo || 1)) * (H - P.t - P.b)}`).join("");

  return (
    <>
      <PageHeader title={route.title} question={route.question} note={route.note} />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[360px_1fr]">
        <Panel title="Inputs">
          <div className="flex flex-col gap-4">
            <Segmented label="Option" value={kind} onChange={setKind} options={[{ value: "call", label: "Call" }, { value: "put", label: "Put" }]} />
            {FIELDS.map((f) => (
              <TextField key={f.key} label={f.unit ? `${f.label} (${f.unit})` : f.label} hint={f.hint} value={v[f.key]} inputMode="decimal"
                onChange={(x) => setV((o) => ({ ...o, [f.key]: x }))}
                validate={(x) => {
                  const num_ = Number(x);
                  if (x.trim() === "" || !Number.isFinite(num_)) return `Enter ${f.label.toLowerCase()} as a number.`;
                  if (["S", "K", "days", "vol"].includes(f.key) && num_ <= 0) return `${f.label} must be above zero.`;
                  return null;
                }} />
            ))}
          </div>
        </Panel>
        <div className="flex min-w-0 flex-col gap-4">
          <Panel title={res ? `${kind === "call" ? "Call" : "Put"} worth ${num(res.price, 4)}` : "Waiting for valid inputs"} corners
            meta="Black-Scholes-Merton with a continuous dividend yield. Theta per calendar day; vega and rho per percentage point.">
            {res && (
              <dl className="grid grid-cols-2 gap-4 sm:grid-cols-5">
                {([["Delta", res.delta, 4], ["Gamma", res.gamma, 5], ["Vega", res.vega, 4], ["Theta", res.theta, 4], ["Rho", res.rho, 4]] as const).map(([l, x, d]) => (
                  <div key={l}><dt className="meta">{l}</dt><dd className="font-display text-xl font-semibold tabular-nums">{num(x, d)}</dd></div>
                ))}
              </dl>
            )}
          </Panel>
          {curve && (
            <Panel title="Value against spot" meta="Today's value (cyan) and the payoff at expiry (grey), from 60% to 140% of spot">
              <div className="scroll-thin overflow-x-auto">
                <svg width={W} height={H} className="block" role="img" aria-label={`Option value from ${num(curve.xs[0])} to ${num(curve.xs[60])} spot`}>
                  {(() => {
                    const lo = 0, hi = Math.max(...curve.ys, ...curve.pay) * 1.05;
                    const x0 = curve.xs[0], x1 = curve.xs[curve.xs.length - 1];
                    const kx = P.l + ((n("K") - x0) / (x1 - x0)) * (W - P.l - P.r);
                    return <>
                      <line x1={P.l} x2={W - P.r} y1={H - P.b} y2={H - P.b} stroke="rgb(var(--line))" />
                      {kx > P.l && kx < W - P.r && <><line x1={kx} x2={kx} y1={P.t} y2={H - P.b} stroke="rgb(var(--caution))" strokeDasharray="4 4" /><text x={kx + 4} y={P.t + 12} fontSize="12" fill="rgb(var(--caution))">Strike</text></>}
                      <path d={path(curve.xs, curve.pay, lo, hi, x0, x1)} fill="none" stroke="rgb(var(--muted))" strokeWidth={2} />
                      <path d={path(curve.xs, curve.ys, lo, hi, x0, x1)} fill="none" stroke="rgb(var(--tele))" strokeWidth={2} />
                      <text x={P.l - 6} y={P.t + 4} textAnchor="end" fontSize="12" fill="rgb(var(--muted))">{num(hi, 1)}</text>
                      <text x={P.l - 6} y={H - P.b + 4} textAnchor="end" fontSize="12" fill="rgb(var(--muted))">0</text>
                      <text x={P.l} y={H - 8} fontSize="12" fill="rgb(var(--muted))">{num(x0, 1)}</text>
                      <text x={W - P.r} y={H - 8} textAnchor="end" fontSize="12" fill="rgb(var(--muted))">{num(x1, 1)}</text>
                    </>;
                  })()}
                </svg>
              </div>
            </Panel>
          )}
        </div>
      </div>
    </>
  );
}
