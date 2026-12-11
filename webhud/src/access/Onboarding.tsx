// Get started: start a WebHUD, connect this tab, read the host's checks, pair the card, take the tour.
// Progress is kept in the WebHUD's app database (PUT /v1/app/onboarding/{step}) once the tab can write it.
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ArrowLeft, ArrowRight, Check } from "lucide-react";
import { api, useResource } from "../lib/api";
import { useSession } from "../lib/session";
import { usePrefs } from "../lib/prefs";
import { MODULES } from "../lib/contract";
import type { AppStatus, Health, Steps } from "../lib/types";
import { Button, CheckMark, Command, ErrorState, LinkButton, Loading, Notice, Segmented } from "../components/ui";
import { TokenForm } from "./Connect";
import type { PageProps } from "../pages";

const STEPS = [
  { id: "start", title: "Start the WebHUD", hint: "On the machine that runs the engine" },
  { id: "connect", title: "Connect this tab", hint: "With the token it printed" },
  { id: "checks", title: "Check the host", hint: "Sentinels, journals, database" },
  { id: "card", title: "Pair the card", hint: "Or the simulator" },
  { id: "tour", title: "Find your way", hint: `${MODULES.length} modules` },
] as const;
type StepId = (typeof STEPS)[number]["id"];

/** Commands that look like commands get a copy button; prose stays prose. */
function looksLikeCommand(fix: string): boolean {
  return /^(cd |python|uv |npm |docker|trading |set |export )/.test(fix);
}

function StartStep({ next }: { next: () => void }) {
  const [how, setHow] = useState<"uv" | "docker" | "loop">("uv");
  const health = useResource<Health>("/healthz");
  return (
    <div className="flex flex-col gap-5">
      <p className="text-ink-muted">The WebHUD is one process. It serves this app, the desk panel and the card's routes on one port, and reads the state directory the runners write.</p>
      <Segmented label="How to start it" value={how} onChange={setHow} options={[
        { value: "uv", label: "With uv" }, { value: "docker", label: "With Docker" }, { value: "loop", label: "Beside a paper loop" },
      ]} />
      {how === "uv" && <div className="flex flex-col gap-2">
        <p className="text-sm">Mint a token once, build this app once, then start the WebHUD on the state directory.</p>
        <Command>{"mkdir -p secrets && python -c \"import secrets;print(secrets.token_urlsafe(32))\" > secrets/webhud_token"}</Command>
        <Command>cd webhud && npm ci && npm run build && cd ..</Command>
        <Command>uv run --extra webhud --extra quant --extra graph webhud --state-dir state --db state/approval.db --auth-token-file secrets/webhud_token</Command>
      </div>}
      {how === "docker" && <div className="flex flex-col gap-2">
        <p className="text-sm">The image builds this app. The script writes the tokens once and never overwrites one.</p>
        <Command>cd deploy && ./mint-secrets.sh && docker compose up -d webhud</Command>
        <p className="meta">Then open http://127.0.0.1:8787/signup. The token is in deploy/secrets/webhud_token.</p>
      </div>}
      {how === "loop" && <div className="flex flex-col gap-2">
        <p className="text-sm">A paper loop with the card on boots its own WebHUD and prints its token.</p>
        <Command>python scripts/paper_kraken.py --interval 20 --require-card --webhud-port 8787</Command>
        <p className="meta">Kraken trades around the clock, so this works at any hour. scripts/paper_ib.py takes the same flags.</p>
      </div>}
      <div className="rounded-md border border-line bg-surface-sunk px-4 py-3 text-sm">
        {health.data ? <p className="flex items-center gap-2"><CheckMark ok />This page came from a WebHUD that answers its health check.</p>
          : health.error ? <p className="flex items-center gap-2"><CheckMark ok={false} />This page could not reach the WebHUD's health check. {health.error.recovery}</p>
          : <Loading label="Checking the WebHUD" />}
      </div>
      <div><Button onClick={next}>Next: connect<ArrowRight className="h-4 w-4" aria-hidden /></Button></div>
    </div>
  );
}

function ConnectStep({ next }: { next: () => void }) {
  const s = useSession();
  if (s.canFull) {
    return (
      <div className="flex flex-col gap-4">
        <Notice tone="success" title="Connected">{s.state === "open" ? "This WebHUD runs without a token. That is safe only on loopback; give it --auth-token-file before anything else can reach the port." : `With the full token. WebHUD ${s.who?.version ?? ""}, API ${s.who?.spec_version ?? ""}.`}</Notice>
        <div><Button onClick={next}>Next: check the host<ArrowRight className="h-4 w-4" aria-hidden /></Button></div>
      </div>
    );
  }
  return (
    <div className="flex max-w-md flex-col gap-4">
      {s.state === "read" && <Notice tone="warning" title="This tab holds the metrics token">It opens Hardware and the HUD only. The checks and the card need the full token.</Notice>}
      <TokenForm onConnected={(scope) => { if (scope !== "read") next(); }} cta="Connect and continue" />
      <p className="meta"><Link className="text-electric-text hover:underline" to="/forgot-password">Where is my token?</Link></p>
    </div>
  );
}

function ChecksStep({ next }: { next: () => void }) {
  const r = useResource<AppStatus>("/v1/app/status");
  if (r.error) return <ErrorState error={r.error} onRetry={r.reload} what="The host checks" />;
  if (!r.data) return <Loading label="Reading the host" />;
  const failing = r.data.checks.filter((c) => c.ok === false).length;
  return (
    <div className="flex flex-col gap-4">
      <p className="text-ink-muted">Read from this host just now. Nothing here changes a file: a fix is a step for you on the host.</p>
      <ul className="divide-y divide-line rounded-md border border-line">
        {r.data.checks.map((c) => (
          <li key={c.id} className="flex items-start gap-3 px-4 py-3">
            <span className="mt-0.5"><CheckMark ok={c.ok} /></span>
            <div className="min-w-0 flex-1">
              <p className="flex flex-wrap items-baseline justify-between gap-2"><span className="font-medium">{c.label}</span><span className="meta break-all">{c.detail}</span></p>
              {c.fix && (looksLikeCommand(c.fix) ? <div className="mt-2"><Command>{c.fix}</Command></div> : <p className="meta mt-1">{c.fix}</p>)}
            </div>
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap gap-2">
        <Button onClick={next}>{failing ? `Continue with ${failing} to fix later` : "Next: pair the card"}<ArrowRight className="h-4 w-4" aria-hidden /></Button>
        <Button variant="ghost" onClick={r.reload}>Check again</Button>
      </div>
    </div>
  );
}

function CardStep({ next }: { next: () => void }) {
  const r = useResource<AppStatus>("/v1/app/status", 3000);
  const cards = r.data?.cards ?? null;
  const origin = typeof location !== "undefined" ? location.origin : "http://127.0.0.1:8787";
  return (
    <div className="flex flex-col gap-5">
      <p className="text-ink-muted">With the card on, an order the Router accepts waits for a signature made on the device. Pair the TradeCard, or rehearse with the simulator.</p>
      <div className="rounded-md border border-line bg-surface-sunk px-4 py-3 text-sm" aria-live="polite">
        {cards === null ? <Loading label="Reading the card registry" />
          : cards > 0 ? <p className="flex items-center gap-2"><CheckMark ok />{cards} card{cards > 1 ? "s" : ""} registered with this WebHUD.</p>
          : <p className="flex items-center gap-2"><CheckMark ok={null} />No card registered yet. This updates as soon as one pairs.</p>}
      </div>
      <section>
        <h3 className="font-medium">The TradeCard</h3>
        <p className="meta mt-1">In the card's settings, set the WebHUD address to {origin} and the token to the one this tab used. It registers its public key on first boot.</p>
      </section>
      <section className="flex flex-col gap-2">
        <h3 className="font-medium">The simulator, from a laptop</h3>
        <Command>{`python scripts/approval_card_sim.py --webhud ${origin} --poll 1 --auth-token "$(cat secrets/webhud_token)"`}</Command>
        <p className="meta">It asks before each signature. Add --auto accept only for an unattended paper rehearsal.</p>
      </section>
      <div className="flex flex-wrap gap-2">
        <Button onClick={next}>{cards ? "Next: find your way" : "Pair later"}<ArrowRight className="h-4 w-4" aria-hidden /></Button>
      </div>
    </div>
  );
}

function TourStep({ finish }: { finish: () => void }) {
  return (
    <div className="flex flex-col gap-5">
      <p className="text-ink-muted">Every module reads the WebHUD. None of them places, approves or clears anything.</p>
      <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {MODULES.map((m) => (
          <li key={m.id}><Link to={m.path} className="focus-ring panel flex min-h-[44px] items-center justify-between gap-2 p-3 text-sm hover:border-tele/50">
            <span className="font-medium">{m.title}</span><span className="font-mono text-xs text-ink-muted">{m.path}</span></Link></li>
        ))}
      </ul>
      <div><Button onClick={finish}>Open the command centre<ArrowRight className="h-4 w-4" aria-hidden /></Button></div>
    </div>
  );
}

export default function Onboarding({ route }: PageProps) {
  const s = useSession();
  const { prefs } = usePrefs();
  const nav = useNavigate();
  const [current, setCurrent] = useState<StepId>("start");
  const [done, setDone] = useState<Partial<Steps>>({});
  const [resumed, setResumed] = useState(false);

  // Resume where the person left off, once the tab can read the app database.
  useEffect(() => {
    if (!s.canFull || resumed) return;
    api.get<{ steps: Steps }>("/v1/app/onboarding").then((r) => {
      setDone(r.steps);
      const first = STEPS.find((st) => !r.steps[st.id]);
      if (first && first.id !== "start") setCurrent(first.id);
      setResumed(true);
    }, () => setResumed(true));
  }, [s.canFull, resumed]);

  const mark = (id: StepId) => {
    setDone((d) => ({ ...d, [id]: d[id] ?? new Date().toISOString() }));
    if (s.canFull) void api.put(`/v1/app/onboarding/${id}`, { done: true }).catch(() => undefined);
  };
  const idx = STEPS.findIndex((st) => st.id === current);
  const go = (id: StepId) => { setCurrent(id); window.scrollTo({ top: 0 }); };
  const advance = () => {
    mark(current);
    if (current === "connect") mark("start");
    const nextStep = STEPS[idx + 1];
    if (nextStep) go(nextStep.id);
  };
  const locked = (id: StepId) => !s.canFull && (id === "checks" || id === "card" || id === "tour");
  const progress = useMemo(() => STEPS.filter((st) => done[st.id]).length, [done]);

  return (
    <div className="mx-auto mt-6 max-w-5xl">
      <h1 className="font-display text-3xl font-semibold tracking-tight">Get started</h1>
      <p className="mt-2 text-ink-muted">{route.question}. About five minutes; progress is saved on the WebHUD.</p>
      <p className="meta mt-1" aria-live="polite">{progress} of {STEPS.length} done · step {idx + 1}: {STEPS[idx].title}</p>
      <div className="mt-6 grid grid-cols-1 gap-6 md:grid-cols-[240px_1fr]">
        <nav aria-label="Onboarding steps">
          <ol className="flex gap-1 overflow-x-auto md:flex-col">
            {STEPS.map((st, i) => {
              const isDone = !!done[st.id];
              const isNow = st.id === current;
              return (
                <li key={st.id} className="shrink-0">
                  <button type="button" disabled={locked(st.id)} aria-current={isNow ? "step" : undefined} onClick={() => go(st.id)}
                    className={`focus-ring flex min-h-[44px] w-full items-center gap-3 rounded-md px-3 py-2 text-left disabled:cursor-not-allowed disabled:opacity-50 ${isNow ? "bg-surface-raised" : "hover:bg-surface-raised/60"}`}>
                    <span className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-xs ${isDone ? "border-good bg-good/15 text-good" : isNow ? "border-tele text-tele" : "border-line text-ink-muted"}`}>
                      {isDone ? <Check className="h-3.5 w-3.5" aria-label="Done" /> : i + 1}
                    </span>
                    <span className="min-w-0">
                      <span className={`block text-sm ${isNow ? "font-medium text-ink" : "text-ink-muted"}`}>{st.title}</span>
                      <span className="meta hidden md:block">{st.hint}</span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
        </nav>
        <section className="panel hud-corners min-w-0 p-5 sm:p-6" aria-labelledby="step-title">
          <h2 id="step-title" className="mb-4 font-display text-xl font-semibold">{STEPS[idx].title}</h2>
          {current === "start" && <StartStep next={advance} />}
          {current === "connect" && <ConnectStep next={advance} />}
          {current === "checks" && <ChecksStep next={advance} />}
          {current === "card" && <CardStep next={advance} />}
          {current === "tour" && <TourStep finish={() => { mark("tour"); nav(prefs.home || "/app"); }} />}
          {idx > 0 && (
            <button type="button" className="focus-ring mt-6 inline-flex min-h-[44px] items-center gap-2 rounded px-2 text-sm text-ink-muted hover:text-ink" onClick={() => go(STEPS[idx - 1].id)}>
              <ArrowLeft className="h-4 w-4" aria-hidden />Back to {STEPS[idx - 1].title.toLowerCase()}
            </button>
          )}
        </section>
      </div>
      {s.canFull && <p className="meta mt-6">Already set up? <LinkButton variant="quiet" to="/app">Skip to the command centre</LinkButton></p>}
    </div>
  );
}
