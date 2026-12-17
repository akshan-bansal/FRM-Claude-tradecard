import { ArrowRight, BookOpen, Cpu, FileCheck2, KeyRound, ShieldCheck, Signal } from "lucide-react";
import { MODULES, ROUTES } from "../lib/contract";
import { useResource } from "../lib/api";
import type { Health } from "../lib/types";
import { LinkButton } from "../components/ui";
import type { PageProps } from "../pages";

/** The route an order takes, drawn as stations: the page's one picture. */
export const STATIONS = [
  { icon: Signal, name: "Signal", what: "A strategy marks an entry on shifted indicators, never on the bar it trades." },
  { icon: ShieldCheck, name: "Router gates", what: "Kill switch, heat, per-trade risk, positions, minimum ticket, daily budget. Any one refuses." },
  { icon: KeyRound, name: "TradeCard", what: "Ed25519 over the exact bytes: venue, action, symbol, size, price, account, nonce." },
  { icon: BookOpen, name: "Broker", what: "Interactive Brokers for equities and derivatives, Kraken for crypto. Paper by default." },
  { icon: FileCheck2, name: "Ledger", what: "Every step a hash-chained row under state/ledger. Rows are never edited." },
] as const;

export function OrderPath({ compact = false }: { compact?: boolean }) {
  return (
    <ol className={`grid gap-3 ${compact ? "md:grid-cols-5" : "lg:grid-cols-5"}`} aria-label="The route an order takes">
      {STATIONS.map((s, i) => (
        <li key={s.name} className="panel hud-corners relative flex min-w-0 flex-col gap-2 p-4">
          <div className="flex items-center gap-2">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-tele/40 bg-tele/10 text-tele"><s.icon className="h-4 w-4" aria-hidden /></span>
            <span className="font-mono text-xs text-ink-muted">0{i + 1}</span>
            <h3 className="font-display text-base font-semibold">{s.name}</h3>
          </div>
          <p className="text-sm text-ink-muted">{s.what}</p>
          {i < STATIONS.length - 1 && (
            <ArrowRight className={`absolute -right-3 top-1/2 z-10 hidden h-5 w-5 -translate-y-1/2 rounded-full bg-carbon text-tele ${compact ? "md:block" : "lg:block"}`} aria-hidden />
          )}
        </li>
      ))}
    </ol>
  );
}

function HostChip() {
  const r = useResource<Health>("/healthz", 15000);
  if (r.error) return <p className="meta">This WebHUD did not answer its health check.</p>;
  if (!r.data) return null;
  return (
    <p className="inline-flex items-center gap-2 rounded-full border border-line px-3 py-1 text-xs text-ink-muted">
      <span className="h-2 w-2 rounded-full bg-good" aria-hidden />This WebHUD is up · {r.data.pending} prompt{r.data.pending === 1 ? "" : "s"} waiting for the card
    </p>
  );
}

export default function Home(_: PageProps) {
  return (
    <>
      <section className="mx-auto max-w-page px-4 pb-10 pt-12 lg:pt-16">
        <div className="grid grid-cols-1 items-end gap-8 lg:grid-cols-[1.1fr_1fr]">
          <div className="min-w-0">
            <HostChip />
            <h1 className="mt-4 font-display text-4xl font-semibold leading-[1.05] tracking-tight sm:text-5xl">
              Watch every order from signal to signature
            </h1>
          </div>
          <div className="min-w-0">
            <p className="text-base text-ink-muted">
              The WebHUD is the desk for a trading engine you run yourself. It shows the book, the queue waiting for
              the TradeCard and every gate's verdict, each figure traced to the journal row it came from. It reads;
              it never places, approves or clears anything.
            </p>
            <div className="mt-5 flex flex-wrap gap-2">
              <LinkButton to="/signup">Set up a WebHUD</LinkButton>
              <LinkButton variant="ghost" to="/login">Connect with a token</LinkButton>
            </div>
          </div>
        </div>
        <div className="mt-10"><OrderPath /></div>
      </section>

      <section className="border-y border-line bg-surface/50">
        <div className="mx-auto grid grid-cols-1 max-w-page gap-6 px-4 py-10 md:grid-cols-3">
          {[
            ["Paper first", "Every runner starts on paper. The autonomous daemon must run 14 days on paper with the same settings before it may touch money, and the code counts them."],
            ["A human gate, on top", "The card prompt appears only when the Router would already accept. ACCEPT adds a person; it never replaces a gate."],
            ["Nothing summed that should not be", "A CAD equity book and a USD crypto book stay separate. A meter no journal carries is drawn empty, never as zero."],
          ].map(([t, d]) => (
            <div key={t} className="min-w-0">
              <h2 className="font-display text-lg font-semibold">{t}</h2>
              <p className="mt-2 text-sm text-ink-muted">{d}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="mx-auto max-w-page px-4 py-12">
        <div className="grid grid-cols-1 items-center gap-6 lg:grid-cols-[1fr_1.2fr]">
          <div>
            <h2 className="font-display text-2xl font-semibold tracking-tight">{MODULES.length} modules, one contract</h2>
            <p className="mt-2 text-ink-muted">
              {ROUTES.length} pages, each bound to the WebHUD routes and atlas meters it reads in contracts/webhud_routes.v1.json.
              The server serves exactly those pages, and the tests fail if the two drift apart.
            </p>
            <div className="mt-4 flex flex-wrap gap-2">
              <LinkButton variant="ghost" to="/modules">See what each module reads</LinkButton>
              <LinkButton variant="quiet" to="/tradecard"><Cpu className="h-4 w-4" aria-hidden />The TradeCard</LinkButton>
            </div>
          </div>
          <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            {[[String(ROUTES.length), "Pages"], ["120", "Atlas meters"], ["3", "Token scopes"], ["0", "Trading write routes"]].map(([n, l]) => (
              <div key={l} className="panel p-4">
                <dt className="meta">{l}</dt>
                <dd className="mt-1 font-display text-3xl font-semibold tabular-nums">{n}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
    </>
  );
}
