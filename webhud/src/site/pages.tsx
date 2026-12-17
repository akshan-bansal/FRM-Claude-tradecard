import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { MODULES, moduleRoutes, CONTRACT } from "../lib/contract";
import { LinkButton } from "../components/ui";
import type { PageProps } from "../pages";
import { OrderPath } from "./Home";

function SitePage({ kicker, title, lede, children }: { kicker: string; title: string; lede: string; children: ReactNode }) {
  return (
    <article className="mx-auto max-w-page px-4 pb-6 pt-12">
      <p className="text-sm font-medium text-tele">{kicker}</p>
      <h1 className="mt-2 max-w-3xl font-display text-4xl font-semibold leading-[1.08] tracking-tight">{title}</h1>
      <p className="mt-4 max-w-2xl text-base text-ink-muted">{lede}</p>
      <div className="mt-10">{children}</div>
    </article>
  );
}

function Rows({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="divide-y divide-line border-y border-line">
      {rows.map(([k, v]) => (
        <div key={k} className="grid grid-cols-1 gap-1 py-4 sm:grid-cols-[220px_1fr] sm:gap-6">
          <dt className="font-medium">{k}</dt>
          <dd className="text-ink-muted">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function PlatformPage({ route }: PageProps) {
  return (
    <SitePage kicker={route.title} title="One path for every order, paper or money" lede={route.question + ". Paper and money runners are one build: a difference between them has to be listed with its reason, or the tests fail."}>
      <OrderPath />
      <div className="mt-10 grid grid-cols-1 gap-8 lg:grid-cols-2">
        <section>
          <h2 className="font-display text-xl font-semibold">Two ways to trade, one Router</h2>
          <Rows rows={[
            ["Analyst mode", "Claude weighs the algorithm's signal against macro, cost and fit, then places an order through the same Router. It refuses live mode unless the human typed it."],
            ["Autonomous daemon", "Python decides on a schedule, on one broker, under a daily trade cap and a daily notional cap, after 14 days on paper with the same settings."],
            ["TradeCard (opt-in)", "A third gate after the Router: the card signs the exact bytes, or the order does not go."],
          ]} />
        </section>
        <section>
          <h2 className="font-display text-xl font-semibold">What the WebHUD adds</h2>
          <Rows rows={[
            ["Read routes", "The book, the queue, the passbook, 120 meters charted from the journals, the ledger and its chains."],
            ["Its own small database", "Preferences, saved panel layouts and onboarding progress. SQLite beside the state, or Postgres by URL. Never a trading fact."],
            ["No trading writes", "No route here places, approves, cancels or clears. Those stay on the host and the card."],
          ]} />
        </section>
      </div>
    </SitePage>
  );
}

export function ModulesPage({ route }: PageProps) {
  return (
    <SitePage kicker={route.title} title="Every page, and what it reads" lede={`${route.question}. This list is the route contract itself (version ${CONTRACT.version}), so it cannot fall behind the app.`}>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {MODULES.map((m) => (
          <section key={m.id} className="panel p-5">
            <h2 className="font-display text-lg font-semibold">{m.title}</h2>
            <ul className="mt-3 divide-y divide-line">
              {moduleRoutes(m.id).map((r) => (
                <li key={r.path} className="py-2.5">
                  <p className="flex flex-wrap items-baseline justify-between gap-2"><span className="font-medium">{r.title}</span><span className="font-mono text-xs text-ink-muted">{r.path}</span></p>
                  <p className="meta mt-0.5">{r.question}{r.meters.length ? ` · ${r.meters.length} meter${r.meters.length > 1 ? "s" : ""}` : ""}{r.reads.length ? ` · reads ${r.reads.join(", ")}` : ""}</p>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </SitePage>
  );
}

export function UseCasesPage({ route }: PageProps) {
  const cases: [string, string, string][] = [
    ["A desk of one", "You run the paper loops on a laptop or a small server and want one screen for the book, the queue and the gates.", "/app"],
    ["Paper before money", "You are counting the 14 paper days for the daemon and want to see each SESSION_PLAN, fingerprint and halt as it happens.", "/app/data/sync"],
    ["Card in hand", "You approve on the TradeCard and want to compare its screen with the fingerprint on the desk before you tap.", "/app/trade-desk"],
    ["Research review", "You read walk-forward survivors, conviction tiers and the regime signals beside the book they would trade.", "/app/analytics/lab"],
    ["Host watch", "You keep the read-only token on a wall display: CPU, memory, storage and journal ages, nothing about money.", "/app/hardware"],
  ];
  return (
    <SitePage kicker={route.title} title="Who keeps a WebHUD open" lede={`${route.question}. Each use starts from a page that already exists.`}>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {cases.map(([t, d, to]) => (
          <section key={t} className="panel flex flex-col p-5">
            <h2 className="font-display text-lg font-semibold">{t}</h2>
            <p className="mt-2 flex-1 text-sm text-ink-muted">{d}</p>
            <Link className="focus-ring mt-3 inline-flex min-h-[44px] items-center text-sm text-electric-text hover:underline" to={to}>Open {to}</Link>
          </section>
        ))}
      </div>
    </SitePage>
  );
}

export function ResearchPage({ route }: PageProps) {
  return (
    <SitePage kicker={route.title} title="Research lanes, held to out-of-sample tests" lede={`${route.question}. Research informs the gates; it never loosens one.`}>
      <Rows rows={[
        ["Walk-forward survivors", "Strategy and symbol pairs are kept only if they hold up out of sample. The conviction matrix tiers them robust or watch."],
        ["Spectral VaR", "An opt-in gate over the BSM spectral fit. It applies to entries only and may trim or reject, never enlarge."],
        ["4-D HMM", "A hidden Markov model over returns, variance changes, a z-score and the variance risk premium, with atoms capped at ten."],
        ["GJR-GARCH baseline", "Filtered historical simulation with an asymmetric volatility response. The next forward-look Monte Carlo builds on it."],
        ["Lookahead guard", "Indicators are shifted before comparison, and every strategy ships a test that fails if it peeks."],
        ["Under two years is flagged", "A backtest on less than two years of data is marked as an overfitting risk."],
      ]} />
      <div className="mt-6"><LinkButton variant="ghost" to="/app/analytics/models">See the model tiers</LinkButton></div>
    </SitePage>
  );
}

export function SecurityPage({ route }: PageProps) {
  return (
    <SitePage kicker={route.title} title="Three tokens, each opening less than the last" lede={`${route.question}. The tokens decide what can be read. Money is decided by the gates, the card and the human on the host.`}>
      <div className="table-wrap panel">
        <table className="data-table">
          <thead><tr><th>Token</th><th>Opens</th><th>Never opens</th></tr></thead>
          <tbody>
            <tr><td className="font-medium">Full</td><td>Every /v1 route: book, queue, passbook, ledger, meters, this app.</td><td>Nothing on the host itself: it cannot clear a halt or place an order through this app.</td></tr>
            <tr><td className="font-medium">Metrics (read)</td><td>/metrics, /v1/device and the Port.os HUD page.</td><td>Any journal, prompt or ledger row.</td></tr>
            <tr><td className="font-medium">Bridge</td><td>/v1/bridge/prompts, the queue as the card shows it, for the Port.os agent.</td><td>Everything else, including answering a prompt.</td></tr>
          </tbody>
        </table>
      </div>
      <div className="mt-10 grid grid-cols-1 gap-8 lg:grid-cols-2">
        <section>
          <h2 className="font-display text-xl font-semibold">What protects the money</h2>
          <Rows rows={[
            ["Router gates", "Kill switch, heat cap, per-trade risk, max positions, minimum ticket, daily trade and notional caps."],
            ["Kill switches", "state/HALTED stops money; state/HALTED_PAPER stops paper. Only a human clears either, on the host."],
            ["The card", "Signs broker, action, symbol, shares, entry, notional, account, intent id and a nonce. Change one byte and the signature fails."],
            ["The ledger", "Hash-chained rows. A correction is a new row; a broken chain is reported, never repaired."],
          ]} />
        </section>
        <section>
          <h2 className="font-display text-xl font-semibold">What this app does with a token</h2>
          <Rows rows={[
            ["Where it lives", "In this browser tab's session storage, under tc.webhud.token. Closing the tab forgets it."],
            ["How it travels", "As a bearer header to the same WebHUD that served the page. Never in a URL."],
            ["Page policy", "Scripts from this host only; no third-party trackers, no payment or sign-in providers."],
          ]} />
        </section>
      </div>
    </SitePage>
  );
}

export function AboutPage({ route }: PageProps) {
  return (
    <SitePage kicker={route.title} title="Built for one operator, in the open" lede={`${route.question}.`}>
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-2">
        <Rows rows={[
          ["What it is", "The web app of trading-live-claude: an algorithmic trading framework with paper by default and live mode behind multi-step confirmation."],
          ["Where it runs", "On your own machine or server, next to the engine. There is no hosted service and no account to create."],
          ["Where the QuantPort design came from", "An earlier app whose backend was lost. Its look and its pages were kept; every page now reads the WebHUD instead."],
        ]} />
        <section id="contact" className="panel p-5">
          <h2 className="font-display text-lg font-semibold">Reach the maintainers</h2>
          <p className="mt-2 text-sm text-ink-muted">Changes and issues go through the project's repository. For a problem on your host, copy the error details from the page that failed and include the WebHUD version from Settings.</p>
          <div className="mt-4"><LinkButton variant="ghost" to="/signup">Set up a WebHUD</LinkButton></div>
        </section>
      </div>
    </SitePage>
  );
}

export function PricingPage({ route }: PageProps) {
  return (
    <SitePage kicker={route.title} title="No subscription. The costs are the broker's and the host's" lede={`${route.question}. ${route.note ?? ""}`}>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {[
          ["The software", "Free to run", "Self-hosted. No plan, no checkout, no seat count."],
          ["The broker", "Per their schedule", "Commissions and spreads at Interactive Brokers and Kraken. The Costs page shows what the journals recorded."],
          ["The host", "Your machine", "A laptop runs the paper loops. A small always-on server suits the daemon and the WebHUD."],
        ].map(([t, p, d]) => (
          <section key={t} className="panel p-5">
            <h2 className="text-sm font-medium text-ink-muted">{t}</h2>
            <p className="mt-1 font-display text-2xl font-semibold">{p}</p>
            <p className="mt-2 text-sm text-ink-muted">{d}</p>
          </section>
        ))}
      </div>
      <div className="mt-6 flex flex-wrap gap-2"><LinkButton to="/signup">Set up a WebHUD</LinkButton><LinkButton variant="ghost" to="/app/settings/billing">See recorded costs</LinkButton></div>
    </SitePage>
  );
}

const CANON = ["broker", "action", "symbol", "shares", "entry", "notional", "account", "intent_id", "nonce"];

export function DevicePage({ route }: PageProps) {
  const sample = ["kraken", "Buy", "XBTUSD", "0.0125", "64210.50", "802.63", "PAPER-01", "8f3c…", "a91e…"];
  return (
    <SitePage kicker={route.title} title="A card that signs exactly what it shows" lede={`${route.question}. The ACCEPT is a signature made on the device; nothing on a screen can make it.`}>
      <section className="panel hud-corners p-5" aria-label="The signed bytes">
        <h2 className="text-sm font-medium text-ink-muted">The canonical bytes, joined with |</h2>
        <div className="scroll-thin mt-3 flex gap-1 overflow-x-auto pb-1">
          {CANON.map((c, i) => (
            <div key={c} className="min-w-[96px] shrink-0 rounded-md border border-line bg-surface-sunk px-3 py-2">
              <p className="font-mono text-xs text-tele">{c}</p>
              <p className="mt-1 font-mono text-sm">{sample[i]}</p>
            </div>
          ))}
        </div>
        <p className="meta mt-3">Example values. The fingerprint, the head and tail of the SHA-256 of these bytes, appears on the card and on the desk so the two can be compared by eye.</p>
      </section>
      <div className="mt-10">
        <Rows rows={[
          ["Pairing", "The card registers an Ed25519 public key with the WebHUD. Signatures are checked against it on every response."],
          ["Single use", "A server-minted nonce in every prompt means a signature cannot be replayed."],
          ["Venue bound", "The broker is in the bytes, so a prompt cannot be moved to another venue without a fresh signature."],
          ["Expiry", "A prompt not answered within its time-to-live expires, and the order does not go."],
          ["Without silicon", "scripts/approval_card_sim.py speaks the same protocol from a laptop, for paper rehearsals."],
        ]} />
      </div>
    </SitePage>
  );
}
