import { Link } from "react-router-dom";
import { Command, LinkButton } from "../components/ui";
import type { PageProps } from "../pages";

function Shell({ title, lede, children }: { title: string; lede: string; children: React.ReactNode }) {
  return (
    <div className="mx-auto mt-8 max-w-2xl">
      <h1 className="font-display text-3xl font-semibold tracking-tight">{title}</h1>
      <p className="mt-3 text-ink-muted">{lede}</p>
      <div className="panel mt-6 flex flex-col gap-5 p-6">{children}</div>
    </div>
  );
}

export function ForgotToken({ route }: PageProps) {
  return (
    <Shell title="Find the token again" lede={`${route.question}. There is no account to recover: the token is a file or a line on the host, and only someone at the host can read it.`}>
      <section className="flex flex-col gap-2">
        <h2 className="font-medium">Started with Docker</h2>
        <Command>cat deploy/secrets/webhud_token</Command>
        <p className="meta">The metrics token, which opens Hardware only, is in deploy/secrets/metrics_token.</p>
      </section>
      <section className="flex flex-col gap-2">
        <h2 className="font-medium">Started with uv and a token file</h2>
        <Command>cat secrets/webhud_token</Command>
        <p className="meta">Or whatever file --auth-token-file (TRADECARD_AUTH_TOKEN_FILE) points at.</p>
      </section>
      <section>
        <h2 className="font-medium">Started by a paper loop</h2>
        <p className="meta mt-1">The loop printed the token when it booted its WebHUD, and mints a new one each run. Scroll back in that terminal, or restart the loop and copy the new one.</p>
      </section>
      <div className="flex flex-wrap gap-2"><LinkButton to="/login">Connect</LinkButton><LinkButton variant="ghost" to="/reset-password">Change the token</LinkButton></div>
    </Shell>
  );
}

export function ResetToken({ route }: PageProps) {
  return (
    <Shell title="Change the token" lede={`${route.question}. A new token takes effect when the WebHUD restarts. Every tab, the card and the simulator then need the new one.`}>
      <ol className="flex list-decimal flex-col gap-4 pl-5">
        <li>
          <p className="font-medium">Write a new token over the old file</p>
          <div className="mt-2"><Command>{"python -c \"import secrets;print(secrets.token_urlsafe(32))\" > deploy/secrets/webhud_token"}</Command></div>
          <p className="meta mt-1">With uv, write it to the file --auth-token-file names instead. mint-secrets.sh never overwrites a token, so it cannot rotate one.</p>
        </li>
        <li>
          <p className="font-medium">Restart the WebHUD</p>
          <div className="mt-2"><Command>cd deploy && docker compose restart webhud</Command></div>
        </li>
        <li>
          <p className="font-medium">Give the card the new token</p>
          <p className="meta mt-1">The card's public key stays registered; only the bearer token it presents changes. Restart the simulator with the new --auth-token.</p>
        </li>
        <li>
          <p className="font-medium">Connect again here</p>
          <p className="meta mt-1">This tab's old token stops working at the restart. <Link to="/login" className="text-electric-text hover:underline">Connect</Link> with the new one.</p>
        </li>
      </ol>
    </Shell>
  );
}
