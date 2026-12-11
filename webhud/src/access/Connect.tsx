import { useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Eye, EyeOff, KeyRound } from "lucide-react";
import { ApiError } from "../lib/api";
import { useSession } from "../lib/session";
import { ROUTES } from "../lib/contract";
import { Button, LinkButton, Notice } from "../components/ui";
import type { PageProps } from "../pages";

/** A ?next= target is followed only if it is one of the app's own pages. */
export function safeNext(next: string | null, fallback = "/app"): string {
  if (!next) return fallback;
  const path = next.split("?")[0];
  return ROUTES.some((r) => r.path === path) ? next : fallback;
}

export function TokenForm({ onConnected, cta = "Connect" }: { onConnected: (scope: string) => void; cta?: string }) {
  const s = useSession();
  const [token, setToken] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [fieldError, setFieldError] = useState<string | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  const check = (v: string) => (v.trim() ? null : "Paste the token the WebHUD printed when it started.");

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const msg = check(token);
    if (msg) { setFieldError(msg); return; }
    setBusy(true);
    setError(null);
    try {
      const who = await s.connect(token);
      onConnected(who.scope);
    } catch (err) {
      setError(err instanceof ApiError ? err : new ApiError(0, "/v1/app/whoami", String(err)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} noValidate className="flex flex-col gap-4">
      <div className="flex flex-col gap-1.5">
        <label htmlFor="token" className="text-sm font-medium">WebHUD token</label>
        <div className="flex gap-2">
          <input id="token" name="token" className="field font-mono" type={show ? "text" : "password"} value={token} autoComplete="off" spellCheck={false}
            aria-invalid={fieldError ? true : undefined} aria-describedby="token-help token-err"
            onChange={(e) => { setToken(e.target.value); setFieldError(null); setError(null); }}
            onFocus={() => setFieldError(null)}
            onBlur={() => setFieldError(token ? check(token) : null)} />
          <button type="button" className="focus-ring inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md border border-line text-ink-muted hover:text-ink"
            onClick={() => setShow((v) => !v)} aria-label={show ? "Hide the token" : "Show the token"} aria-pressed={show}>
            {show ? <EyeOff className="h-4 w-4" aria-hidden /> : <Eye className="h-4 w-4" aria-hidden />}
          </button>
        </div>
        {fieldError ? <p id="token-err" className="text-xs text-bad-text">{fieldError}</p>
          : <p id="token-help" className="meta">Kept in this tab only and sent to this WebHUD as a bearer header. The full token opens everything; the metrics token opens Hardware.</p>}
      </div>
      {error && (
        <Notice tone="error" title={error.status === 401 ? "That token does not open this WebHUD" : "The WebHUD did not answer"}>
          {error.status === 401 ? "Copy it again from where the WebHUD printed it, or from deploy/secrets/webhud_token. Tokens are case-sensitive." : error.recovery}
        </Notice>
      )}
      <Button type="submit" busy={busy}><KeyRound className="h-4 w-4" aria-hidden />{cta}</Button>
    </form>
  );
}

export default function Connect({ route }: PageProps) {
  const nav = useNavigate();
  const [params] = useSearchParams();
  const s = useSession();
  const next = safeNext(params.get("next"));
  return (
    <div className="mx-auto mt-8 grid grid-cols-1 max-w-4xl gap-8 md:grid-cols-[1fr_1.1fr]">
      <div className="min-w-0">
        <h1 className="font-display text-3xl font-semibold tracking-tight">Connect to this WebHUD</h1>
        <p className="mt-3 text-ink-muted">{route.question}. {route.note}</p>
        <ul className="mt-6 space-y-3 text-sm text-ink-muted">
          <li><span className="font-medium text-ink">Started it with a paper loop?</span> The loop printed the token as it booted.</li>
          <li><span className="font-medium text-ink">Started it with Docker?</span> It is in deploy/secrets/webhud_token.</li>
          <li><span className="font-medium text-ink">New here?</span> <Link className="focus-ring inline-flex min-h-[44px] items-center rounded px-1 text-electric-text hover:underline" to="/signup">Set up a WebHUD</Link> first.</li>
        </ul>
      </div>
      <div className="panel hud-corners p-6">
        {s.canFull ? (
          <div className="flex flex-col gap-4">
            <Notice tone="success" title="This tab is already connected">{s.state === "open" ? "This WebHUD runs without a token, so every page opens. Keep it on loopback." : "With the full token."}</Notice>
            <LinkButton to={next}>Open the desk</LinkButton>
          </div>
        ) : (
          <TokenForm onConnected={(scope) => nav(scope === "read" ? "/app/hardware" : next, { replace: true })} />
        )}
        <p className="meta mt-4"><Link className="text-electric-text hover:underline" to="/forgot-password">Where is my token?</Link></p>
      </div>
    </div>
  );
}
