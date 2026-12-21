import { useEffect, useId, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, Check, CheckCircle2, CircleDashed, Copy, Info, Loader2, XCircle } from "lucide-react";
import type { ApiError } from "../lib/api";

type Variant = "primary" | "ghost" | "quiet";
const VARIANTS: Record<Variant, string> = {
  primary: "bg-electric text-white hover:bg-electric/90 disabled:bg-electric/40",
  ghost: "border border-line text-ink hover:bg-surface-raised disabled:opacity-50",
  quiet: "text-ink-muted hover:text-ink hover:bg-surface-raised disabled:opacity-50",
};

interface BtnProps extends ButtonHTMLAttributes<HTMLButtonElement> { variant?: Variant; busy?: boolean }

export function Button({ variant = "primary", busy, children, className = "", disabled, type = "button", ...rest }: BtnProps) {
  return (
    <button type={type} disabled={disabled || busy} aria-busy={busy || undefined}
      className={`focus-ring inline-flex min-h-[44px] items-center justify-center gap-2 rounded-md px-4 text-sm font-medium disabled:cursor-not-allowed ${VARIANTS[variant]} ${className}`}
      {...rest}>
      {busy && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
      {children}
    </button>
  );
}

export function LinkButton({ to, children, variant = "primary", className = "" }: { to: string; children: ReactNode; variant?: Variant; className?: string }) {
  return (
    <Link to={to} className={`focus-ring inline-flex min-h-[44px] items-center justify-center gap-2 rounded-md px-4 text-sm font-medium ${VARIANTS[variant]} ${className}`}>
      {children}
    </Link>
  );
}

type Tone = "error" | "success" | "info" | "warning";
const TONE: Record<Tone, string> = {
  error: "border-bad/40 bg-bad/10 text-ink",
  success: "border-good/40 bg-good/10 text-ink",
  info: "border-line bg-surface-raised/60 text-ink",
  warning: "border-caution/40 bg-caution/10 text-ink",
};
const TONE_ICON = { error: XCircle, success: CheckCircle2, info: Info, warning: AlertTriangle };
const TONE_COLOUR = { error: "text-bad-text", success: "text-good", info: "text-ink-muted", warning: "text-caution" };

export function Notice({ tone, title, children }: { tone: Tone; title?: string; children?: ReactNode }) {
  const Icon = TONE_ICON[tone];
  return (
    <div role={tone === "error" ? "alert" : "status"} className={`flex items-start gap-3 rounded-md border px-4 py-3 text-sm ${TONE[tone]}`}>
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${TONE_COLOUR[tone]}`} aria-hidden />
      <div className="min-w-0 break-words">
        {title && <p className="font-medium">{title}</p>}
        {children && <div className={title ? "mt-1 text-ink-muted" : ""}>{children}</div>}
      </div>
    </div>
  );
}

export function CopyButton({ text, label = "Copy", className = "" }: { text: string; label?: string; className?: string }) {
  const [state, setState] = useState<"idle" | "done" | "failed">("idle");
  useEffect(() => { if (state === "idle") return; const t = window.setTimeout(() => setState("idle"), 1800); return () => window.clearTimeout(t); }, [state]);
  return (
    <button type="button" className={`focus-ring inline-flex min-h-[44px] items-center gap-2 rounded-md px-3 text-xs text-ink-muted hover:bg-surface-raised hover:text-ink ${className}`}
      onClick={() => navigator.clipboard.writeText(text).then(() => setState("done"), () => setState("failed"))}>
      {state === "done" ? <Check className="h-4 w-4 text-good" aria-hidden /> : <Copy className="h-4 w-4" aria-hidden />}
      <span aria-live="polite">{state === "done" ? "Copied" : state === "failed" ? "Select and copy it instead" : label}</span>
    </button>
  );
}

/** An error says what happened, what to do next, and offers its details for the host's log. */
export function ErrorState({ error, onRetry, what = "This panel" }: { error: ApiError; onRetry?: () => void; what?: string }) {
  return (
    <div role="alert" className="rounded-md border border-bad/40 bg-bad/10 px-4 py-3 text-sm">
      <p className="font-medium text-ink">{what} could not load: {error.message}</p>
      <p className="mt-1 text-ink-muted">{error.recovery}</p>
      <div className="mt-2 flex flex-wrap items-center gap-1">
        {onRetry && <Button variant="ghost" onClick={onRetry}>Try again</Button>}
        {error.status === 401 && <LinkButton variant="ghost" to={`/login?next=${encodeURIComponent(location.pathname)}`}>Connect</LinkButton>}
        <CopyButton text={error.report} label="Copy error details" />
      </div>
    </div>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-start gap-2 rounded-md border border-dashed border-line px-4 py-5">
      <p className="flex items-center gap-2 text-sm font-medium text-ink"><CircleDashed className="h-4 w-4 text-ink-muted" aria-hidden />{title}</p>
      {children && <div className="max-w-prose text-sm text-ink-muted">{children}</div>}
      {action}
    </div>
  );
}

export function Skeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="flex flex-col gap-2" aria-hidden>
      {Array.from({ length: rows }, (_, i) => <div key={i} className="h-4 animate-pulse rounded bg-surface-raised" style={{ width: `${90 - i * 12}%` }} />)}
    </div>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return <div role="status" className="py-2"><span className="sr-only">{label}</span><Skeleton /></div>;
}

export function PageHeader({ title, question, right, note }: { title: string; question: string; right?: ReactNode; note?: string }) {
  return (
    <header className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div className="min-w-0 max-w-3xl">
        <h1 className="font-display text-2xl font-semibold tracking-tight text-ink">{title}</h1>
        <p className="mt-1 text-base text-ink-muted">{question}</p>
        {note && <p className="mt-2 text-sm text-ink-muted">{note}</p>}
      </div>
      {right && <div className="flex flex-wrap items-center gap-2">{right}</div>}
    </header>
  );
}

export function Panel({ title, meta, children, actions, className = "", corners = false, id }: {
  title?: string; meta?: ReactNode; children: ReactNode; actions?: ReactNode; className?: string; corners?: boolean; id?: string;
}) {
  return (
    <section id={id} className={`panel p-4 ${corners ? "hud-corners" : ""} ${className}`} aria-label={title}>
      {(title || actions) && (
        <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0">
            {title && <h2 className="text-base font-semibold text-ink">{title}</h2>}
            {meta && <div className="meta mt-0.5">{meta}</div>}
          </div>
          {actions && <div className="flex items-center gap-1">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: "good" | "bad" | "caution" }) {
  const colour = tone === "good" ? "text-good" : tone === "bad" ? "text-bad-text" : tone === "caution" ? "text-caution" : "text-ink";
  return (
    <div className="min-w-0">
      <p className="meta">{label}</p>
      <p className={`mt-1 truncate font-display text-2xl font-semibold tabular-nums ${colour}`}>{value}</p>
      {sub && <p className="meta mt-0.5 truncate">{sub}</p>}
    </div>
  );
}

export function Segmented<T extends string>({ label, value, options, onChange }: {
  label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex flex-wrap rounded-md border border-line bg-surface-sunk p-0.5">
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} onClick={() => onChange(o.value)}
          className={`focus-ring min-h-[44px] rounded px-3 text-sm ${value === o.value ? "bg-electric/20 text-electric-text" : "text-ink-muted hover:text-ink"}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Tabs<T extends string>({ label, value, tabs, onChange }: { label: string; value: T; tabs: { id: T; label: string; count?: number }[]; onChange: (v: T) => void }) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const idx = tabs.findIndex((t) => t.id === value);
  return (
    <div role="tablist" aria-label={label} className="scroll-thin mb-4 flex gap-1 overflow-x-auto overflow-y-hidden border-b border-line"
      onKeyDown={(e) => {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        const n = (idx + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
        onChange(tabs[n].id);
        refs.current[n]?.focus();
      }}>
      {tabs.map((t, i) => (
        <button key={t.id} ref={(el) => { refs.current[i] = el; }} type="button" role="tab" id={`tab-${t.id}`} aria-selected={t.id === value}
          aria-controls={`panel-${t.id}`} tabIndex={t.id === value ? 0 : -1} onClick={() => onChange(t.id)}
          className={`focus-ring -mb-px min-h-[44px] shrink-0 border-b-2 px-3 text-sm ${t.id === value ? "border-tele text-ink" : "border-transparent text-ink-muted hover:text-ink"}`}>
          {t.label}{t.count !== undefined && <span className="ml-2 rounded bg-surface-raised px-1.5 py-0.5 font-mono text-xs">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

export function TabPanel({ id, children }: { id: string; children: ReactNode }) {
  return <div role="tabpanel" id={`panel-${id}`} aria-labelledby={`tab-${id}`}>{children}</div>;
}

export function Badge({ tone = "neutral", children }: { tone?: "neutral" | "good" | "bad" | "caution" | "info"; children: ReactNode }) {
  const c = {
    neutral: "border-line text-ink-muted",
    good: "border-good/40 text-good",
    bad: "border-bad/50 text-bad-text",
    caution: "border-caution/50 text-caution",
    info: "border-electric/40 text-electric-text",
  }[tone];
  return <span className={`inline-flex items-center gap-1 whitespace-nowrap rounded border px-1.5 py-0.5 text-xs ${c}`}>{children}</span>;
}

export function CheckMark({ ok }: { ok: boolean | null }) {
  if (ok === null) return <CircleDashed className="h-4 w-4 shrink-0 text-ink-muted" aria-label="Unknown" />;
  return ok ? <CheckCircle2 className="h-4 w-4 shrink-0 text-good" aria-label="Passing" />
    : <XCircle className="h-4 w-4 shrink-0 text-bad-text" aria-label="Needs attention" />;
}

/** A shell command to copy: the app never runs anything on the host itself. */
export function Command({ children }: { children: string }) {
  return (
    <div className="flex min-w-0 items-center gap-1 rounded-md border border-line bg-surface-sunk pl-3">
      <code className="scroll-thin min-w-0 flex-1 overflow-x-auto whitespace-nowrap py-2 font-mono text-xs text-ink">{children}</code>
      <CopyButton text={children} />
    </div>
  );
}

/** A text field that validates when it loses focus and clears its error when edited. */
export function TextField({ label, hint, value, onChange, validate, type = "text", autoComplete, inputMode, id, mono }: {
  label: string; hint?: string; value: string; onChange: (v: string) => void; validate?: (v: string) => string | null;
  type?: string; autoComplete?: string; inputMode?: "decimal" | "text"; id?: string; mono?: boolean;
}) {
  const auto = useId();
  const fid = id ?? auto;
  const [error, setError] = useState<string | null>(null);
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <label htmlFor={fid} className="text-sm font-medium text-ink">{label}</label>
      <input id={fid} className={`field ${mono ? "font-mono" : ""}`} type={type} value={value} autoComplete={autoComplete} inputMode={inputMode}
        aria-invalid={error ? true : undefined} aria-describedby={`${fid}-hint ${fid}-err`}
        onChange={(e) => { setError(null); onChange(e.target.value); }}
        onFocus={() => setError(null)}
        onBlur={() => setError(validate ? validate(value) : null)} />
      {hint && !error && <p id={`${fid}-hint`} className="meta">{hint}</p>}
      {error && <p id={`${fid}-err`} className="text-xs text-bad-text">{error}</p>}
    </div>
  );
}
