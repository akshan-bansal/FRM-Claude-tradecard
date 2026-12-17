import { Link } from "react-router-dom";

/** The WebHUD mark: a meter needle on a dial arc, in the instrument cyan. */
export function Wordmark({ to = "/", size = "md" }: { to?: string; size?: "sm" | "md" }) {
  const s = size === "sm" ? 22 : 28;
  return (
    <Link to={to} className="focus-ring inline-flex min-h-[44px] items-center gap-2 rounded-md pr-2" aria-label="WebHUD home">
      <svg width={s} height={s} viewBox="0 0 28 28" aria-hidden>
        <rect x="1" y="1" width="26" height="26" rx="7" fill="rgb(var(--surface))" stroke="rgb(var(--line))" />
        <path d="M6.5 18a7.5 7.5 0 0 1 15 0" fill="none" stroke="rgb(var(--muted))" strokeWidth="1.6" strokeLinecap="round" />
        <path d="M14 18l4.6-5.4" stroke="rgb(var(--tele))" strokeWidth="2" strokeLinecap="round" />
        <circle cx="14" cy="18" r="1.8" fill="rgb(var(--tele))" />
      </svg>
      <span className={`font-display font-semibold tracking-tight text-ink ${size === "sm" ? "text-base" : "text-lg"}`}>WebHUD</span>
    </Link>
  );
}
