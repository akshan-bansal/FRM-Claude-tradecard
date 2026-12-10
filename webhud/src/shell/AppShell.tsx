import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Activity, BookOpen, Cpu, Database, Eye, FlaskConical, Gauge, Lock, PanelsTopLeft, Settings, ShieldCheck, Zap, type LucideIcon } from "lucide-react";
import { MODULES, moduleRoutes, ROUTES } from "../lib/contract";
import { useSession } from "../lib/session";
import { usePrefs } from "../lib/prefs";
import { useResource } from "../lib/api";
import type { AppStatus, Book, Books } from "../lib/types";
import { Wordmark } from "./Wordmark";

const ICONS: Record<string, LucideIcon> = {
  command: Gauge, portfolio: BookOpen, analytics: Activity, viewpoint: Eye, simulations: FlaskConical,
  execution: Zap, "trade-desk": ShieldCheck, data: Database, hardware: Cpu, settings: Settings,
};

export function bookLabel(b: Book): string {
  const venue = b.venue && b.venue !== "unknown" ? `${b.venue} ${b.asset_class !== "unknown" ? b.asset_class : ""}`.trim() : "Book";
  return `${venue} · ${b.currency} · ${b.session_id}`;
}

function BookPicker() {
  const { canFull } = useSession();
  const { prefs, save } = usePrefs();
  const r = useResource<Books>(canFull ? "/v1/books" : null, 30000);
  const books = r.data?.books ?? [];
  if (!canFull) return null;
  if (!books.length) return <span className="meta hidden sm:inline">No book yet</span>;
  const current = prefs.default_book ?? books[0].session_id;
  return (
    <label className="flex min-w-0 items-center gap-2">
      <span className="sr-only">Book</span>
      <select className="field max-w-[52vw] py-0 sm:max-w-[300px]" value={current}
        onChange={(e) => { void save({ default_book: e.target.value }).catch(() => undefined); }}>
        {books.map((b) => <option key={b.session_id} value={b.session_id}>{bookLabel(b)}</option>)}
      </select>
    </label>
  );
}

function StatusPill() {
  const { canFull } = useSession();
  const r = useResource<AppStatus>(canFull ? "/v1/app/status" : null, 15000);
  if (!canFull || !r.data) return null;
  const { kill, pending } = r.data;
  const halted = kill.money === true;
  const paperHalted = kill.paper === true;
  return (
    <NavLink to="/app/trade-desk" className={`focus-ring hidden min-h-[44px] items-center gap-2 rounded-md border px-3 text-xs sm:inline-flex ${halted ? "border-bad/60 text-bad-text" : paperHalted ? "border-caution/60 text-caution" : "border-line text-ink-muted"}`}>
      <span className={`h-2 w-2 rounded-full ${halted ? "bg-bad" : paperHalted ? "bg-caution" : "bg-good"}`} aria-hidden />
      {halted ? "Money halted" : paperHalted ? "Paper halted" : "Gates clear"}
      {pending ? <span className="rounded bg-electric/20 px-1.5 text-electric-text">{pending} waiting</span> : null}
    </NavLink>
  );
}

function KillBanner() {
  const { canFull } = useSession();
  const r = useResource<AppStatus>(canFull ? "/v1/app/status" : null, 15000);
  if (!r.data) return null;
  const { kill } = r.data;
  if (!kill.money && !kill.paper) return null;
  return (
    <div role="alert" className={`border-b px-4 py-2 text-sm ${kill.money ? "border-bad/50 bg-bad/15" : "border-caution/50 bg-caution/10"}`}>
      <div className="mx-auto flex max-w-page flex-wrap items-center gap-x-2">
        <strong className="font-semibold">{kill.money ? "The money kill switch is tripped." : "The paper kill switch is tripped."}</strong>
        <span className="text-ink-muted">{kill.money ? "state/HALTED exists, so no money order opens new risk." : "A paper drawdown stopped paper; money reads only state/HALTED."} Only a human clears it, on the host. This app never does.</span>
      </div>
    </div>
  );
}

function SubNav() {
  const loc = useLocation();
  const here = ROUTES.find((r) => r.path === loc.pathname);
  if (!here?.module) return null;
  const items = moduleRoutes(here.module);
  if (items.length < 2) return null;
  return (
    <nav aria-label="Pages in this module" className="scroll-thin mb-5 flex gap-1 overflow-x-auto border-b border-line">
      {items.map((r) => (
        <NavLink key={r.path} to={r.path} end
          className={({ isActive }) => `focus-ring -mb-px inline-flex min-h-[44px] shrink-0 items-center border-b-2 px-3 text-sm ${isActive ? "border-tele text-ink" : "border-transparent text-ink-muted hover:text-ink"}`}>
          {r.title}
        </NavLink>
      ))}
    </nav>
  );
}

export function AppShell() {
  const s = useSession();
  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2">Skip to the page</a>
      <header className="sticky top-0 z-40 border-b border-line bg-carbon/90 backdrop-blur" style={{ paddingTop: "env(safe-area-inset-top, 0px)" }}>
        <div className="flex h-14 items-center gap-2 px-4 lg:px-5">
          <Wordmark to="/app" size="sm" />
          <div className="ml-1 min-w-0"><BookPicker /></div>
          <div className="ml-auto flex items-center gap-1">
            <StatusPill />
            <a href="/desk" className="focus-ring hidden min-h-[44px] items-center gap-2 rounded-md px-3 text-sm text-ink-muted hover:bg-surface-raised hover:text-ink md:inline-flex">
              <PanelsTopLeft className="h-4 w-4" aria-hidden />Desk panel
            </a>
            {s.state !== "open" && (
              <button type="button" onClick={s.lock} className="focus-ring inline-flex min-h-[44px] items-center gap-2 rounded-md px-3 text-sm text-ink-muted hover:bg-surface-raised hover:text-ink">
                <Lock className="h-4 w-4" aria-hidden /><span className="hidden sm:inline">Lock this tab</span><span className="sm:hidden">Lock</span>
              </button>
            )}
          </div>
        </div>
        <nav aria-label="Modules" className="scroll-thin flex gap-1 overflow-x-auto border-t border-line px-2 py-1 lg:hidden">
          {MODULES.map((m) => (
            <NavLink key={m.id} to={m.path} end={m.path === "/app"}
              className={({ isActive }) => `focus-ring inline-flex min-h-[44px] shrink-0 items-center rounded px-3 text-sm ${isActive ? "bg-surface-raised text-ink" : "text-ink-muted"}`}>
              {m.title}
            </NavLink>
          ))}
        </nav>
      </header>
      <KillBanner />
      <div className="flex">
        <nav aria-label="Modules" className="sticky top-14 hidden h-[calc(100vh-3.5rem)] w-56 shrink-0 overflow-y-auto border-r border-line p-3 lg:block">
          {MODULES.map((m) => {
            const Icon = ICONS[m.id] ?? Gauge;
            return (
              <NavLink key={m.id} to={m.path} end={m.path === "/app"}
                className={({ isActive }) => `focus-ring mb-0.5 flex min-h-[44px] items-center gap-3 rounded-md border-l-2 px-3 text-sm ${isActive ? "border-tele bg-surface-raised text-ink" : "border-transparent text-ink-muted hover:bg-surface-raised/60 hover:text-ink"}`}>
                <Icon className="h-4 w-4 shrink-0" aria-hidden />{m.title}
              </NavLink>
            );
          })}
          <p className="meta mt-6 px-3">Read-only. Orders, live mode and the kill switch stay with the human on the host and the card.</p>
        </nav>
        <main id="main" className="min-w-0 flex-1 px-4 py-5 lg:px-6 lg:py-6" style={{ paddingBottom: "max(24px, env(safe-area-inset-bottom, 0px))" }}>
          <div className="mx-auto max-w-page">
            <SubNav />
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
