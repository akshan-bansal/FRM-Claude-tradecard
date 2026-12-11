import { NavLink, Outlet } from "react-router-dom";
import { Lock, PanelsTopLeft } from "lucide-react";
import { useSession } from "../lib/session";
import { usePrefs } from "../lib/prefs";
import { useSpaceTheme } from "../lib/theme";
import { useResource } from "../lib/api";
import type { AppStatus, Book, Books } from "../lib/types";
import { Wordmark } from "./Wordmark";
import { MenuButton, Rail } from "./AppNav";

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

export function AppShell() {
  useSpaceTheme();
  const s = useSession();
  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2">Skip to the page</a>
      <header className="sticky top-0 z-40 border-b border-line bg-carbon/90 backdrop-blur" style={{ paddingTop: "env(safe-area-inset-top, 0px)" }}>
        <div className="flex h-14 items-center gap-2 px-4 lg:px-5">
          <MenuButton extra={<BookPicker />} />
          <Wordmark to="/app" size="sm" />
          <div className="ml-1 hidden min-w-0 sm:block"><BookPicker /></div>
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
      </header>
      <KillBanner />
      <div className="flex">
        <Rail />
        <main id="main" className="min-w-0 flex-1 px-4 py-5 lg:px-6 lg:py-6" style={{ paddingBottom: "max(24px, env(safe-area-inset-bottom, 0px))" }}>
          <div className="mx-auto max-w-page">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
