import { NavLink, Outlet } from "react-router-dom";
import { useState } from "react";
import { Menu, X } from "lucide-react";
import { SITE_ROUTES } from "../lib/contract";
import { useSession } from "../lib/session";
import { LinkButton } from "../components/ui";
import { useDayTheme } from "../lib/theme";
import { Wordmark } from "./Wordmark";

const NAV = SITE_ROUTES.filter((r) => r.path !== "/");

export function SiteLayout() {
  useDayTheme();
  const [open, setOpen] = useState(false);
  const s = useSession();
  const inside = s.canRead;
  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2">Skip to the page</a>
      <header className="sticky top-0 z-40 border-b border-line bg-carbon/90 backdrop-blur" style={{ paddingTop: "env(safe-area-inset-top, 0px)" }}>
        <div className="mx-auto flex h-16 max-w-page items-center gap-3 px-4">
          <Wordmark />
          <nav aria-label="Site" className="ml-4 hidden items-center gap-1 lg:flex">
            {NAV.map((r) => (
              <NavLink key={r.path} to={r.path} className={({ isActive }) => `focus-ring inline-flex min-h-[44px] items-center rounded px-3 text-sm ${isActive ? "text-ink" : "text-ink-muted hover:text-ink"}`}>{r.title}</NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2">
            {inside ? <LinkButton to="/app">Open the app</LinkButton> : <>
              <LinkButton variant="quiet" to="/login" className="hidden sm:inline-flex">Connect</LinkButton>
              <LinkButton to="/signup">Get started</LinkButton>
            </>}
            <button type="button" className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded-md text-ink-muted hover:bg-surface-raised lg:hidden"
              aria-expanded={open} aria-controls="site-menu" aria-label={open ? "Close the menu" : "Open the menu"} onClick={() => setOpen((o) => !o)}>
              {open ? <X className="h-5 w-5" aria-hidden /> : <Menu className="h-5 w-5" aria-hidden />}
            </button>
          </div>
        </div>
        {open && (
          <nav id="site-menu" aria-label="Site" className="border-t border-line px-4 py-2 lg:hidden">
            {NAV.map((r) => (
              <NavLink key={r.path} to={r.path} onClick={() => setOpen(false)} className="focus-ring flex min-h-[44px] items-center rounded px-2 text-sm text-ink">{r.title}</NavLink>
            ))}
            {!inside && <NavLink to="/login" onClick={() => setOpen(false)} className="focus-ring flex min-h-[44px] items-center rounded px-2 text-sm text-ink">Connect</NavLink>}
          </nav>
        )}
      </header>
      <main id="main"><Outlet /></main>
      <footer className="mt-16 border-t border-line">
        <div className="mx-auto grid grid-cols-1 max-w-page gap-8 px-4 py-10 sm:grid-cols-3">
          <div>
            <Wordmark />
            <p className="meta mt-2 max-w-xs">A self-hosted desk for an algorithmic trading engine. Paper by default; money only behind the gates and the card.</p>
          </div>
          <div>
            <h2 className="text-sm font-semibold">Pages</h2>
            <ul className="mt-2 grid grid-cols-2 gap-x-4">
              {NAV.map((r) => <li key={r.path}><NavLink to={r.path} className="focus-ring inline-flex min-h-[44px] items-center text-sm text-ink-muted hover:text-ink">{r.title}</NavLink></li>)}
            </ul>
          </div>
          <div>
            <h2 className="text-sm font-semibold">On this host</h2>
            <ul className="mt-2">
              <li><a className="focus-ring inline-flex min-h-[44px] items-center text-sm text-ink-muted hover:text-ink" href="/desk">Desk panel</a></li>
              <li><a className="focus-ring inline-flex min-h-[44px] items-center text-sm text-ink-muted hover:text-ink" href="/hud">Port.os HUD</a></li>
              <li><NavLink className="focus-ring inline-flex min-h-[44px] items-center text-sm text-ink-muted hover:text-ink" to="/signup">Set up a WebHUD</NavLink></li>
            </ul>
          </div>
        </div>
      </footer>
    </div>
  );
}

/** A centred column for the connect and onboarding pages. */
export function AccessLayout() {
  useDayTheme();
  return (
    <div className="min-h-screen">
      <header style={{ paddingTop: "env(safe-area-inset-top, 0px)" }}>
        <div className="mx-auto flex h-16 max-w-page items-center px-4"><Wordmark /></div>
      </header>
      <main id="main" className="mx-auto max-w-page px-4 pb-16"><Outlet /></main>
    </div>
  );
}
