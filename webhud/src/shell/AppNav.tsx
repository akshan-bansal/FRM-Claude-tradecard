// The app's navigation is one vertical list: modules down the side, and the open module's pages indented
// beneath it. It is the rail on a laptop and a slide-over sheet on a phone. The consumer site keeps its
// horizontal bar (SiteLayout); the app has no horizontal navigation of its own.
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { NavLink, useLocation } from "react-router-dom";
import { Activity, BookOpen, Cpu, Database, Eye, FlaskConical, Gauge, Menu, NotebookPen, Settings, ShieldCheck, X, Zap, type LucideIcon } from "lucide-react";
import { MODULES, moduleRoutes, ROUTES } from "../lib/contract";
import { useFocusTrap } from "../components/useFocusTrap";
import { Wordmark } from "./Wordmark";

const ICONS: Record<string, LucideIcon> = {
  command: Gauge, portfolio: BookOpen, analytics: Activity, viewpoint: Eye, analysts: NotebookPen, simulations: FlaskConical,
  execution: Zap, "trade-desk": ShieldCheck, data: Database, hardware: Cpu, settings: Settings,
};

const READ_ONLY_NOTE = "Read-only. Orders, live mode and the kill switch stay with the human on the host and the card.";

export function ModuleList() {
  const here = ROUTES.find((r) => r.path === useLocation().pathname);
  return (
    <ul className="flex flex-col gap-0.5">
      {MODULES.map((m) => {
        const Icon = ICONS[m.id] ?? Gauge;
        const open = here?.module === m.id;
        const pages = moduleRoutes(m.id);
        return (
          <li key={m.id}>
            <NavLink to={m.path} end
              className={`focus-ring flex min-h-[44px] items-center gap-3 rounded-md border-l-2 px-3 text-sm ${open ? "border-tele bg-surface-raised font-medium text-ink" : "border-transparent text-ink-muted hover:bg-surface-raised/60 hover:text-ink"}`}>
              <Icon className="h-4 w-4 shrink-0" aria-hidden />{m.title}
            </NavLink>
            {open && pages.length > 1 && (
              <ul aria-label={`${m.title} pages`} className="mb-1 ml-5 mt-0.5 flex flex-col border-l border-line">
                {pages.map((r) => (
                  <li key={r.path}>
                    <NavLink to={r.path} end
                      className={({ isActive }) => `focus-ring -ml-px flex min-h-[44px] items-center border-l-2 pl-4 pr-3 text-sm ${isActive ? "border-tele text-ink" : "border-transparent text-ink-muted hover:text-ink"}`}>
                      {r.title}
                    </NavLink>
                  </li>
                ))}
              </ul>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/** The rail beside the page on a laptop. */
export function Rail() {
  return (
    <nav aria-label="Modules" className="scroll-thin sticky top-14 hidden h-[calc(100vh-3.5rem)] w-64 shrink-0 overflow-y-auto border-r border-line p-3 lg:block">
      <ModuleList />
      <p className="meta mt-6 px-3">{READ_ONLY_NOTE}</p>
    </nav>
  );
}

function MenuSheet({ onClose, children }: { onClose: () => void; children?: ReactNode }) {
  const trap = useFocusTrap<HTMLDivElement>(onClose);
  return (
    <div className="fixed inset-0 z-50 flex bg-carbon/70 lg:hidden" onClick={onClose}>
      <div ref={trap} id="app-menu" role="dialog" aria-modal="true" aria-label="Menu"
        className="slide-in-left flex h-full w-[min(20rem,88vw)] flex-col overflow-y-auto border-r border-line bg-surface p-3"
        style={{ paddingTop: "max(12px, env(safe-area-inset-top, 0px))", paddingBottom: "max(12px, env(safe-area-inset-bottom, 0px))" }}
        onClick={(e) => e.stopPropagation()}>
        <div className="mb-2 flex items-center justify-between gap-2 px-1">
          <Wordmark to="/app" size="sm" />
          <button type="button" onClick={onClose} className="focus-ring inline-flex h-11 w-11 items-center justify-center rounded-md hover:bg-surface-raised" aria-label="Close the menu">
            <X className="h-5 w-5" aria-hidden />
          </button>
        </div>
        {children && <div className="mb-3 px-1 sm:hidden">{children}</div>}
        <nav aria-label="Modules"><ModuleList /></nav>
        <p className="meta mt-6 px-3">{READ_ONLY_NOTE}</p>
      </div>
    </div>
  );
}

/** The menu button for narrow screens. `extra` is shown at the top of the sheet only where the header has no room for it. */
export function MenuButton({ extra }: { extra?: ReactNode }) {
  const [open, setOpen] = useState(false);
  const path = useLocation().pathname;
  const close = useCallback(() => setOpen(false), []);
  useEffect(() => { setOpen(false); }, [path]);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)} aria-haspopup="dialog" aria-expanded={open} aria-controls="app-menu"
        className="focus-ring -ml-2 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-md text-ink-muted hover:bg-surface-raised hover:text-ink lg:hidden" aria-label="Open the menu">
        <Menu className="h-5 w-5" aria-hidden />
      </button>
      {/* In the body, not in the header: the header's backdrop blur would make a fixed sheet as tall as the header. */}
      {open && createPortal(<MenuSheet onClose={close}>{extra}</MenuSheet>, document.body)}
    </>
  );
}
