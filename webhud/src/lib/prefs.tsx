// The person's preferences, kept in the WebHUD's app database (GET/PUT /v1/app/prefs).
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, ApiError } from "./api";
import { useSession } from "./session";
import type { Prefs } from "./types";

const DEFAULTS: Prefs = { theme: "dark", density: "comfortable", default_book: null, home: "/app" };

interface PrefsCtx { prefs: Prefs; saved: boolean; error: ApiError | null; save: (p: Partial<Prefs>) => Promise<void> }
const Ctx = createContext<PrefsCtx | null>(null);

// Only density is applied here. The theme belongs to the surface being drawn (lib/theme.ts): the public
// site is always the day theme, so a saved "dark" must not reach it.
function apply(p: Prefs) {
  document.documentElement.dataset.density = p.density;
}

export function PrefsProvider({ children }: { children: ReactNode }) {
  const { canFull } = useSession();
  const [prefs, setPrefs] = useState<Prefs>(DEFAULTS);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => {
    if (!canFull) { apply(DEFAULTS); return; }
    api.get<Prefs>("/v1/app/prefs").then(
      (p) => { setPrefs(p); apply(p); setSaved(true); },
      (e: unknown) => { setError(e instanceof ApiError ? e : null); apply(DEFAULTS); },
    );
  }, [canFull]);

  const save = useCallback(async (change: Partial<Prefs>) => {
    const next = await api.put<Prefs>("/v1/app/prefs", change);
    setPrefs(next);
    apply(next);
    setSaved(true);
    setError(null);
  }, []);

  return <Ctx.Provider value={{ prefs, saved, error, save }}>{children}</Ctx.Provider>;
}

export function usePrefs(): PrefsCtx {
  const c = useContext(Ctx);
  if (!c) throw new Error("usePrefs outside PrefsProvider");
  return c;
}
