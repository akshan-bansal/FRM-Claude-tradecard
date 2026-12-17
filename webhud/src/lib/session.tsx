// Who this tab is to the WebHUD: no token, the read-only metrics token, or the full token.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { ApiError, request, sessionToken, setSessionToken } from "./api";
import type { WhoAmI } from "./types";

type State = "checking" | "none" | "full" | "read" | "open" | "unreachable";

interface Session {
  state: State;
  who: WhoAmI | null;
  /** Check a token against the WebHUD; keep it for this tab only if it opens something. */
  connect: (token: string) => Promise<WhoAmI>;
  lock: () => void;
  recheck: () => void;
  canRead: boolean;
  canFull: boolean;
}

const Ctx = createContext<Session | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>("checking");
  const [who, setWho] = useState<WhoAmI | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    request<WhoAmI>("/v1/app/whoami").then(
      (w) => { if (!cancelled) { setWho(w.scope === "none" ? null : w); setState(w.scope); } },
      (e: unknown) => {
        if (cancelled) return;
        setWho(null);
        setState(e instanceof ApiError && e.status === 401 ? "none" : "unreachable");
      },
    );
    return () => { cancelled = true; };
  }, [tick]);

  const connect = useCallback(async (token: string) => {
    const w = await request<WhoAmI>("/v1/app/whoami", {}, token.trim());
    if (w.scope === "none") throw new ApiError(401, "/v1/app/whoami", "That token does not open this WebHUD.");
    setSessionToken(token.trim());
    setWho(w);
    setState(w.scope);
    return w;
  }, []);

  const lock = useCallback(() => { setSessionToken(null); setWho(null); setState("none"); setTick((t) => t + 1); }, []);
  const recheck = useCallback(() => setTick((t) => t + 1), []);

  const value = useMemo<Session>(() => ({
    state, who, connect, lock, recheck,
    canRead: state === "full" || state === "read" || state === "open",
    canFull: state === "full" || state === "open",
  }), [state, who, connect, lock, recheck]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useSession(): Session {
  const s = useContext(Ctx);
  if (!s) throw new Error("useSession outside SessionProvider");
  return s;
}

export function hasToken(): boolean { return sessionToken() !== null; }
