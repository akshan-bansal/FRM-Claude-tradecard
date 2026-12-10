// One fetch client for every page. Same origin as the WebHUD, bearer token from this tab only.
import { useCallback, useEffect, useRef, useState } from "react";

export const TOKEN_KEY = "tc.webhud.token";
const OLD_TOKEN_KEY = "tc.shim.token";   // the desk shell's key before the WebHUD rename

export function readToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY) ?? sessionStorage.getItem(OLD_TOKEN_KEY);
  } catch {
    return null;
  }
}

export function writeToken(token: string | null): void {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else { sessionStorage.removeItem(TOKEN_KEY); sessionStorage.removeItem(OLD_TOKEN_KEY); }
  } catch {
    /* storage blocked: the token lives in memory for this page only */
  }
}

export class ApiError extends Error {
  constructor(public status: number, public path: string, message: string, public detail?: unknown) {
    super(message);
  }
  /** What a person can do about it, in words. */
  get recovery(): string {
    if (this.status === 0) return "Check that the WebHUD is running on this host, then try again.";
    if (this.status === 401) return "Connect again with the token the WebHUD printed.";
    if (this.status === 404) return "This WebHUD does not serve that route. Update the WebHUD, or open the page it does serve.";
    if (this.status === 422) return "Change the value and save again.";
    if (this.status === 503) return "Start the WebHUD with a state directory or --app-db-url.";
    return "Try again. If it keeps failing, copy the details for the host's log.";
  }
  get report(): string {
    return JSON.stringify({ status: this.status, path: this.path, message: this.message, detail: this.detail,
      at: new Date().toISOString() }, null, 2);
  }
}

let memoryToken: string | null = null;
export function sessionToken(): string | null { return readToken() ?? memoryToken; }
export function setSessionToken(t: string | null): void { memoryToken = t; writeToken(t); }

export async function request<T>(path: string, init: RequestInit = {}, token: string | null = sessionToken()): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  if (init.body !== undefined) headers.set("Content-Type", "application/json");
  if (token) headers.set("Authorization", `Bearer ${token}`);
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers, credentials: "same-origin", cache: "no-store" });
  } catch (e) {
    throw new ApiError(0, path, "The WebHUD did not answer.", String(e));
  }
  const text = await res.text();
  let body: unknown = null;
  try { body = text ? JSON.parse(text) : null; } catch { body = text; }
  if (!res.ok) {
    const detail = (body as { detail?: unknown } | null)?.detail ?? body;
    const msg = typeof detail === "string" ? detail
      : res.status === 401 ? "This tab is not connected to the WebHUD."
      : `The WebHUD answered ${res.status}.`;
    throw new ApiError(res.status, path, msg, detail);
  }
  return body as T;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  put: <T>(path: string, body: unknown) => request<T>(path, { method: "PUT", body: JSON.stringify(body) }),
  del: <T>(path: string) => request<T>(path, { method: "DELETE" }),
};

export interface Resource<T> { data: T | null; error: ApiError | null; loading: boolean; reload: () => void; at: Date | null }

/** Fetch a WebHUD route, optionally polling. A failed poll keeps the last good data and shows the error. */
export function useResource<T>(path: string | null, pollMs = 0): Resource<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState<boolean>(path !== null);
  const [at, setAt] = useState<Date | null>(null);
  const [tick, setTick] = useState(0);
  const alive = useRef(true);

  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);

  useEffect(() => {
    if (path === null) { setLoading(false); return; }
    let cancelled = false;
    const run = () => {
      request<T>(path).then(
        (d) => { if (!cancelled && alive.current) { setData(d); setError(null); setAt(new Date()); setLoading(false); } },
        (e: unknown) => {
          if (!cancelled && alive.current) {
            setError(e instanceof ApiError ? e : new ApiError(0, path, String(e)));
            setLoading(false);
          }
        },
      );
    };
    setLoading(true);
    run();
    const id = pollMs > 0 ? window.setInterval(() => { if (!document.hidden) run(); }, pollMs) : 0;
    return () => { cancelled = true; if (id) window.clearInterval(id); };
  }, [path, pollMs, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload, at };
}
