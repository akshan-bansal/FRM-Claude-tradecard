import type { ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { Lock } from "lucide-react";
import { useSession } from "../lib/session";
import type { Scope } from "../lib/contract";
import { Button, LinkButton, Loading } from "../components/ui";

/** Pages behind a scope: no token sends the person to connect; the read token on a full page explains. */
export function Gate({ scope, children }: { scope: Scope; children: ReactNode }) {
  const s = useSession();
  const loc = useLocation();
  if (scope === "public") return <>{children}</>;
  if (s.state === "checking") return <div className="p-6"><Loading label="Checking this tab's token" /></div>;
  if (s.state === "unreachable") {
    return (
      <div className="mx-auto max-w-xl p-6">
        <div className="panel p-5">
          <h1 className="font-display text-xl font-semibold">The WebHUD did not answer</h1>
          <p className="mt-2 text-ink-muted">This page is served by the WebHUD, but its routes did not reply. Check that the WebHUD process is still running on the host, then try again.</p>
          <div className="mt-4"><Button onClick={s.recheck}>Try again</Button></div>
        </div>
      </div>
    );
  }
  if (s.state === "none") return <Navigate to={`/login?next=${encodeURIComponent(loc.pathname + loc.search)}`} replace />;
  if (scope === "full" && !s.canFull) {
    return (
      <div className="mx-auto max-w-xl p-6">
        <div className="panel p-5">
          <p className="flex items-center gap-2 text-sm text-ink-muted"><Lock className="h-4 w-4" aria-hidden />Read-only token</p>
          <h1 className="mt-2 font-display text-xl font-semibold">This page needs the full token</h1>
          <p className="mt-2 text-ink-muted">This tab holds the metrics token. It opens Hardware and the Port.os HUD, and nothing that reads the journals.</p>
          <div className="mt-4 flex flex-wrap gap-2">
            <LinkButton to={`/login?next=${encodeURIComponent(loc.pathname)}`}>Connect with the full token</LinkButton>
            <LinkButton variant="ghost" to="/app/hardware">Open Hardware</LinkButton>
          </div>
        </div>
      </div>
    );
  }
  return <>{children}</>;
}
