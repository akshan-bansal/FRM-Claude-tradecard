// The router is the route contract: one <Route> per row of ROUTES (lib/contract.ts imports
// contracts/webhud_routes.v1.json), each behind the scope the row names.
import { useEffect } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import { ROUTES, type RouteSpec } from "./lib/contract";
import { PAGES } from "./pages";
import { Gate } from "./shell/Gate";
import { AppShell } from "./shell/AppShell";
import { AccessLayout, SiteLayout } from "./shell/SiteLayout";
import { LinkButton } from "./components/ui";

function Titled({ route }: { route: RouteSpec }) {
  const Page = PAGES[route.origin];
  useEffect(() => { document.title = route.path === "/" ? "WebHUD" : `${route.title} · WebHUD`; }, [route]);
  return <Gate scope={route.scope}><Page route={route} /></Gate>;
}

function NotFound() {
  const loc = useLocation();
  return (
    <div className="mx-auto max-w-xl px-4 py-16">
      <h1 className="font-display text-2xl font-semibold">No page at {loc.pathname}</h1>
      <p className="mt-2 text-ink-muted">The app has {ROUTES.length} pages, all listed on the modules page.</p>
      <div className="mt-4 flex gap-2"><LinkButton to="/modules">See every page</LinkButton><LinkButton variant="ghost" to="/app">Open the app</LinkButton></div>
    </div>
  );
}

const inShell = (r: RouteSpec) => r.section === "app" || (r.section === "access" && r.scope !== "public");

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<SiteLayout />}>
        {ROUTES.filter((r) => r.section === "site").map((r) => <Route key={r.path} path={r.path} element={<Titled route={r} />} />)}
        <Route path="*" element={<NotFound />} />
      </Route>
      <Route element={<AccessLayout />}>
        {ROUTES.filter((r) => r.section === "access" && !inShell(r)).map((r) => <Route key={r.path} path={r.path} element={<Titled route={r} />} />)}
      </Route>
      <Route element={<AppShell />}>
        {ROUTES.filter(inShell).map((r) => <Route key={r.path} path={r.path} element={<Titled route={r} />} />)}
      </Route>
    </Routes>
  );
}
